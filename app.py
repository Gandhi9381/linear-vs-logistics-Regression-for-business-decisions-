from __future__ import annotations

import os
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_diabetes
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

app = Flask(__name__)

DATASETS: dict[str, pd.DataFrame] = {}


@dataclass
class PreparedData:
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_columns: list[str]


def _json_error(message: str, code: int = 400):
    return jsonify({"status": "error", "message": message}), code


def _validate_columns(df: pd.DataFrame, target_col: str, feature_cols: list[str]):
    if target_col not in df.columns:
        raise ValueError("Selected target column not found in dataset.")
    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Feature columns not found: {missing_features}")
    if target_col in feature_cols:
        raise ValueError("Target column cannot be part of feature columns.")
    if not feature_cols:
        raise ValueError("Select at least one feature column.")


def _build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = x.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in x.columns if col not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def _prepare_data(df: pd.DataFrame, target_col: str, feature_cols: list[str], stratify: bool = False) -> PreparedData:
    x = df[feature_cols].copy()
    y = df[target_col].copy()

    if stratify:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42
        )

    return PreparedData(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=feature_cols,
    )


def _to_native(value: Any):
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def _sanitize_record(record: dict[str, Any]) -> dict[str, Any]:
    cleaned = {}
    for key, value in record.items():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            cleaned[key] = None
        else:
            cleaned[key] = _to_native(value)
    return cleaned


def _infer_recommended_setup(df: pd.DataFrame) -> dict[str, Any]:
    columns = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    linear_target = None
    for candidate in ["sales", "disease_progression"]:
        if candidate in columns and candidate in numeric_cols:
            linear_target = candidate
            break
    if linear_target is None:
        linear_target = numeric_cols[0] if numeric_cols else None

    logistic_target = None
    for candidate in ["churned", "high_risk"]:
        if candidate in columns:
            logistic_target = candidate
            break
    if logistic_target is None:
        for col in columns:
            distinct = df[col].dropna().astype(str).unique().tolist()
            if len(distinct) == 2:
                logistic_target = col
                break

    excluded = {linear_target, logistic_target}
    feature_cols = [col for col in columns if col not in excluded and col is not None]

    return {
        "linear": {
            "target_col": linear_target,
            "feature_cols": feature_cols,
            "model_type": "linear",
        },
        "logistic": {
            "target_col": logistic_target,
            "feature_cols": feature_cols,
            "model_type": "logistic",
        },
        "both": {
            "linear_target_col": linear_target,
            "logistic_target_col": logistic_target,
            "feature_cols": feature_cols,
            "model_type": "both",
        },
    }


def _train_linear(df: pd.DataFrame, target_col: str, feature_cols: list[str], input_values: dict[str, Any]):
    y = df[target_col]
    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Linear Regression needs a numeric target column.")

    prepared = _prepare_data(df, target_col, feature_cols, stratify=False)
    preprocessor = _build_preprocessor(prepared.x_train)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    model.fit(prepared.x_train, prepared.y_train)
    y_pred = model.predict(prepared.x_test)

    mae = mean_absolute_error(prepared.y_test, y_pred)
    rmse = root_mean_squared_error(prepared.y_test, y_pred)

    input_row = pd.DataFrame([{col: input_values.get(col) for col in feature_cols}])
    one_prediction = float(model.predict(input_row)[0])

    plot_size = min(80, len(prepared.y_test))
    plot_actual = prepared.y_test.iloc[:plot_size].tolist()
    plot_pred = y_pred[:plot_size].tolist()

    return {
        "prediction": one_prediction,
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
        },
        "charts": {
            "actual_vs_predicted": {
                "labels": list(range(1, plot_size + 1)),
                "actual": [float(v) for v in plot_actual],
                "predicted": [float(v) for v in plot_pred],
            }
        },
    }


def _train_logistic(df: pd.DataFrame, target_col: str, feature_cols: list[str], input_values: dict[str, Any]):
    y_raw = df[target_col].astype(str)
    classes = sorted(y_raw.dropna().unique().tolist())
    if len(classes) != 2:
        raise ValueError("Logistic Regression requires a binary target column (exactly 2 classes).")

    y_encoded = y_raw.map({classes[0]: 0, classes[1]: 1})
    modeling_df = df.copy()
    modeling_df[target_col] = y_encoded

    prepared = _prepare_data(modeling_df, target_col, feature_cols, stratify=True)
    preprocessor = _build_preprocessor(prepared.x_train)

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(prepared.x_train, prepared.y_train)
    y_pred = model.predict(prepared.x_test)
    y_prob = model.predict_proba(prepared.x_test)[:, 1]

    acc = accuracy_score(prepared.y_test, y_pred)
    cm = confusion_matrix(prepared.y_test, y_pred)

    input_row = pd.DataFrame([{col: input_values.get(col) for col in feature_cols}])
    input_pred = int(model.predict(input_row)[0])
    input_prob = float(model.predict_proba(input_row)[0][1])

    points = []
    capped = min(80, len(y_prob))
    for i in range(capped):
        prob = float(y_prob[i])
        actual = int(prepared.y_test.iloc[i])
        pred = int(y_pred[i])
        points.append({"x": i + 1, "probability": prob, "actual": actual, "predicted": pred})

    class_map = {0: classes[0], 1: classes[1]}

    return {
        "prediction": {
            "class": class_map[input_pred],
            "probability_of_positive_class": input_prob,
            "positive_class_label": classes[1],
        },
        "metrics": {
            "accuracy": float(acc),
            "confusion_matrix": cm.tolist(),
            "labels": classes,
        },
        "charts": {
            "probabilities": points,
        },
    }


def _build_comparison_payload(results: dict[str, Any]):
    linear = results.get("linear")
    logistic = results.get("logistic")

    summary = {
        "linear_use_case": "Use Linear Regression when business output is continuous (e.g., sales/revenue forecasting).",
        "logistic_use_case": "Use Logistic Regression when business output is categorical (e.g., churn yes/no, fraud yes/no).",
    }

    if linear:
        summary["linear_performance"] = (
            f"Lower MAE/RMSE is better. Current MAE={linear['metrics']['mae']:.4f}, "
            f"RMSE={linear['metrics']['rmse']:.4f}."
        )
    if logistic:
        summary["logistic_performance"] = (
            f"Higher accuracy is better. Current Accuracy={logistic['metrics']['accuracy']:.4f}."
        )

    return summary


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_dataset():
    csv_file = request.files.get("file")
    if not csv_file:
        return _json_error("Please upload a CSV file.")

    try:
        df = pd.read_csv(csv_file)
    except Exception as exc:
        return _json_error(f"Failed to read CSV: {exc}")

    if df.empty:
        return _json_error("Uploaded CSV is empty.")

    dataset_id = str(uuid.uuid4())
    DATASETS[dataset_id] = df

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    sample_rows = [_sanitize_record(r) for r in df.head(8).to_dict(orient="records")]

    return jsonify(
        {
            "status": "ok",
            "dataset_id": dataset_id,
            "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "columns": df.columns.tolist(),
            "dtypes": dtypes,
            "sample_rows": sample_rows,
            "recommended": _infer_recommended_setup(df),
        }
    )


@app.route("/api/sample", methods=["GET"])
def load_sample_dataset():
    sample_path = Path(app.root_path) / "static" / "data" / "sample_business.csv"
    if not sample_path.exists():
        return _json_error("Business sample dataset not found at static/data/sample_business.csv.", code=500)

    try:
        df = pd.read_csv(sample_path)
    except Exception as exc:
        return _json_error(f"Failed to load business sample dataset: {exc}", code=500)

    dataset_id = str(uuid.uuid4())
    DATASETS[dataset_id] = df

    return jsonify(
        {
            "status": "ok",
            "dataset_id": dataset_id,
            "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "columns": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample_rows": [_sanitize_record(r) for r in df.head(8).to_dict(orient="records")],
            "recommended": _infer_recommended_setup(df),
            "message": "Business sample dataset loaded. Use 'sales' for Linear Regression and 'churned' for Logistic Regression.",
        }
    )


@app.route("/api/pretrained", methods=["GET"])
def load_pretrained_dataset():
    dataset = load_diabetes(as_frame=True)
    df = dataset.frame.copy()
    df = df.rename(columns={"target": "disease_progression"})
    df["high_risk"] = np.where(
        df["disease_progression"] >= df["disease_progression"].median(),
        "Yes",
        "No",
    )

    dataset_id = str(uuid.uuid4())
    DATASETS[dataset_id] = df

    return jsonify(
        {
            "status": "ok",
            "dataset_id": dataset_id,
            "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "columns": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "sample_rows": [_sanitize_record(r) for r in df.head(8).to_dict(orient="records")],
            "recommended": _infer_recommended_setup(df),
            "message": "Pretrained sklearn diabetes dataset loaded. Use 'disease_progression' for Linear and 'high_risk' for Logistic.",
        }
    )


@app.route("/api/train_predict", methods=["POST"])
def train_predict():
    payload = request.get_json(silent=True) or {}

    dataset_id = payload.get("dataset_id")
    model_type = payload.get("model_type")
    target_col = payload.get("target_col")
    feature_cols = payload.get("feature_cols", [])
    input_values = payload.get("input_values", {})

    if dataset_id not in DATASETS:
        return _json_error("Dataset not found. Upload a CSV first.")

    if model_type not in {"linear", "logistic", "both"}:
        return _json_error("Model type must be one of: linear, logistic, both.")

    df = DATASETS[dataset_id]

    try:
        _validate_columns(df, target_col, feature_cols)

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}

        if model_type in {"linear", "both"}:
            try:
                results["linear"] = _train_linear(df, target_col, feature_cols, input_values)
            except ValueError as exc:
                errors["linear"] = str(exc)

        if model_type in {"logistic", "both"}:
            try:
                results["logistic"] = _train_logistic(df, target_col, feature_cols, input_values)
            except ValueError as exc:
                errors["logistic"] = str(exc)

        if not results:
            if model_type == "both":
                return _json_error(
                    "Both model runs failed. "
                    + " ".join([f"{name}: {msg}" for name, msg in errors.items()])
                )
            if model_type in errors:
                return _json_error(errors[model_type])

        comparison = _build_comparison_payload(results)

        return jsonify(
            {
                "status": "ok",
                "results": results,
                "comparison": comparison,
                "errors": errors,
            }
        )
    except ValueError as exc:
        return _json_error(str(exc))
    except Exception as exc:
        return _json_error(f"Training failed: {exc}", code=500)


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)

# Linear vs Logistic Regression Web App

A full-stack Flask web application to compare **Linear Regression** and **Logistic Regression** for business decision-making.

## Features
- Upload CSV dataset
- Load bundled sample CSV from the UI (`static/data/sample_business.csv`)
- Select target and feature columns
- Choose model: Linear, Logistic, or Compare Both
- Train model(s) and view prediction + metrics
- Visualize:
  - Linear: Actual vs Predicted
  - Logistic: Probability distribution + Confusion Matrix
- Business-focused model comparison panel

## Tech Stack
- Frontend: HTML, CSS, JavaScript + Chart.js
- Backend: Flask (Python)
- ML: scikit-learn, pandas, numpy

## Run
1. Create/activate a Python environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start server:
   ```bash
   python app.py
   ```
   If port 5000 is busy, run on another port:
   ```bash
   PORT=5050 python app.py
   ```
4. Open: http://127.0.0.1:5000

## Deploy (Render/Railway/Heroku-style)
1. Ensure dependencies are installed from `requirements.txt`.
2. The app is deployment-ready with `Procfile`:
   ```
   web: gunicorn app:app
   ```
3. Set environment variables on your platform:
   - `PORT` is provided by most platforms automatically.
   - Optional: `FLASK_DEBUG=0` for production.
   - Optional: `HOST=0.0.0.0` (Gunicorn handles host binding, so usually not required).
4. Deploy the repository.

## Notes
- Fast demo path: click **Load Local Sample CSV** in the Upload Data section.
- Linear Regression requires a numeric target.
- Logistic Regression requires a binary target column.
- The app auto-handles basic preprocessing:
  - Numeric imputation (median)
  - Categorical imputation (most frequent)
  - OneHotEncoding for categorical features

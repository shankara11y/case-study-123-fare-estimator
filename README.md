# Case Study 123: Cab and Auto Fare Estimator for City Rides

**Machine Learning Fundamentals (Module IV — Regression)**

## Problem Statement

Commuters in dense urban areas often need a quick, transparent estimate of how much a short city trip will cost by auto-rickshaw or cab before booking, accounting for distance, travel time, late-night surcharges, and dynamic surge pricing. This project builds an end-to-end regression pipeline that learns separate fare estimation models for Auto and Cab rides and serves interactive predictions through a Streamlit web application.

## Dataset

- **Size:** 900 synthetic city trips (`trips.csv`), generated with random seed `42`
- **Tariff basis:** Rates modelled on Mumbai meter tariffs effective from 1 Sep 2026
- **Input features:** `distance_km`, `minutes`, `night` (pickup hour `< 5`), and `surge` (multiplier `1.0`–`2.0`)
- **Targets:** Estimated fare in INR (`₹`) for Auto and Cab

## Method Summary

Separate scikit-learn `Pipeline` models are trained for **Auto** and **Cab** rides, each consisting of:
1. `SimpleImputer` for missing-value handling
2. `PolynomialFeatures` (interaction terms) — included because surge pricing multiplies the base distance, time, and night fare components rather than adding a flat offset
3. `StandardScaler` for feature scaling
4. `LinearRegression` to fit the fare relationship

The trained pipelines are serialized to `fare_models.joblib` and loaded by `app.py` for real-time inference.

## Results

| Vehicle | Test $R^2$ | Test MAE (Rs) |
| :--- | :---: | :---: |
| **Auto** | 0.983 | 15.53 |
| **Cab** | 0.990 | 18.61 |

## Project Files

| File | Purpose |
| :--- | :--- |
| `Fare_Estimator.ipynb` | Notebook for synthetic data generation, model training, evaluation, and exporting `fare_models.joblib` |
| `app.py` | Streamlit web application for interactive Auto and Cab fare estimation |
| `fare_models.joblib` | Serialized dictionary containing the trained Auto and Cab scikit-learn pipelines |
| `trips.csv` | Synthetic dataset of 900 city trips used for training and evaluation |
| `requirements.txt` | Pinned Python dependencies for running the project |
| `report/Case_Study_123_Report.pdf` | Full case study report (includes Auto and Cab trip app screenshots) |
| `README.md` | Project documentation, methodology, results, and usage instructions |
| `.gitignore` | Git ignore rules for local Python environments and OS/editor artifacts |

## How to Run

### Option 1: Google Colab
1. Open `Fare_Estimator.ipynb` in Google Colab.
2. Click **Runtime → Run all** to generate the data, train the models, and view the evaluation metrics.

### Option 2: Run Locally (Streamlit App)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The pinned versions in `requirements.txt` require Python 3.11+.)*
2. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Screenshots

The Auto trip and Cab trip application screenshots are included in [`report/Case_Study_123_Report.pdf`](report/Case_Study_123_Report.pdf).

> **Note:** All fare outputs are **estimates, not booked prices** (tolls and actual traffic conditions can change the final fare), and the underlying dataset is **synthetic**.

---

Name: Shankar Mupanna, Roll no: 150096725101

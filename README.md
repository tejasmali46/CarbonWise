# CarbonWise — Carbon Footprint Prediction Using Machine Learning

**Tagline:** *"Understand Your Impact. Predict Your Footprint. Build a Greener Future."*

CarbonWise is an end-to-end supervised Machine Learning regression platform and full-stack web application built as a Third-Year B.Tech Computer Engineering AIML mini-project. It estimates an individual's personal `CarbonEmission` from 19 daily lifestyle features using a trained Scikit-learn pipeline served via FastAPI and visualized through an interactive React + Recharts analytics dashboard.

---

## 1. Introduction

Everyday lifestyle choices—commute mode, vehicle distance, air travel, diet, residential heating fuel, waste generation, recycling, and screen/digital habits—shape an individual's environmental footprint. CarbonWise turns these daily behaviors into an accessible, interpretable machine-learning estimate and pairs it with full model transparency.

## 2. Problem Statement

CarbonWise combines three complementary machine learning capabilities over 19 daily lifestyle predictors from the 10,000-row dataset:

1. **Supervised Regression (Continuous Target: `CarbonEmission`):** Predicts an individual's numeric carbon emission estimate across six regression algorithms.
2. **Independent Supervised Classification (`EmissionCategory`):** Categorizes lifestyle profiles independently into `Low Emission`, `Moderate Emission`, or `High Emission` using 33rd/67th percentile thresholds derived strictly from the training target.
3. **Unsupervised K-Means Lifestyle Clustering:** Discovers distinct lifestyle profiles purely from the 19 behavioral input features (excluding `CarbonEmission` completely) using Elbow Method, Silhouette Score, 2D PCA visualization, and deterministic dynamic naming.

> **Important:** Regression predictions, classification tiers, and unsupervised cluster identities are evaluated and executed independently. Observed post-hoc cluster emissions reflect statistical correlation rather than causal proof.

## 3. Objectives

1. Inspect and validate the supplied 10,000-record, 20-column Carbon Emission dataset without modifying the raw CSV.
2. Compute descriptive statistics and generate Exploratory Data Analysis (EDA) visualizations.
3. Implement a leak-free Scikit-learn preprocessing pipeline handling structural missing values and list-style categorical fields.
4. Train and compare **6 regression models** (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, tuned `RandomForestRegressor`, `ExtraTreesRegressor`, and `KNeighborsRegressor`) on an identical 80/20 split with 5-fold cross-validation.
5. Derive leak-free training-only percentile categories (`Low`, `Moderate`, `High Emission`) and compare **5 classification models** prioritizing Macro F1-score.
6. Perform **K-Means lifestyle clustering** (`K=2..8` Elbow & Silhouette analysis, 2D PCA projection, dynamic naming without `CarbonEmission`, and post-hoc emission profiling).
7. Serialize all trained pipelines via Joblib and expose them cleanly through FastAPI and an interactive React + Recharts frontend.

## 4. Dataset Description

- **Authority:** `backend/data/Carbon Emission.csv` (10,000 rows × 20 columns, 0 duplicate rows).
- **Note on Source Reconciliation:** Earlier presentation slides referenced a 2,001-row, 6-column dataset. Per project requirements, CarbonWise strictly uses the authoritative 10,000-row, 20-column CSV schema without mixing schemas.
- **Input Features (19):**
  - *Personal Lifestyle:* `Body Type`, `Sex`, `Diet`, `How Often Shower`
  - *Transportation:* `Transport`, `Vehicle Type`, `Vehicle Monthly Distance Km`, `Frequency of Traveling by Air`
  - *Household & Energy:* `Heating Energy Source`, `Energy efficiency`, `Cooking_With`
  - *Consumption & Waste:* `Monthly Grocery Bill`, `How Many New Clothes Monthly`, `Waste Bag Size`, `Waste Bag Weekly Count`, `Recycling`
  - *Digital & Social:* `Social Activity`, `How Long TV PC Daily Hour`, `How Long Internet Daily Hour`
- **Target Variable:** `CarbonEmission` (numerical).

## 5. Statistical Analysis

Computed directly from the 10,000 records in `backend/ml/eda.py`:

- **Target (`CarbonEmission`):** Mean = `2269.15`, Median = `2080.0`, Std Dev = `1017.68`, Min = `306.0`, Q1 = `1538.0`, Q3 = `2768.0`, Max = `8377.0`, Skewness = `1.1581` (moderately right-skewed).
- **Outliers (IQR Rule):** Upper fence = `4613.0`; `306` high-emission observations exceed this fence and represent genuine high-mileage/frequent-flight lifestyles, so they are retained.
- **Missing Value Pattern:** Only `Vehicle Type` has missing values (`6,721` rows). These correspond 100% to `walk/bicycle` (`3,427`) and `public` (`3,294`) transport rows; `private` transport rows (`3,279`) all contain valid fuel types.
- **Key Correlations with `CarbonEmission`:** `Vehicle Monthly Distance Km` (`r = 0.59`), `How Many New Clothes Monthly` (`r = 0.20`), `Waste Bag Weekly Count` (`r = 0.16`), `Monthly Grocery Bill` (`r = 0.08`), `How Long Internet Daily Hour` (`r = 0.04`), `How Long TV PC Daily Hour` (`r = 0.01`).

## 6. Exploratory Data Analysis (EDA)

Eight EDA charts are generated and saved to `backend/reports/figures/`:

1. `target_distribution.png` — Histogram & KDE of `CarbonEmission`
2. `target_boxplot.png` — Outlier overview box plot
3. `correlation_heatmap.png` — Pearson correlation matrix of numerical features
4. `vehicle_distance_vs_emission.png` — Scatter plot colored by transport mode
5. `categorical_distributions.png` — Category frequency distributions
6. `emission_by_diet.png` — Mean emissions across diet categories
7. `emission_by_vehicle_type.png` — Mean emissions across vehicle fuel types
8. `emission_by_heating.png` — Mean emissions across heating energy sources

## 7. Preprocessing

Implemented in `backend/ml/preprocessing.py` inside a Scikit-learn `Pipeline` + `ColumnTransformer` fitted exclusively on the training split:

- **Structural Missingness:** `CarbonFeatureEngineer` maps missing/non-private `Vehicle Type` values to `"Not Applicable"`, preserving all 10,000 valid records.
- **List-Style Feature Expansion:** `Recycling` (`Paper`, `Plastic`, `Glass`, `Metal`) and `Cooking_With` (`Stove`, `Oven`, `Microwave`, `Grill`, `Airfryer`) are safely parsed via `ast.literal_eval` into 9 binary `0/1` columns.
- **Numerical Features:** `SimpleImputer(strategy="median")` + `StandardScaler()`.
- **Categorical Features:** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.

## 8. Train-Test Split

- **Ratio:** 80% Training (`8,000` records) / 20% Hold-out Testing (`2,000` records)
- **Seed:** `random_state=42`
- **Leakage Prevention:** Test records remain completely isolated during preprocessing fit, cross-validation, and hyperparameter tuning.

## 9. Cross-Validation

- **Method:** 5-fold `KFold(n_splits=5, shuffle=True, random_state=42)` on the 8,000 training records.
- **Selected Regression Model (`Linear Regression`):**
  - Mean CV R²: `0.9325` (Std: `0.0027`)
  - Mean CV RMSE: `264.1736` (Std: `8.3226`)
  - Mean CV MAE: `176.9776` (Std: `6.0735`)
- **Consistency Remark:** The very low standard deviation across folds (`0.0027` on R²) confirms high generalization stability across unseen folds.

## 10. Machine Learning Algorithms

### A. Six Regression Models (`ml/model_comparison.py`)

1. Linear Regression
2. Decision Tree Regressor (`max_depth=18`, `min_samples_leaf=2`)
3. Random Forest Regressor (`n_estimators=180`, `max_features=0.8`)
4. Tuned Random Forest Regressor (`GridSearchCV`, 3-fold, 24 fits)
5. Extra Trees Regressor (`n_estimators=180`, `max_features=0.8`)
6. K-Nearest Neighbors Regressor (`n_neighbors=7`, `weights="distance"`, `p=2`)

### B. Five Emission Classifiers (`ml/classification.py`)

Category thresholds are computed strictly from the 80% training target (`y_train` 33rd percentile = `1,692.0`, 67th percentile = `2,511.0`) to classify profiles into `Low Emission`, `Moderate Emission`, or `High Emission` without using regression predictions as inputs:

1. **Logistic Regression** (Selected best by Macro F1: `0.9090`, Accuracy: `90.80%`, Stratified 5-Fold CV Mean Macro F1: `0.9029 ± 0.0050`)
2. Gradient Boosting Classifier (`Macro F1: 0.8418`, Accuracy: `84.05%`)
3. Random Forest Classifier (`Macro F1: 0.8120`, Accuracy: `81.20%`)
4. Decision Tree Classifier (`Macro F1: 0.7237`, Accuracy: `72.35%`)
5. KNN Classifier (`Macro F1: 0.6852`, Accuracy: `68.25%`)

### C. Unsupervised K-Means Clustering & PCA (`ml/clustering.py`)

- **Strict Target Exclusion:** Trained solely on the 19 lifestyle features (`CarbonEmission` is completely excluded from preprocessing, clustering, and PCA).
- **Cluster Count Selection (`K=2..8`):** Evaluated using Elbow Method (Inertia) and Silhouette Score. Selected **`K = 3`** (Train Silhouette `0.0539`, Held-out Test Silhouette `0.0516`, Inertia `111,949.12`) for highest cohesion and interpretability among 3–5 cluster candidates.
- **2D PCA Projection:** Reduces processed clustering space to 2 components (`PC1 = 9.14%`, `PC2 = 6.50%`, `Total = 15.64%` variance explained) for interactive scatterplot visualization.
- **Dynamic Lifestyle Naming (Derived Post-Hoc Only for Emission Summary):**
  - **Public Transit & Active Commuters** (`38.36%` share, mean observed emission `1,886.74` CarbonEmission units)
  - **High-Consumption Lifestyles** (`36.43%` share, mean observed emission `2,012.27` CarbonEmission units)
  - **Frequent Road Travelers** (`25.21%` share, mean observed emission `3,222.22` CarbonEmission units)

## 11. Hyperparameter Tuning

- **Algorithm:** `RandomForestRegressor` via `GridSearchCV` (3-fold CV, 8 candidates, 24 total fits)
- **Parameter Grid:** `n_estimators: [100, 160]`, `max_depth: [None, 20]`, `min_samples_leaf: [1, 2]`
- **Best Parameters:** `{'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 160}`
- **Best CV R²:** `0.9115`
- **Test-Set Performance:** `R² = 0.9244`, `RMSE = 280.38`, `MAE = 213.88` (default Random Forest scored `R² = 0.9270`, demonstrating honestly that grid search did not surpass the default ensemble or Linear Regression).

## 12. Evaluation Metrics

- **MAE:** Mean Absolute Error — average absolute difference between actual and predicted values.
- **MSE:** Mean Squared Error — average squared prediction error, penalizing larger errors.
- **RMSE:** Root Mean Squared Error — square root of MSE in the same unit as `CarbonEmission`.
- **R² Score:** Proportion of variance in `CarbonEmission` explained by the model.

## 13. Regression Model Comparison (Hold-Out Test Set)

| Model | MAE | MSE | RMSE | R² | Train Time (s) | Predict Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | **175.20** | **68,240.94** | **261.23** | **0.9344** | 0.45 | 0.09 |
| Extra Trees | 201.45 | 72,672.53 | 269.58 | 0.9301 | 2.43 | 0.14 |
| Random Forest | 209.97 | 75,934.31 | 275.56 | 0.9270 | 2.76 | 0.15 |
| Tuned Random Forest | 213.88 | 78,612.63 | 280.38 | 0.9244 | 90.61 | 0.25 |
| Decision Tree | 327.26 | 188,910.62 | 434.64 | 0.8183 | 0.43 | 0.10 |
| KNN Regressor | 394.39 | 281,469.22 | 530.54 | 0.7293 | 0.33 | 2.68 |

## 14. Best Model Selection

- **Selected Regression Model:** `Linear Regression` (`R² = 0.9344`, `RMSE = 261.23`, `MAE = 175.20` on the 2,000-record hold-out test split), outperforming Extra Trees (`0.9301`), Random Forest (`0.9270`), Tuned Random Forest (`0.9244`), Decision Tree (`0.8183`), and KNN Regressor (`0.7293`).
- **Selected Classifier:** `Logistic Regression` (`Macro F1 = 0.9090`, `Accuracy = 90.80%`).
- **Selected Clustering Configuration:** `K-Means (K = 3)` fitted purely on the 19 lifestyle features (`Train Silhouette = 0.0541`, `Test Silhouette = 0.0516`).

## 15. Feature Importance

Top standardized Linear Regression drivers (effect per 1 SD, reflecting association rather than causation):

1. `Vehicle Monthly Distance Km` (`+567.36`)
2. `Frequency of Traveling by Air: very frequently` (`+335.57`)
3. `Vehicle Type: electric` (`-267.17`)
4. `Frequency of Traveling by Air: never` (`-230.08`)
5. `Vehicle Type: petrol` (`+201.49`)
6. `How Many New Clothes Monthly` (`+200.43`)

For individual predictions, CarbonWise uses **exact linear additive decomposition** relative to the training dataset mean (`coef_j * (x_j - mean_j)`), never fabricated percentages.

## 16. Architecture

```text
carbonwise/
├── README.md
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── routes/ (prediction.py, analytics.py)
│   │   ├── schemas/ (prediction_schema.py)
│   │   └── services/ (model_service.py, analytics_service.py)
│   ├── ml/ (preprocessing.py, eda.py, model_comparison.py, evaluate_model.py, train_model.py)
│   ├── models/best_model.joblib
│   ├── data/Carbon Emission.csv
│   ├── reports/ (evaluation_results.json, model_comparison.csv, figures/*.png)
│   ├── tests/ (test_ml.py, test_api.py)
│   ├── requirements.txt
│   ├── render.yaml
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── config/projectConfig.js
    │   ├── services/api.js
    │   ├── components/ (Navbar, Footer, AnimatedCounter, HeroTelemetryVisual, EmissionGauge, ScrollReveal)
    │   ├── pages/ (LandingPage, PredictPage, ResultsPage, AnalyticsPage, AboutPage)
    │   └── styles/global.css
    ├── package.json
    ├── vite.config.js
    ├── vercel.json
    └── .env.example
```

## 17. API Documentation

Base URL (local): `http://localhost:8000` (interactive Swagger docs at `/docs`).

- `GET /api/health` — Returns service health, `model_loaded`, `classifier_loaded`, `clustering_loaded`, `analytics_loaded`, and model version.
- `GET /api/model-info` — Returns selected regression model, metrics, valid categories, split configuration, CV stats, plus classifier & clustering summary fields.
- `GET /api/classification-info` — Returns 5-classifier comparison, training-only percentile thresholds, confusion matrix, classification report, and Stratified 5-fold CV stats.
- `GET /api/clustering-info` — Returns selected `K`, Elbow & Silhouette sweep (`K=2..8`), PCA 2D projection data, and dynamic lifestyle profiles.
- `GET /api/analytics` — Returns full dataset statistics, 6-model regression comparison, classification report, clustering evaluation, tuning info, feature importance, and residual/scatter diagnostics.
- `GET /api/visualizations` & `GET /api/visualizations/{filename}` — Lists and serves saved PNG EDA, evaluation, classification, and clustering figures (20 plots total).
- `POST /api/predict` — Validates all 19 lifestyle features with Pydantic v2, executes the regression, classification, and clustering pipelines independently, and returns both backward-compatible top-level fields and structured `prediction`, `classification`, and `clustering` sections (`422` on invalid input, `503` if the regression pipeline is unavailable).

## 18. Installation (Windows PowerShell)

```powershell
# 1. Backend setup
cd C:\Users\tvmal\.gemini\antigravity\scratch\carbonwise\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

# 2. Frontend setup
cd C:\Users\tvmal\.gemini\antigravity\scratch\carbonwise\frontend
npm install
Copy-Item .env.example .env
```

## 19. Execution (Windows PowerShell)

```powershell
# (Optional) Re-run complete ML training & generate reports/figures
cd C:\Users\tvmal\.gemini\antigravity\scratch\carbonwise\backend
python ml\train_model.py

# Run backend tests
pytest -v

# Terminal 1: Start FastAPI backend
cd C:\Users\tvmal\.gemini\antigravity\scratch\carbonwise\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Start React Vite frontend
cd C:\Users\tvmal\.gemini\antigravity\scratch\carbonwise\frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

## 20. Deployment

### Backend on Render
1. Push repository to GitHub.
2. Create a new **Web Service** on Render pointing to `backend/` (or use `backend/render.yaml`).
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Set environment variable `CORS_ORIGINS=https://your-vercel-app.vercel.app`.
6. Ensure `backend/models/best_model.joblib` and `backend/reports/` are committed so Render loads the pre-trained artifact immediately on startup.

### Frontend on Vercel
1. Import the repository on Vercel with **Root Directory** set to `frontend`.
2. Framework Preset: **Vite** (`npm run build`, output `dist`). `frontend/vercel.json` handles SPA routing rewrites.
3. Set environment variable `VITE_API_URL=https://your-render-service.onrender.com`.

## 21. Limitations & Ethical Considerations

- **Approximate Statistical Estimates:** Outputs are dataset-learned approximations (10,000 static records), not certified IPCC or utility-metered carbon audits.
- **Dataset-Relative Tiers:** Low/Moderate/High emission thresholds (`1,692` and `2,511` CarbonEmission units) reflect the 33rd/67th percentiles of the 80% training split, not universal regulatory thresholds. Physical measurement units (e.g., kg CO₂) and timeframe (monthly/annual) are not specified in the supplied source CSV and are therefore reported as neutral dataset `CarbonEmission` units.
- **Correlation ≠ Causation:** Unsupervised lifestyle clusters (`Public Transit & Active Commuters`, `High-Consumption Lifestyles`, `Frequent Road Travelers`) group behavioral patterns without `CarbonEmission`; observed cluster emission averages reflect association, not causal proof.
- **Non-Stigmatizing Design:** All labels and recommendations avoid judgmental framing and emphasize voluntary, actionable lifestyle awareness.

## 22. Future Scope

- Explore log/Yeo-Johnson target transformations and gradient boosting models (XGBoost / LightGBM / CatBoost).
- Incorporate region-specific grid carbon intensity emission factors.
- Add scenario comparison mode ("what-if" habit simulation) and exportable PDF summary reports.

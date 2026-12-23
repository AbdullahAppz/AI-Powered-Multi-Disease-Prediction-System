# Complete Viva, Architecture & Live Demo Guide
**Project:** AI-Powered Multi-Disease Prediction System (`MedAI Clinical Suite`)

This guide explains **everything** about the project in simple, clear language so you can confidently present a **live demo** and answer **teacher/examiner viva questions**.

---

## 1. Project Idea in One Minute (Elevator Pitch)

Most basic student ML projects predict only **one disease** using a single model.  
Our project builds a **unified, multi-disease clinical screening platform** that predicts **three major diseases** from real patient data:

1. **Diabetes Mellitus** (Metabolic biomarkers)
2. **Coronary Heart Disease** (Cardiovascular & stress-test biomarkers)
3. **Parkinson's Disease** (Biomedical acoustic voice biomarkers)

Instead of guessing one algorithm, the system automatically **cleans real hospital/research datasets**, runs **feature scaling and feature selection inside a leak-free pipeline**, trains and compares **4 ML algorithms** (*Logistic Regression, Random Forest, SVM, XGBoost*) using **5-fold cross-validation + 20% holdout testing**, saves the **best model** per disease, and serves instant predictions with **probability scores, red/green risk cards, biomarker warnings, and health advice** in a clean medical web app.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart LR
    A["Raw Medical Datasets<br/>(Diabetes, UCI Heart, Parkinson's)"] --> B["Clinical Data Cleaning<br/>(0/NaN/? handling, dedup)"]
    B --> C["80/20 Stratified Split<br/>(Train & Holdout Test)"]
    C --> D["Leak-Free Pipeline<br/>Imputer -> StandardScaler -> SelectKBest"]
    D --> E["Train & Compare 4 Models<br/>LogReg, RF, SVM, XGBoost"]
    E --> F["Save Best .joblib Model<br/>+ model_registry.json"]
    F --> G["Streamlit Web App<br/>Validation -> Prediction -> Advice & Charts"]
```

### Folder Structure (What Each File Does)
- `app.py` — Main entry point for Streamlit; configures the page, medical CSS theme, and sidebar navigation across all 5 pages.
- `views/home.py` — **Home / Dashboard**: KPI summary cards, 4-model benchmark charts, confusion matrices, ROC curves, feature importances, and class distribution charts.
- `views/diabetes.py`, `views/heart.py`, `views/parkinsons.py` — Thin wrappers calling `views/disease_prediction.py`, which renders the patient input form, quick sample buttons, validation, Red/Green result cards, probability gauge, and advice.
- `views/about.py` — **About / How it Works**: Documentation of architecture, datasets, and clinical disclaimer.
- `src/config.py` — Central settings: dataset URLs, feature definitions, valid min/max bounds, normal medical ranges, Low-Risk / High-Risk sample profiles, and health recommendations.
- `src/data_loader.py` — Downloads (if missing) and loads the raw datasets into Pandas DataFrames.
- `src/preprocessing.py` — Cleans impossible zero values and `?` markers, removes duplicates, and builds the scikit-learn preprocessing steps (`SimpleImputer`, `StandardScaler`, `SelectKBest`).
- `src/train_models.py` — Trains and compares the 4 models using 5-fold Stratified Cross-Validation + 20% holdout test split, selects the best model, and saves `.joblib` files + `models/model_registry.json`.
- `src/predictor.py` — Validates patient inputs, loads the saved `.joblib` model, predicts risk probabilities, and generates specific biomarker observations and advice.
- `src/ui_components.py` — Medical blue/white/green CSS, KPI cards, Red/Green result cards, and all Plotly charts.
- `scripts/run_pipeline.py` — One-command CLI script that downloads data, preprocesses, trains all 12 models (4 models × 3 diseases), and saves artifacts.
- `tests/test_pipeline.py` — Automated `pytest` suite (9 tests) verifying data loading, cleaning, artifacts, validation, and predictions.

---

## 3. Datasets & Preprocessing Methods

### A. The Three Real Medical Datasets
1. **Diabetes — Pima Indians Diabetes Dataset (NIDDK / UCI)**
   - **Records:** 768 patients (614 train / 154 test)
   - **Class Balance:** 268 Positive (34.9%), 500 Negative (65.1%)
   - **Features (8):** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
   - **Real-world issue fixed:** In this raw dataset, missing lab values were recorded as `0` (for example, `Glucose = 0`, `BMI = 0`, `Insulin = 0` — medically impossible for a living person!). Our cleaner detected **652** impossible zeros (`374` in Insulin, `227` in SkinThickness, `35` in BloodPressure, `11` in BMI, `5` in Glucose) and converted them to `NaN` so they can be imputed properly.

2. **Heart Disease — Combined Heart Disease UCI Dataset (4 Medical Centers)**
   - **Sources combined:** Cleveland (303) + Hungarian (294) + Switzerland (123) + VA Long Beach (200) = **920 raw rows** → **918 clean rows** after removing 2 duplicate rows (734 train / 184 test).
   - **Class Balance:** 508 Positive (55.3%), 410 Negative (44.7%)
   - **Features (13):** `age`, `sex`, `cp` (chest pain type), `trestbps` (resting BP), `chol` (cholesterol), `fbs` (fasting blood sugar > 120), `restecg`, `thalach` (max heart rate), `exang` (exercise angina), `oldpeak` (ST depression), `slope`, `ca` (major vessels), `thal` (thalassemia scan).
   - **Real-world issue fixed:** Raw UCI files encode missing values as `?` and some Switzerland records had `chol = 0` or `trestbps = 0`. Our cleaner detected **1,925** missing markers (`?` and impossible `0`s) and converted the multi-class `num` column (`0, 1, 2, 3, 4`) into binary `target` (`0` = No Disease, `1` = Heart Disease Present).

3. **Parkinson's Disease — Oxford Parkinson's Voice Dataset (UCI)**
   - **Records:** 195 sustained vowel phonation recordings (156 train / 39 test), 0 missing values.
   - **Class Balance:** 147 Positive (75.4%), 48 Negative (24.6%)
   - **Features (22):** Acoustic measurements grouped into:
     - *Fundamental Frequency:* `MDVP:Fo(Hz)`, `Fhi`, `Flo`
     - *Jitter (frequency instability):* `Jitter(%)`, `Jitter(Abs)`, `RAP`, `PPQ`, `DDP`
     - *Shimmer (amplitude instability):* `Shimmer`, `Shimmer(dB)`, `APQ3`, `APQ5`, `APQ`, `DDA`
     - *Harmonics & Nonlinear Dynamics:* `NHR`, `HNR`, `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE`
   - **Cleaning:** Dropped the non-numeric `name` identifier column (`phon_R01_S01_1`, etc.) so the model learns only from acoustic measurements.

---

### B. Preprocessing Methods Explained (And Why We Use Them)

1. **Zero-to-`NaN` & `?` Conversion + Deduplication (`src/preprocessing.py`)**
   - Prevents the model from thinking a missing lab value (`0`) means "zero glucose" or "zero cholesterol", and prevents duplicate rows from inflating test accuracy.

2. **Median Imputation (`SimpleImputer(strategy="median")`)**
   - Replaces `NaN` values with the **median** of that feature (computed only on training data).
   - *Why Median instead of Mean?* Medical features like `Insulin` and `Cholesterol` are skewed and have outliers; the median is robust against extreme outliers.

3. **Feature Scaling (`StandardScaler`)**
   - Transforms every feature so it has **mean = 0** and **standard deviation = 1**:
     $$z = \frac{x - \mu}{\sigma}$$
   - *Why needed?* Features have wildly different scales (e.g., `Glucose` ~ 120 vs `DiabetesPedigreeFunction` ~ 0.4; `Fo(Hz)` ~ 180 vs `Jitter(Abs)` ~ 0.00002). Without scaling, distance/margin algorithms like **SVM** and **Logistic Regression** would be dominated by large-number features.

4. **Feature Selection (`SelectKBest(score_func=f_classif)`)**
   - Uses the **ANOVA F-test** to measure how strongly each feature separates Healthy (`0`) vs Disease (`1`) patients, and keeps the top `K` features:
     - Diabetes: keeps **7 of 8** features (top: `Glucose`, `BMI`, `Insulin`, `Age`, `SkinThickness`; filters out `DiabetesPedigreeFunction` which had the lowest univariate F-score).
     - Heart Disease: keeps **11 of 13** features (top: `cp`, `exang`, `thalach`, `oldpeak`, `thal`; filters out `fbs` and `restecg`).
     - Parkinson's: keeps **14 of 22** features (top: `spread1`, `PPE`, `spread2`, `HNR`, `MDVP:Shimmer`; filters out 8 redundant/collinear jitter & nonlinear features).
   - *Why needed?* Reduces noise, removes redundant correlated features (especially in Parkinson's voice data), prevents overfitting, and speeds up training.

5. **Why a `scikit-learn` `Pipeline`? (Crucial Viva Point: No Data Leakage!)**
   - If you impute and scale the *entire* dataset before splitting train/test, information from the test set leaks into the training statistics (**data leakage**).
   - By putting `SimpleImputer` → `StandardScaler` → `SelectKBest` → `Classifier` inside a `Pipeline`, `fit()` only learns medians, means, standard deviations, and F-scores from the **training folds**!

6. **Handling Class Imbalance (`class_weight="balanced"` / `scale_pos_weight`)**
   - Notice Diabetes has 65% negative vs 35% positive, and Parkinson's has 75% positive vs 25% negative.
   - Using `class_weight="balanced"` (and `scale_pos_weight = neg/pos` in XGBoost) penalizes mistakes on the minority class more heavily so the model doesn't just predict the majority class.

---

## 4. Machine Learning Algorithms Explained (Simple + Viva Depth)

For **each** of the 3 diseases, we train and compare **4 distinct ML algorithms**:

### 1. Logistic Regression
- **How it works:** Computes a weighted sum of the scaled features and passes it through a **Sigmoid** function $\sigma(z) = \frac{1}{1 + e^{-z}}$ to output a probability between `0` and `1`. Draws a **linear decision boundary** between Healthy and Disease patients.
- **Role in project:** Strong, interpretable linear baseline. Fast to train and works well when risk increases linearly with biomarkers (e.g., higher glucose → higher risk).
- **Limitation:** Cannot naturally capture complex non-linear interactions (e.g., high BMI + older age + specific chest pain combinations).

### 2. Random Forest (`n_estimators=300, max_depth=8, min_samples_leaf=3`)
- **How it works:** An **ensemble (bagging)** method that builds 300 independent Decision Trees, each trained on a random bootstrap sample of patients and random feature subsets. For a new patient, all 300 trees vote and the average probability is returned.
- **Why it won for Diabetes (Accuracy 74.68%, Recall 77.78%, F1 68.29%, AUC 0.8228):**
  - Pima Diabetes has noisy measurements and many imputed missing values (`Insulin`, `SkinThickness`). Bagging 300 shallow trees (`max_depth=8`) averages out noise and avoids overfitting while capturing non-linear thresholds (like `Glucose > 140` AND `BMI > 30`).

### 3. Support Vector Machine — SVM with RBF Kernel (`CalibratedClassifierCV(SVC(kernel="rbf", C=2.0))`)
- **How it works:** Finds the optimal separating boundary (hyperplane) that maximizes the **margin** (safety gap) between Healthy and Disease patients. Using the **RBF (Radial Basis Function) kernel**, it projects data into a higher-dimensional space so curved/non-linear medical boundaries become separable.
- **Why wrapped in `CalibratedClassifierCV`?** Standard `SVC` outputs raw distances from the hyperplane rather than calibrated probabilities; `CalibratedClassifierCV` converts those distances into reliable `0%–100%` risk probabilities (and avoids scikit-learn's deprecated `probability=True` warning).
- **Why it won for Heart Disease (Accuracy 82.61%, Recall 87.25%, F1 84.76%, AUC 0.8792):**
  - With 11 standardized cardiovascular features and ~918 records, RBF SVM captures smooth, non-linear combinations of chest pain, ST depression, max heart rate, and thalassemia scan results with high sensitivity (87.25% recall!).

### 4. XGBoost (`n_estimators=250, max_depth=4, learning_rate=0.05`)
- **How it works:** **Extreme Gradient Boosting** builds trees **sequentially** (unlike Random Forest which builds trees independently in parallel). Each new small tree (`max_depth=4`) focuses specifically on correcting the errors/residuals made by the previous trees, using gradient descent and built-in L1/L2 regularization.
- **Why it won for Parkinson's Disease (Accuracy 89.74%, Precision 96.30%, Recall 89.66%, F1 92.86%, AUC 0.9690):**
  - Acoustic voice biomarkers (`PPE`, `MDVP:APQ`, `spread1`) have subtle, sharp non-linear interactions. Gradient boosting excels at squeezing maximum predictive signal out of structured tabular biomarkers.

---

## 5. How We Evaluate & Choose the Best Model

### Train/Test Split & Cross-Validation
- **80% Training / 20% Holdout Test Split** (`stratify=y, random_state=42`): `stratify=y` guarantees the exact same disease vs. healthy ratio in both train and test sets.
- **5-Fold Stratified Cross-Validation (`StratifiedKFold`)**: Splits the 80% training data into 5 parts, trains on 4 and validates on 1 five times, and averages the scores. This proves the model isn't just lucky on one split.

### The 5 Metrics Explained
1. **Accuracy** = $\frac{TP + TN}{TP + TN + FP + FN}$ — Overall % of correct predictions. *(Can be misleading if one class is rare.)*
2. **Precision** = $\frac{TP}{TP + FP}$ — Out of everyone predicted "Disease Detected", how many actually had the disease? *(Low false alarms.)*
3. **Recall (Sensitivity)** = $\frac{TP}{TP + FN}$ — Out of all truly sick patients, how many did our AI catch? **Very important in medicine** because missing a sick patient (False Negative) is dangerous!
4. **F1-Score** = $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ — Harmonic mean balancing Precision and Recall.
5. **ROC-AUC** (0.5 to 1.0) — Measures how well the model separates sick vs. healthy patients across **all** probability thresholds (`1.0` = perfect separation, `0.5` = random coin flip).

### Model Selection Rule in Code (`src/train_models.py`)
We automatically select the best model per disease by prioritizing:
**`F1-Score` → `ROC-AUC` → `Recall` → `Accuracy`**.
This ensures we don't pick a model that gets high accuracy by ignoring sick patients.

### Complete Verified Results Table
| Disease | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Diabetes** | Logistic Regression | 70.78% | 57.14% | 66.67% | 61.54% | 0.8031 |
| **Diabetes** | **Random Forest ★** | **74.68%** | 60.87% | **77.78%** | **68.29%** | 0.8228 |
| **Diabetes** | SVM (RBF) | 73.38% | 62.75% | 59.26% | 60.95% | 0.8052 |
| **Diabetes** | XGBoost | 75.32% | 62.90% | 72.22% | 67.24% | 0.8235 |
| **Heart** | Logistic Regression | 79.89% | 82.83% | 80.39% | 81.59% | 0.8863 |
| **Heart** | Random Forest | 82.07% | 83.50% | 84.31% | 83.90% | 0.9038 |
| **Heart** | **SVM (RBF) ★** | **82.61%** | 82.41% | **87.25%** | **84.76%** | 0.8792 |
| **Heart** | XGBoost | 82.61% | 83.65% | 85.29% | 84.47% | 0.8894 |
| **Parkinson's** | Logistic Regression | 74.36% | 91.30% | 72.41% | 80.77% | 0.9241 |
| **Parkinson's** | Random Forest | 89.74% | 96.30% | 89.66% | 92.86% | 0.9621 |
| **Parkinson's** | SVM (RBF) | 87.18% | 96.15% | 86.21% | 90.91% | 0.9448 |
| **Parkinson's** | **XGBoost ★** | **89.74%** | **96.30%** | **89.66%** | **92.86%** | **0.9690** |

*(Note: For Diabetes, XGBoost had slightly higher accuracy 75.32% vs 74.68%, but Random Forest won because it achieved higher **F1-Score (68.29%)** and caught more positive cases (**Recall 77.78%** vs 72.22%)! For Parkinson's, XGBoost and Random Forest tied on F1 92.86%, and XGBoost won the ROC-AUC tiebreaker 0.9690 vs 0.9621. That's a great insight to tell your teacher!)*

---

## 6. Every Graph in the App Explained (How to Explain Them Live)

### 1. Model Benchmark Grouped Bar Chart (`build_model_comparison_chart`)
- **Where:** Home Dashboard & inside each Disease page's expander.
- **What it shows:** X-axis lists the 5 metrics (*Accuracy, Precision, Recall, F1-Score, ROC-AUC*); each group has 4 colored bars representing the 4 algorithms.
- **How to explain:** *"This lets us visually compare all four algorithms side by side on the exact same holdout test set so we can prove why the winning model was selected instead of picking a model blindly."*

### 2. Confusion Matrix Heatmap (`build_confusion_matrix_chart`)
- **Where:** Home Dashboard (with dropdown to inspect any of the 4 models) & Disease pages.
- **What it shows:** A 2×2 grid comparing **Actual Class** (rows) vs **Predicted Class** (columns):
  - **Top-Left (True Negative, TN):** Healthy patient correctly predicted Safe.
  - **Top-Right (False Positive, FP):** Healthy patient flagged as Risk (false alarm).
  - **Bottom-Left (False Negative, FN):** Sick patient missed by the model *(most critical error in healthcare!)*.
  - **Bottom-Right (True Positive, TP):** Sick patient correctly detected.
- **Example you can read live (Heart Disease SVM):** `[[63, 19], [13, 89]]` → Out of 102 actual heart disease patients in the test set (`13 + 89`), the model caught **89** and only missed **13** (87.25% Recall).

### 3. ROC Curve Comparison (`build_roc_curve_chart`)
- **Where:** Home Dashboard.
- **What it shows:** Plots **True Positive Rate (Recall)** on the Y-axis against **False Positive Rate** on the X-axis at every probability threshold, with a dashed diagonal line (`AUC = 0.50`) representing random guessing.
- **How to explain:** *"The closer a curve bows toward the top-left corner, the better the model separates sick vs. healthy patients. The area under that curve is the ROC-AUC—for instance, XGBoost achieves 0.969 on Parkinson's."*

### 4. Top Biomarker Feature Importance Chart (`build_feature_importance_chart`)
- **Where:** Home Dashboard & Disease pages.
- **What it shows:** Horizontal bar chart ranking the most influential clinical features used by the winning model (normalized to sum to 100%).
  - **Diabetes (Random Forest):** `Glucose` (34.4%), `BMI` (19.3%), `Age` (14.3%)
  - **Heart (SVM / ANOVA fallback since RBF SVM has no tree importances):** `cp` (22.7%), `exang` (18.7%), `thalach` (15.1%)
  - **Parkinson's (XGBoost):** `PPE` (18.1%), `MDVP:APQ` (16.1%), `spread1` (15.5%)
- **How to explain:** *"This adds clinical explainability—it confirms the AI is relying on medically meaningful biomarkers like Glucose and BMI rather than noise."*

### 5. Class Distribution Donut Chart (Home Dashboard)
- **Where:** Home Dashboard (bottom right).
- **What it shows:** Proportion of Negative (Healthy) vs Positive (Disease) cases in the cleaned dataset.
- **How to explain:** *"It shows dataset balance—which is why we used `class_weight='balanced'` and F1/ROC-AUC metrics rather than relying only on raw accuracy."*

### 6. Risk Probability Gauge (`build_probability_gauge`)
- **Where:** Appears immediately after clicking **Predict** on any disease page.
- **What it shows:** A `0%–100%` speedometer-style gauge with three background zones:
  - **Green zone (0–45%):** Low Risk
  - **Yellow zone (45–70%):** Moderate / Borderline Risk
  - **Red zone (70–100%):** High Risk
  - Vertical blue line at `50%` marks the decision threshold.
- **How to explain:** *"Instead of giving only a Yes/No answer, the gauge shows model confidence and risk tier alongside specific biomarker warnings and health advice."*

---

## 7. Step-by-Step Live Demo Script (5 Minutes)

### Before Walking In (Launch Command)
Open PowerShell in the project folder and run:
```powershell
cd C:\Users\zm907\.gemini\antigravity\scratch\multi-disease-prediction-system
.\.venv\Scripts\streamlit.exe run app.py
```
Keep it open in your browser (`http://localhost:8501`).

### Demo Flow to Present to Your Teacher
1. **Start on Home / Dashboard (1 min):**
   - Point out the top KPI cards: **1,881** total patient records (`768 + 918 + 195`), **3** diseases, **12** benchmarked models, and mean ROC-AUC (**0.890**).
   - Switch the dropdown between *Diabetes*, *Heart Disease*, and *Parkinson's* to show the grouped bar chart, confusion matrix, ROC curve, and feature importance updating dynamically.
   - Expand **"View Feature Selection (ANOVA F-Score) Report"** to show how irrelevant/redundant features were filtered out automatically.
2. **Demo Diabetes Prediction — Safe Case (1 min):**
   - Navigate to **Diabetes Prediction** in the sidebar.
   - Click **"Load Low-Risk Profile"** → click **"Predict Diabetes Risk"**.
   - Show the **Green Safe Card**, low probability gauge, and preventive tips.
3. **Demo Heart Disease Prediction — High-Risk Case (1.5 min):**
   - Navigate to **Heart Disease Prediction**.
   - Click **"Load High-Risk Profile"** (notice human-readable medical dropdowns like *"4 — Asymptomatic"* and *"7 — Reversible Defect"* instead of raw numbers).
   - Click **"Predict Heart Disease Risk"**.
   - Show the **Red Risk Card**, high probability gauge, specific biomarker observations (high BP, cholesterol 286 mg/dL, exercise angina, ST depression, 2 vessels), and cardiology recommendations.
4. **Demo Input Validation & Parkinson's Voice Screening (1 min):**
   - Navigate to **Parkinson's Prediction**.
   - Show the 22 voice biomarkers neatly organized into 4 acoustic sections, load **"Load Parkinson's Voice Sample"**, and predict.
   - Briefly show how `min/max` bounds and `validate_patient_inputs` prevent invalid inputs (e.g., negative glucose or age > 100).
5. **Wrap Up on About / How it Works (30 sec):**
   - Show the leak-free ML pipeline summary, feature specification tables, and responsible medical disclaimer.
   - *(Bonus)* If your teacher wants to see code/tests, run `.\.venv\Scripts\python.exe -m pytest -v` in PowerShell to show all **9 automated tests passing**.

---

## 8. Top Viva Questions & Strong Answers

**Q1: Why did you put `SimpleImputer`, `StandardScaler`, and `SelectKBest` inside a `Pipeline` instead of running them before `train_test_split`?**  
**A:** To prevent **data leakage**. If we compute the median, mean, or standard deviation on the whole dataset before splitting, test-set information leaks into training and makes accuracy look artificially high. Inside `sklearn.pipeline.Pipeline`, those statistics are learned strictly from the training fold.

**Q2: Why did you convert `0` values to `NaN` in the Diabetes dataset?**  
**A:** In the Pima Indians Diabetes dataset, missing values were encoded as `0` in columns like `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`. A living patient cannot have `0` glucose or `0` BMI, so treating `0` as a real number would corrupt the model. Converting them to `NaN` lets `SimpleImputer(strategy="median")` impute realistic clinical values.

**Q3: Why did Random Forest win for Diabetes even though XGBoost had 75.32% accuracy vs 74.68%?**  
**A:** In medical screening, **Accuracy alone can be misleading** when classes are imbalanced. Missing a diabetic patient (False Negative) is worse than a false alarm. Our selection criterion prioritizes **F1-Score** and **ROC-AUC** (with Recall tie-breaker): Random Forest achieved a higher **F1-Score (68.29% vs 67.24%)** and significantly higher **Recall (77.78% vs 72.22%)**, meaning it caught more true diabetes cases.

**Q4: Why does SVM use `CalibratedClassifierCV`?**  
**A:** Standard SVM finds a geometric margin (decision hyperplane) and does not natively output calibrated probabilities. Wrapping `SVC(kernel="rbf")` in `CalibratedClassifierCV` fits sigmoid calibration over cross-validation folds so `predict_proba()` gives reliable risk percentages for our probability gauge.

**Q5: How did you handle the 4 different Heart Disease UCI files (`cleveland`, `hungarian`, `switzerland`, `va`)?**  
**A:** We combined all 4 clinical cohorts (920 raw rows → 918 after removing 2 duplicates), standardized `?` missing markers and zero cholesterol/BP entries as `NaN`, and binarized the target column `num` (`0` → 0 healthy, `1–4` → 1 heart disease present).

**Q6: Why is `SelectKBest` useful, especially on Parkinson's?**  
**A:** The Parkinson's dataset has 22 acoustic features where several jitter and shimmer variants are strongly correlated (multicollinear). `SelectKBest(f_classif)` ranks biomarkers by ANOVA F-score and keeps the top 14, removing redundant features and reducing overfitting on 195 samples.

**Q7: What is the difference between Random Forest and XGBoost?**  
**A:** Random Forest uses **Bagging** (trains 300 deep-ish trees independently in parallel on bootstrap samples to reduce variance). XGBoost uses **Gradient Boosting** (trains shallow trees sequentially, where each new tree learns to correct the residual errors of prior trees, reducing bias).

**Q8: Is this system meant to replace doctors?**  
**A:** No. As stated in our UI disclaimer, it is a **clinical decision-support and educational screening prototype** trained on historical research datasets. Positive flags recommend confirmatory clinical lab tests and consultation with a qualified physician.

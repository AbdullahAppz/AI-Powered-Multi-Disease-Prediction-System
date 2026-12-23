"""Train, evaluate, compare, and persist ML models for each disease."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import DISEASE_CONFIG, MODELS_DIR, PROCESSED_DATA_DIR, REGISTRY_PATH
from src.preprocessing import (
    build_preprocessing_steps,
    get_feature_selection_report,
    prepare_and_save_datasets,
)

RANDOM_STATE = 42


def build_candidate_models(scale_pos_weight: float = 1.0) -> Dict[str, Any]:
    """Instantiate the four candidate classifiers with tuned medical-screening defaults."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(
                kernel="rbf",
                C=2.0,
                gamma="scale",
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            cv=3,
            ensemble=False,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _extract_model_importances(
    pipeline: Pipeline,
    feature_names: List[str],
) -> List[Dict[str, Any]]:
    """Extract normalized feature importances mapped back to original feature names."""
    selector = pipeline.named_steps["selector"]
    clf = pipeline.named_steps["classifier"]
    support = selector.get_support()
    selected_features = [f for f, keep in zip(feature_names, support) if keep]

    raw_importances: np.ndarray | None = None
    if hasattr(clf, "feature_importances_"):
        raw_importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_importances = np.abs(np.asarray(clf.coef_, dtype=float)).ravel()

    if raw_importances is None or len(raw_importances) != len(selected_features):
        # Fallback to ANOVA F-scores from selector
        scores = np.nan_to_num(selector.scores_[support], nan=0.0)
        raw_importances = scores

    total = float(np.sum(raw_importances))
    if total > 0:
        norm = raw_importances / total
    else:
        norm = np.ones_like(raw_importances) / max(len(raw_importances), 1)

    items = [
        {"feature": feat, "importance": round(float(val), 4)}
        for feat, val in zip(selected_features, norm)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def train_and_evaluate_disease(
    disease_key: str,
    df: pd.DataFrame,
    dataset_stats: Dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Run train/test split, 5-fold CV, model comparison, and save best pipeline."""
    cfg = DISEASE_CONFIG[disease_key]
    feature_names = [f["name"] for f in cfg["features"]]
    target_col = cfg["target_col"]
    k_features = min(int(cfg["select_k_features"]), len(feature_names))

    X = df[feature_names].copy()
    y = df[target_col].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    candidates = build_candidate_models(scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    model_results: Dict[str, Dict[str, Any]] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}

    for model_name, clf in candidates.items():
        steps = build_preprocessing_steps(k_features=k_features) + [("classifier", clf)]
        pipeline = Pipeline(steps=steps)

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
            n_jobs=-1,
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        # Downsample ROC curve points cleanly for lightweight JSON storage
        step = max(len(fpr) // 50, 1)
        fpr_pts = [round(float(x), 4) for x in fpr[::step]]
        tpr_pts = [round(float(x), 4) for x in tpr[::step]]
        if fpr_pts[-1] != 1.0 or tpr_pts[-1] != 1.0:
            fpr_pts.append(1.0)
            tpr_pts.append(1.0)

        metrics = {
            "model_name": model_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "confusion_matrix": cm.tolist(),
            "roc_curve": {"fpr": fpr_pts, "tpr": tpr_pts},
        }
        model_results[model_name] = metrics
        fitted_pipelines[model_name] = pipeline

    # Select best model prioritizing F1-score, then ROC-AUC, then Recall (critical in medical screening)
    best_model_name = max(
        model_results.keys(),
        key=lambda m: (
            model_results[m]["f1_score"],
            model_results[m]["roc_auc"],
            model_results[m]["recall"],
            model_results[m]["accuracy"],
        ),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{disease_key}_best_model.joblib"
    joblib.dump(best_pipeline, model_path)

    feature_selection = get_feature_selection_report(best_pipeline, feature_names)
    feature_importances = _extract_model_importances(best_pipeline, feature_names)

    return {
        "disease": disease_key,
        "display_name": cfg["display_name"],
        "dataset_name": cfg["dataset_name"],
        "dataset_stats": dataset_stats,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "total_features": len(feature_names),
        "selected_features_count": k_features,
        "best_model": best_model_name,
        "best_model_path": str(model_path.relative_to(models_dir.parent)).replace("\\", "/"),
        "best_metrics": model_results[best_model_name],
        "models": model_results,
        "feature_selection": feature_selection,
        "feature_importances": feature_importances,
    }


def run_full_training_pipeline(
    processed_dir: Path = PROCESSED_DATA_DIR,
    models_dir: Path = MODELS_DIR,
    registry_path: Path = REGISTRY_PATH,
) -> Dict[str, Any]:
    """Execute end-to-end preprocessing, training, evaluation, and registry persistence."""
    dataset_summaries = prepare_and_save_datasets(processed_dir=processed_dir)

    csv_map = {
        "diabetes": processed_dir / "diabetes_cleaned.csv",
        "heart": processed_dir / "heart_cleaned.csv",
        "parkinsons": processed_dir / "parkinsons_cleaned.csv",
    }

    registry: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "cv_folds": 5,
        "diseases": {},
    }

    for disease_key, csv_path in csv_map.items():
        df = pd.read_csv(csv_path)
        disease_report = train_and_evaluate_disease(
            disease_key=disease_key,
            df=df,
            dataset_stats=dataset_summaries[disease_key],
            models_dir=models_dir,
        )
        registry["diseases"][disease_key] = disease_report

    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry

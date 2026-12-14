import time
from typing import Dict, Callable, Tuple, List
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

from src.preprocessing import build_preprocessor


# ---------------------------------------------------------
# 1. Model Factories (Fresh instance per CV fold)
# ---------------------------------------------------------
def get_classification_models(
    task_type: str = "binary", random_state: int = 42
) -> Dict[str, Tuple[Callable, bool]]:
    """
    Return dict of {model_name: (factory_fn, scale_features)}.
    - scale_features=True  for Linear & Neural models
    - scale_features=False for Tree & Boosting models
    """
    xgb_eval = "logloss" if task_type == "binary" else "mlogloss"
    lgb_obj = "binary" if task_type == "binary" else "multiclass"

    return {
        "LogisticRegression": (
            lambda: LogisticRegression(max_iter=1000, random_state=random_state),
            True,
        ),
        "DecisionTree": (
            lambda: DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=20, random_state=random_state
            ),
            False,
        ),
        "RandomForest": (
            lambda: RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=10,
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
        ),
        "XGBoost": (
            lambda: XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric=xgb_eval,
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
        ),
        "LightGBM": (
            lambda: LGBMClassifier(
                objective=lgb_obj,
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
        ),
        "MLP_NeuralNet": (
            lambda: MLPClassifier(
                hidden_layer_sizes=(64, 32),
                batch_size=512,
                max_iter=60,
                early_stopping=True,
                n_iter_no_change=6,
                random_state=random_state,
            ),
            True,
        ),
    }


def get_regression_models(
    random_state: int = 42,
) -> Dict[str, Tuple[Callable, bool]]:
    """Return dict of {model_name: (factory_fn, scale_features)} for regression."""
    return {
        "RidgeRegression": (
            lambda: Ridge(alpha=1.0),
            True,
        ),
        "DecisionTree": (
            lambda: DecisionTreeRegressor(
                max_depth=8, min_samples_leaf=20, random_state=random_state
            ),
            False,
        ),
        "RandomForest": (
            lambda: RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=10,
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
        ),
        "XGBoost": (
            lambda: XGBRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
        ),
        "LightGBM": (
            lambda: LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
        ),
        "MLP_NeuralNet": (
            lambda: MLPRegressor(
                hidden_layer_sizes=(64, 32),
                batch_size=512,
                max_iter=60,
                early_stopping=True,
                n_iter_no_change=6,
                random_state=random_state,
            ),
            True,
        ),
    }


# ---------------------------------------------------------
# 2. Leakage-Free 5-Fold CV Runners
# ---------------------------------------------------------
def run_classification_cv(
    df_train: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    task_type: str = "binary",
    include_psych: bool = False,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run leakage-free Stratified K-Fold CV and return (summary_df, fold_df)."""
    X = df_train[feature_cols].reset_index(drop=True)
    y = df_train[target_col].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    models = get_classification_models(task_type=task_type, random_state=random_state)

    fold_records = []

    for model_name, (model_fn, scale_flag) in models.items():
        t_model_start = time.time()
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
            t0 = time.time()

            # Fit preprocessor ONLY on training fold (Zero Leakage)
            pre = build_preprocessor(
                include_psych=include_psych, scale_features=scale_flag
            )
            X_tr = pre.fit_transform(X.iloc[tr_idx])
            X_va = pre.transform(X.iloc[va_idx])
            y_tr, y_va = y.iloc[tr_idx].to_numpy(), y.iloc[va_idx].to_numpy()

            model = model_fn()
            model.fit(X_tr, y_tr)
            fit_sec = time.time() - t0

            y_pred = model.predict(X_va)
            y_prob = model.predict_proba(X_va)

            row = {
                "Model": model_name,
                "Fold": fold_idx,
                "Accuracy": accuracy_score(y_va, y_pred),
                "MCC": matthews_corrcoef(y_va, y_pred),
                "Fit_Time_Sec": fit_sec,
            }

            if task_type == "binary":
                row["Precision"] = precision_score(y_va, y_pred, zero_division=0)
                row["Recall"] = recall_score(y_va, y_pred, zero_division=0)
                row["F1"] = f1_score(y_va, y_pred, zero_division=0)
                row["ROC_AUC"] = roc_auc_score(y_va, y_prob[:, 1])
                row["PR_AUC"] = average_precision_score(y_va, y_prob[:, 1])
            else:
                row["Macro_F1"] = f1_score(y_va, y_pred, average="macro", zero_division=0)
                row["OVR_ROC_AUC"] = roc_auc_score(
                    y_va, y_prob, multi_class="ovr", average="macro"
                )

            fold_records.append(row)

        print(f"  [Done] {model_name:<20} ({time.time() - t_model_start:.1f}s)")

    fold_df = pd.DataFrame(fold_records)
    metric_cols = [c for c in fold_df.columns if c not in ["Model", "Fold"]]

    summary_rows = []
    for model_name in models.keys():
        sub = fold_df[fold_df["Model"] == model_name]
        s_row = {"Model": model_name}
        for m in metric_cols:
            s_row[f"{m}_Mean"] = sub[m].mean()
            s_row[f"{m}_Std"] = sub[m].std(ddof=1)
        summary_rows.append(s_row)

    sort_col = "ROC_AUC_Mean" if task_type == "binary" else "OVR_ROC_AUC_Mean"
    summary_df = pd.DataFrame(summary_rows).sort_values(by=sort_col, ascending=False).reset_index(drop=True)
    return summary_df, fold_df


def run_regression_cv(
    df_train: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    include_psych: bool = False,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run leakage-free K-Fold CV for regression and return (summary_df, fold_df)."""
    X = df_train[feature_cols].reset_index(drop=True)
    y = df_train[target_col].reset_index(drop=True)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    models = get_regression_models(random_state=random_state)

    fold_records = []

    for model_name, (model_fn, scale_flag) in models.items():
        t_model_start = time.time()
        for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
            t0 = time.time()

            # Fit preprocessor ONLY on training fold (Zero Leakage)
            pre = build_preprocessor(
                include_psych=include_psych, scale_features=scale_flag
            )
            X_tr = pre.fit_transform(X.iloc[tr_idx])
            X_va = pre.transform(X.iloc[va_idx])
            y_tr, y_va = y.iloc[tr_idx].to_numpy(), y.iloc[va_idx].to_numpy()

            model = model_fn()
            model.fit(X_tr, y_tr)
            fit_sec = time.time() - t0

            y_pred = model.predict(X_va)
            rmse = float(np.sqrt(mean_squared_error(y_va, y_pred)))

            fold_records.append(
                {
                    "Model": model_name,
                    "Fold": fold_idx,
                    "RMSE": rmse,
                    "MAE": mean_absolute_error(y_va, y_pred),
                    "R2": r2_score(y_va, y_pred),
                    "Fit_Time_Sec": fit_sec,
                }
            )

        print(f"  [Done] {model_name:<20} ({time.time() - t_model_start:.1f}s)")

    fold_df = pd.DataFrame(fold_records)
    metric_cols = ["RMSE", "MAE", "R2", "Fit_Time_Sec"]

    summary_rows = []
    for model_name in models.keys():
        sub = fold_df[fold_df["Model"] == model_name]
        s_row = {"Model": model_name}
        for m in metric_cols:
            s_row[f"{m}_Mean"] = sub[m].mean()
            s_row[f"{m}_Std"] = sub[m].std(ddof=1)
        summary_rows.append(s_row)

    summary_df = pd.DataFrame(summary_rows).sort_values(by="R2_Mean", ascending=False).reset_index(drop=True)
    return summary_df, fold_df
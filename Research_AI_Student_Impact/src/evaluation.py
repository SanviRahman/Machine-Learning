from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------
# 1. Multiple Comparison Correction (Holm-Bonferroni)
# ---------------------------------------------------------
def holm_bonferroni(p_values: List[float]) -> np.ndarray:
    """Adjust p-values for multiple pairwise hypothesis tests."""
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)
    order = np.argsort(p_arr)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_arr[idx] * (m - rank)
        running_max = max(running_max, val)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


# ---------------------------------------------------------
# 2. Paired t-test + Cohen's dz on 5-Fold CV Results
# ---------------------------------------------------------
def paired_cv_significance_table(
    fold_df: pd.DataFrame,
    metric_col: str,
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Compare the top-ranked CV model against every other model across identical folds.
    Reports Mean Diff, 95% CI, Paired t-stat, Raw p-value, Holm-adjusted p-value, and Cohen's dz.
    Note: With k=5 folds, Wilcoxon has min p=0.0625, so paired t-test + effect size is used here
    and corroborated with Paired Bootstrap (B=1000) on the 10,000-sample Hold-Out Test Set.
    """
    means = fold_df.groupby("Model")[metric_col].mean()
    best_model = means.idxmax() if higher_is_better else means.idxmin()

    best_scores = (
        fold_df[fold_df["Model"] == best_model]
        .sort_values("Fold")[metric_col]
        .to_numpy()
    )

    rows = []
    other_models = [m for m in means.index if m != best_model]

    for comp_model in other_models:
        comp_scores = (
            fold_df[fold_df["Model"] == comp_model]
            .sort_values("Fold")[metric_col]
            .to_numpy()
        )
        diffs = best_scores - comp_scores if higher_is_better else comp_scores - best_scores
        mean_diff = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1))
        se_diff = sd_diff / np.sqrt(len(diffs))

        if sd_diff == 0:
            t_stat, p_val, cohens_dz = 0.0, 1.0, 0.0
            ci_low, ci_high = mean_diff, mean_diff
        else:
            t_stat, p_val = stats.ttest_rel(best_scores, comp_scores)
            cohens_dz = mean_diff / sd_diff
            t_crit = stats.t.ppf(1 - alpha / 2, df=len(diffs) - 1)
            ci_low = mean_diff - t_crit * se_diff
            ci_high = mean_diff + t_crit * se_diff

        rows.append(
            {
                "Best_Model": best_model,
                "Compared_Model": comp_model,
                "Mean_Diff": mean_diff,
                "CI_95_Low": ci_low,
                "CI_95_High": ci_high,
                "t_stat": float(t_stat),
                "p_raw": float(p_val),
                "Cohens_dz": float(cohens_dz),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df["p_holm"] = holm_bonferroni(res_df["p_raw"].tolist())
    res_df["Significant_Holm_0.05"] = res_df["p_holm"] < alpha
    return res_df.sort_values("p_holm").reset_index(drop=True)


# ---------------------------------------------------------
# 3. Paired Bootstrap Test on Hold-Out Test Set (N=10,000)
# ---------------------------------------------------------
def paired_bootstrap_comparison(
    y_true: np.ndarray,
    pred_best: np.ndarray,
    pred_baseline: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Compute point estimates, 95% percentile bootstrap CIs, and two-sided paired bootstrap p-value
    comparing Best Model vs Baseline on the exact same held-out test instances.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    pred_best = np.asarray(pred_best)
    pred_baseline = np.asarray(pred_baseline)

    n = len(y_true)
    best_point = float(metric_fn(y_true, pred_best))
    base_point = float(metric_fn(y_true, pred_baseline))
    obs_diff = best_point - base_point

    best_boots = np.empty(n_bootstrap, dtype=float)
    base_boots = np.empty(n_bootstrap, dtype=float)
    diff_boots = np.empty(n_bootstrap, dtype=float)

    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        s_best = metric_fn(y_true[idx], pred_best[idx])
        s_base = metric_fn(y_true[idx], pred_baseline[idx])
        best_boots[b] = s_best
        base_boots[b] = s_base
        diff_boots[b] = s_best - s_base

    # Two-sided bootstrap p-value for H0: diff == 0
    p_two_sided = float(2.0 * min(np.mean(diff_boots <= 0.0), np.mean(diff_boots >= 0.0)))
    p_two_sided = min(p_two_sided, 1.0)

    return {
        "Best_Test_Score": best_point,
        "Best_CI_Low": float(np.percentile(best_boots, 2.5)),
        "Best_CI_High": float(np.percentile(best_boots, 97.5)),
        "Baseline_Test_Score": base_point,
        "Baseline_CI_Low": float(np.percentile(base_boots, 2.5)),
        "Baseline_CI_High": float(np.percentile(base_boots, 97.5)),
        "Diff_Best_Minus_Base": obs_diff,
        "Diff_CI_Low": float(np.percentile(diff_boots, 2.5)),
        "Diff_CI_High": float(np.percentile(diff_boots, 97.5)),
        "Bootstrap_p_value": p_two_sided,
    }


# ---------------------------------------------------------
# 4. Safe 2D SHAP Extractor (XGBoost / LightGBM compatible)
# ---------------------------------------------------------
def extract_positive_shap(shap_values) -> np.ndarray:
    """Safely extract 2D (n_samples, n_features) SHAP matrix across SHAP versions."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr
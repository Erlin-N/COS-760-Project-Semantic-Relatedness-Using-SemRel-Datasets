"""
evaluate.py
-----------
Evaluation utilities for the SemRel project:
  - Spearman ρ (primary metric, matching SemRel2024 protocol)
  - Significance tests (permutation test)
  - Qualitative error analysis (top-30 error pairs per language)
  - Linguistic feature correlation with errors
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


# ── Primary metric ───────────────────────────────────────────────────────────

def spearman_rho(gold: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    """
    Compute Spearman rank correlation between gold scores and predictions.
    Returns (rho, p_value).
    """
    rho, pval = stats.spearmanr(gold, pred)
    return float(rho), float(pval)


def evaluate_all(
    data:        Dict[str, Dict[str, pd.DataFrame]],
    predictions: Dict[str, Dict[str, np.ndarray]],
    languages:   List[str],
    conditions:  List[str],
) -> pd.DataFrame:
    """
    Compute Spearman ρ for every (language, condition) combination.

    predictions: {condition: {lang: np.ndarray}}
    Returns a DataFrame with columns: Language, Condition, Spearman_rho, p_value.
    """
    rows = []
    for cond in conditions:
        for lang in languages:
            gold = data[lang]["test"]["label"].values
            pred = predictions[cond][lang]
            rho, pval = spearman_rho(gold, pred)
            rows.append({
                "Language":    lang,
                "Condition":   cond,
                "Spearman_rho": round(rho,  4),
                "p_value":      round(pval, 6),
                "Significant":  pval < 0.05,
            })
            logger.info(f"  {cond} | {lang}: ρ = {rho:.4f} (p = {pval:.4g})")
    return pd.DataFrame(rows)


# ── Significance testing ──────────────────────────────────────────────────────

def permutation_significance_test(
    gold:    np.ndarray,
    pred_a:  np.ndarray,
    pred_b:  np.ndarray,
    n_iter:  int = 10_000,
    seed:    int = 42,
) -> float:
    """
    Two-tailed permutation test: is the difference in Spearman ρ between
    pred_a and pred_b statistically significant?

    Returns the two-tailed p-value.
    """
    rng = np.random.default_rng(seed)
    rho_a, _ = spearman_rho(gold, pred_a)
    rho_b, _ = spearman_rho(gold, pred_b)
    observed_diff = abs(rho_a - rho_b)

    count = 0
    combined = np.stack([pred_a, pred_b], axis=1)
    for _ in range(n_iter):
        # Randomly swap each pair
        swap_mask = rng.integers(0, 2, size=len(gold)).astype(bool)
        shuffled_a = np.where(swap_mask, combined[:, 1], combined[:, 0])
        shuffled_b = np.where(swap_mask, combined[:, 0], combined[:, 1])
        rho_sa, _ = spearman_rho(gold, shuffled_a)
        rho_sb, _ = spearman_rho(gold, shuffled_b)
        if abs(rho_sa - rho_sb) >= observed_diff:
            count += 1

    return count / n_iter


# ── Error analysis ────────────────────────────────────────────────────────────

ERROR_CATEGORIES = {
    "missed_high_relatedness":       "True label ≥ 0.7 but predicted < 0.4",
    "over_predicted_low_relatedness": "True label ≤ 0.3 but predicted > 0.6",
    "ambiguous_code_switching":       "Large error with mixed-script or numeric tokens",
}


def _has_code_switching(text: str) -> bool:
    """Simple heuristic: multiple scripts or numerals mixed with words."""
    import unicodedata
    scripts = set()
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("L"):
            name = unicodedata.name(ch, "").split(" ")[0]
            scripts.add(name)
    return len(scripts) > 1


def categorise_error(row: pd.Series) -> str:
    gold, pred = row["label"], row["prediction"]
    err = abs(gold - pred)
    if gold >= 0.7 and pred < 0.4:
        return "missed_high_relatedness"
    if gold <= 0.3 and pred > 0.6:
        return "over_predicted_low_relatedness"
    if err >= 0.3 and (_has_code_switching(row["sentence1"]) or _has_code_switching(row["sentence2"])):
        return "ambiguous_code_switching"
    return "other_large_error"


def error_analysis(
    data:       Dict[str, Dict[str, pd.DataFrame]],
    predictions: Dict[str, np.ndarray],
    lang:        str,
    n_top:       int = 30,
) -> pd.DataFrame:
    """
    Return the top-n_top highest-error prediction pairs for a language,
    with error category labels.

    predictions: {lang: np.ndarray} for ONE condition.
    """
    df = data[lang]["test"].copy()
    df["prediction"] = predictions[lang]
    df["abs_error"]  = (df["label"] - df["prediction"]).abs()
    df["error_category"] = df.apply(categorise_error, axis=1)

    top_errors = df.nlargest(n_top, "abs_error").reset_index(drop=True)
    return top_errors


def error_summary(
    data:        Dict[str, Dict[str, pd.DataFrame]],
    predictions: Dict[str, np.ndarray],
    languages:   List[str],
    n_top:       int = 30,
) -> pd.DataFrame:
    """
    Aggregate error category counts across languages.
    """
    rows = []
    for lang in languages:
        ea = error_analysis(data, predictions, lang, n_top)
        counts = ea["error_category"].value_counts()
        row = {"language": lang}
        row.update(counts.to_dict())
        rows.append(row)

    df = pd.DataFrame(rows).fillna(0).astype(
        {c: int for c in pd.DataFrame(rows).columns if c != "language"}
    )
    return df


# ── Linguistic feature correlation ───────────────────────────────────────────

def linguistic_error_correlation(
    data:        Dict[str, Dict[str, pd.DataFrame]],
    predictions: Dict[str, np.ndarray],
    lang:        str,
) -> pd.DataFrame:
    """
    Correlate (Spearman ρ) absolute prediction error with:
      - ttr_mean (type-token ratio)
      - avg_wlen_mean (average word length)

    Requires that data[lang]["test"] has these columns (added by data_loader).
    Returns a small DataFrame with correlation results.
    """
    from src.data_loader import compute_linguistic_features

    df = data[lang]["test"].copy()
    df = compute_linguistic_features(df)
    df["prediction"] = predictions[lang]
    df["abs_error"]  = (df["label"] - df["prediction"]).abs()

    results = []
    for feature in ["ttr_mean", "avg_wlen_mean"]:
        rho, pval = stats.spearmanr(df[feature], df["abs_error"])
        results.append({
            "feature":   feature,
            "language":  lang,
            "rho":       round(rho,  4),
            "p_value":   round(pval, 6),
        })

    return pd.DataFrame(results)

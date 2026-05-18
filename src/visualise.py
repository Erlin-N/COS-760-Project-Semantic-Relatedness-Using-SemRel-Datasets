"""
visualise.py
------------
Plotting utilities for results, error analysis, and embedding space shifts.
All figures are saved to the outputs/ directory.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Dict, List

logger = logging.getLogger(__name__)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LANG_NAMES = {"amh": "Amharic", "hau": "Hausa", "kin": "Kinyarwanda"}
CONDITION_COLORS = {
    "zero_shot":      "#4C72B0",
    "crosslingual":   "#DD8452",
    "supervised":     "#55A868",
}
CONDITION_LABELS = {
    "zero_shot":     "Zero-shot",
    "crosslingual":  "Cross-lingual",
    "supervised":    "Supervised",
}


def plot_spearman_comparison(
    results_df: pd.DataFrame,
    save_path:  str = None,
) -> None:
    """
    Grouped bar chart: Spearman ρ per language, grouped by condition.
    results_df must have columns: Language, Condition, Spearman_rho.
    """
    pivot = results_df.pivot(index="Language", columns="Condition", values="Spearman_rho")
    pivot.rename(columns=CONDITION_LABELS, inplace=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(
        kind="bar",
        ax=ax,
        color=[CONDITION_COLORS.get(c.lower().replace("-", "").replace(" ", "_"), "#999999")
               for c in pivot.columns],
        edgecolor="white",
        width=0.65,
    )
    ax.set_title("Spearman ρ by Language and Condition", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Language", fontsize=11)
    ax.set_ylabel("Spearman ρ", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(title="Condition", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.tick_params(axis="x", rotation=0)
    sns.despine()
    plt.tight_layout()

    path = save_path or os.path.join(OUTPUT_DIR, "spearman_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved: {path}")


def plot_flores_alignment(
    before: Dict[str, float],
    after:  Dict[str, float],
    condition_name: str = "Cross-lingual",
    save_path: str = None,
) -> None:
    """
    Side-by-side bar chart showing FLORES alignment before/after fine-tuning.
    """
    langs   = sorted(before.keys())
    x       = np.arange(len(langs))
    width   = 0.35
    labels  = [LANG_NAMES.get(l, l) for l in langs]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width/2, [before[l] for l in langs], width, label="Before fine-tuning",
           color=CONDITION_COLORS["zero_shot"], edgecolor="white")
    ax.bar(x + width/2, [after[l]  for l in langs], width, label=f"After ({condition_name})",
           color=CONDITION_COLORS["crosslingual"], edgecolor="white")

    ax.set_title("FLORES-200 Alignment Before / After Fine-tuning", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Cosine Alignment (eng↔lang)", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.legend()
    sns.despine()
    plt.tight_layout()

    path = save_path or os.path.join(OUTPUT_DIR, "flores_alignment.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved: {path}")


def plot_error_categories(
    error_summary_df: pd.DataFrame,
    save_path:        str = None,
) -> None:
    """Stacked bar chart of error categories per language."""
    cats = [c for c in error_summary_df.columns if c != "language"]
    df   = error_summary_df.set_index("language")
    df.index = [LANG_NAMES.get(l, l) for l in df.index]

    palette = sns.color_palette("Set2", len(cats))
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom  = np.zeros(len(df))

    for cat, color in zip(cats, palette):
        if cat in df.columns:
            vals = df[cat].values
            ax.bar(df.index, vals, bottom=bottom, label=cat.replace("_", " ").title(),
                   color=color, edgecolor="white")
            bottom += vals

    ax.set_title("Top-30 Error Categories per Language (Supervised)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    sns.despine()
    plt.tight_layout()

    path = save_path or os.path.join(OUTPUT_DIR, "error_categories.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved: {path}")


def plot_gold_vs_pred(
    gold:      np.ndarray,
    pred:      np.ndarray,
    lang:      str,
    condition: str,
    save_path: str = None,
) -> None:
    """Scatter plot of gold vs predicted STR scores."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(gold, pred, alpha=0.4, s=12,
               color=CONDITION_COLORS.get(condition, "#999999"), edgecolors="none")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    rho, _ = __import__("scipy").stats.spearmanr(gold, pred)
    ax.set_title(f"{LANG_NAMES.get(lang, lang)} — {CONDITION_LABELS.get(condition, condition)}\nρ = {rho:.3f}",
                 fontsize=12)
    ax.set_xlabel("Gold Label")
    ax.set_ylabel("Predicted Score")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    sns.despine()
    plt.tight_layout()

    path = save_path or os.path.join(OUTPUT_DIR, f"scatter_{lang}_{condition}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved: {path}")


def plot_label_distributions(
    data:      Dict[str, Dict[str, pd.DataFrame]],
    languages: List[str],
    save_path: str = None,
) -> None:
    """KDE plots of label distributions across languages."""
    fig, axes = plt.subplots(1, len(languages), figsize=(5 * len(languages), 4), sharey=True)

    palette = sns.color_palette("Set1", len(languages))
    for ax, lang, color in zip(axes, languages, palette):
        for split, ls in [("train", "-"), ("dev", "--"), ("test", ":")]:
            if split in data[lang]:
                vals = data[lang][split]["label"]
                vals.plot.kde(ax=ax, linestyle=ls, color=color, label=split)
        ax.set_title(LANG_NAMES.get(lang, lang), fontsize=12)
        ax.set_xlabel("Relatedness Score")
        ax.set_xlim(-0.1, 1.1)
        ax.legend()

    axes[0].set_ylabel("Density")
    fig.suptitle("Label Distributions by Language and Split", fontsize=14, fontweight="bold")
    sns.despine()
    plt.tight_layout()

    path = save_path or os.path.join(OUTPUT_DIR, "label_distributions.png")
    plt.savefig(path, dpi=150)
    plt.close()
    logger.info(f"Saved: {path}")

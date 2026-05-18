"""
main.py
-------
End-to-end experiment pipeline for COS 760 Group 13 project.

Semantic Relatedness using SemRel Datasets:
Cross-Lingual Sentence Similarity in Low-Resource African Languages.

Run:
    python main.py [--skip-supervised] [--languages amh hau kin]
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import (
    load_semrel_data,
    load_flores_data,
    get_dataset_stats,
    compute_linguistic_features,
    LANGUAGES,
)
from src.model import (
    run_zero_shot,
    run_crosslingual,
    run_supervised,
    compute_flores_alignment,
    SentenceTransformer,
    MODEL_NAME,
)
from src.evaluate import (
    evaluate_all,
    error_summary,
    linguistic_error_correlation,
    permutation_significance_test,
)
from src.visualise import (
    plot_spearman_comparison,
    plot_flores_alignment,
    plot_error_categories,
    plot_gold_vs_pred,
    plot_label_distributions,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("experiment.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "outputs"
RESULTS_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="SemRel COS760 Group 13 Experiment Pipeline")
    parser.add_argument(
        "--languages", nargs="+", default=["amh", "hau", "kin"],
        help="Languages to evaluate (default: amh hau kin)"
    )
    parser.add_argument(
        "--skip-supervised", action="store_true",
        help="Skip supervised fine-tuning (faster for debugging)"
    )
    parser.add_argument(
        "--skip-crosslingual", action="store_true",
        help="Skip cross-lingual fine-tuning"
    )
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of fine-tuning epochs (default: 3)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    return parser.parse_args()


def load_english_semrel() -> dict:
    """Load the English portion of SemRel2024 for cross-lingual fine-tuning."""
    logger.info("Loading English SemRel2024 data...")
    try:
        raw = load_semrel_data.__module__
        from datasets import load_dataset
        ds = load_dataset("SemRel/SemRel2024", "eng")

        def to_df(split):
            df = ds[split].to_pandas()
            # Normalise columns
            rename = {}
            for col in df.columns:
                lc = col.lower()
                if "sentence1" in lc or lc in ("sent1", "text1", "s1"):
                    rename[col] = "sentence1"
                elif "sentence2" in lc or lc in ("sent2", "text2", "s2"):
                    rename[col] = "sentence2"
                elif lc in ("label", "score", "relatedness_score", "similarity"):
                    rename[col] = "label"
            df = df.rename(columns=rename)
            df["label"] = df["label"].astype(float)
            if df["label"].max() > 1.0:
                df["label"] /= df["label"].max()
            return df[["sentence1", "sentence2", "label"]].dropna().reset_index(drop=True)

        eng = {"train": to_df("train"), "dev": to_df("dev")}
        logger.info(f"English train: {len(eng['train'])}, dev: {len(eng['dev'])}")
        return eng
    except Exception as exc:
        logger.error(f"Could not load English data: {exc}")
        raise


def save_results(df: pd.DataFrame, name: str) -> None:
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    logger.info(f"Saved results: {path}")


def main():
    args = parse_args()
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("COS 760 Group 13 — SemRel Experiment Pipeline")
    logger.info(f"Languages: {args.languages}")
    logger.info("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    logger.info("\n[Step 1] Loading SemRel2024 data...")
    data = load_semrel_data(languages=args.languages)
    stats_df = get_dataset_stats(data)
    save_results(stats_df, "dataset_statistics")
    logger.info("\nDataset Statistics:\n" + stats_df.to_string(index=False))

    # Label distribution plots
    plot_label_distributions(data, args.languages)

    # ── 2. Load FLORES-200 ────────────────────────────────────────────────────
    logger.info("\n[Step 2] Loading FLORES-200...")
    try:
        flores_data = load_flores_data(args.languages)
    except Exception as exc:
        logger.warning(f"FLORES load failed: {exc}. Skipping alignment.")
        flores_data = {}

    # ── 3. Zero-shot evaluation ───────────────────────────────────────────────
    logger.info("\n[Step 3] Running zero-shot condition...")
    preds_zero = run_zero_shot(data, args.languages)

    # FLORES alignment before fine-tuning
    flores_before = {}
    if flores_data:
        model_zero = SentenceTransformer(MODEL_NAME)
        flores_before = compute_flores_alignment(model_zero, flores_data, args.languages)
        save_results(pd.DataFrame([{"lang": k, "alignment": v} for k, v in flores_before.items()]),
                     "flores_alignment_before")

    # ── 4. Cross-lingual fine-tuning ─────────────────────────────────────────
    preds_cross = {}
    if not args.skip_crosslingual:
        logger.info("\n[Step 4] Running cross-lingual condition...")
        eng_data = load_english_semrel()
        preds_cross = run_crosslingual(data, args.languages, eng_data)

        # FLORES alignment after cross-lingual fine-tuning
        if flores_data:
            from sentence_transformers import SentenceTransformer as ST
            model_cross = ST(os.path.join("checkpoints", "labse_crosslingual"))
            flores_after = compute_flores_alignment(model_cross, flores_data, args.languages)
            save_results(pd.DataFrame([{"lang": k, "alignment": v} for k, v in flores_after.items()]),
                         "flores_alignment_after_crosslingual")
            if flores_before:
                plot_flores_alignment(flores_before, flores_after, "Cross-lingual")
    else:
        logger.info("[Step 4] Skipped (--skip-crosslingual).")

    # ── 5. Supervised fine-tuning ─────────────────────────────────────────────
    preds_sup = {}
    if not args.skip_supervised:
        logger.info("\n[Step 5] Running supervised condition...")
        preds_sup = run_supervised(data, args.languages)
    else:
        logger.info("[Step 5] Skipped (--skip-supervised).")

    # ── 6. Evaluation ─────────────────────────────────────────────────────────
    logger.info("\n[Step 6] Evaluating all conditions...")

    all_preds = {}
    conditions = []
    if preds_zero:
        all_preds["zero_shot"]    = preds_zero
        conditions.append("zero_shot")
    if preds_cross:
        all_preds["crosslingual"] = preds_cross
        conditions.append("crosslingual")
    if preds_sup:
        all_preds["supervised"]   = preds_sup
        conditions.append("supervised")

    results_df = evaluate_all(data, all_preds, args.languages, conditions)
    save_results(results_df, "spearman_results")
    logger.info("\nSpearman Results:\n" + results_df.to_string(index=False))

    plot_spearman_comparison(results_df)

    # Scatter plots for each condition × language
    for cond in conditions:
        for lang in args.languages:
            gold = data[lang]["test"]["label"].values
            pred = all_preds[cond][lang]
            plot_gold_vs_pred(gold, pred, lang, cond)

    # ── 7. Significance tests ─────────────────────────────────────────────────
    if "zero_shot" in all_preds and "supervised" in all_preds:
        logger.info("\n[Step 7] Permutation significance tests (zero_shot vs supervised)...")
        sig_rows = []
        for lang in args.languages:
            gold = data[lang]["test"]["label"].values
            pval = permutation_significance_test(
                gold, all_preds["zero_shot"][lang], all_preds["supervised"][lang]
            )
            sig_rows.append({"language": lang, "zero_vs_supervised_pval": pval})
            logger.info(f"  {lang}: p = {pval:.4f}")
        save_results(pd.DataFrame(sig_rows), "significance_tests")

    # ── 8. Error analysis ─────────────────────────────────────────────────────
    if preds_sup:
        logger.info("\n[Step 8] Running error analysis (supervised condition)...")
        err_df = error_summary(data, preds_sup, args.languages)
        save_results(err_df, "error_summary")
        logger.info("\nError Summary:\n" + err_df.to_string(index=False))
        plot_error_categories(err_df)

        # Save detailed top-30 error tables per language
        from src.evaluate import error_analysis as detailed_ea
        for lang in args.languages:
            ea_df = detailed_ea(data, preds_sup, lang, n_top=30)
            save_results(ea_df, f"top30_errors_{lang}")

        # Linguistic feature correlations
        logger.info("\n[Step 8b] Linguistic feature correlations...")
        ling_rows = []
        for lang in args.languages:
            ling_df = linguistic_error_correlation(data, preds_sup, lang)
            ling_rows.append(ling_df)
        ling_all = pd.concat(ling_rows, ignore_index=True)
        save_results(ling_all, "linguistic_correlations")
        logger.info("\nLinguistic Correlations:\n" + ling_all.to_string(index=False))

    # ── Done ──────────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    logger.info(f"\n{'='*60}")
    logger.info(f"Pipeline complete in {elapsed/60:.1f} minutes.")
    logger.info(f"Results saved to: {RESULTS_DIR}/")
    logger.info(f"Figures saved to: {OUTPUT_DIR}/")
    logger.info("="*60)


if __name__ == "__main__":
    main()

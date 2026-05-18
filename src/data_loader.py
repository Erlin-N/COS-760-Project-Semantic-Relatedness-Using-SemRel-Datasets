"""
data_loader.py
--------------
Loads and preprocesses the SemRel2024 dataset from HuggingFace for
Amharic (amh), Hausa (hau), and Kinyarwanda (kin).

Usage:
    from src.data_loader import load_semrel_data, load_flores_data, get_dataset_stats
"""

import logging
from datasets import load_dataset
import pandas as pd
import numpy as np
from typing import Dict, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Language config ──────────────────────────────────────────────────────────
LANGUAGES = {
    "amh": "Amharic",
    "hau": "Hausa",
    "kin": "Kinyarwanda",
}

SEMREL_DATASET = "SemRel/SemRel2024"
FLORES_DATASET = "facebook/flores"


def load_semrel_data(languages: list = None) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Load SemRel2024 dataset splits for specified languages.

    Returns a nested dict: {lang: {"train": df, "dev": df, "test": df}}
    Each DataFrame has columns: sentence1, sentence2, label (float 0-1).
    """
    if languages is None:
        languages = list(LANGUAGES.keys())

    data = {}
    for lang in languages:
        logger.info(f"Loading SemRel2024 for language: {lang} ({LANGUAGES[lang]})")
        try:
            raw = load_dataset(SEMREL_DATASET, lang)
            splits = {}
            for split in ["train", "dev", "test"]:
                if split in raw:
                    df = raw[split].to_pandas()
                    # Normalise column names across dataset versions
                    df = _normalise_columns(df)
                    # Drop any rows with NaN scores
                    df = df.dropna(subset=["label"]).reset_index(drop=True)
                    splits[split] = df
                    logger.info(f"  {split}: {len(df)} pairs")
                else:
                    logger.warning(f"  Split '{split}' not found for {lang}")
            data[lang] = splits
        except Exception as exc:
            logger.error(f"Failed to load {lang}: {exc}")
            raise

    return data


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names to sentence1, sentence2, label."""
    col_map = {}
    cols_lower = {c.lower(): c for c in df.columns}

    for key, targets in {
        "sentence1": ["sentence1", "sent1", "text1", "s1"],
        "sentence2": ["sentence2", "sent2", "text2", "s2"],
        "label":     ["label", "score", "relatedness_score", "similarity"],
    }.items():
        for t in targets:
            if t in cols_lower:
                col_map[cols_lower[t]] = key
                break

    df = df.rename(columns=col_map)
    # Ensure label is float in [0, 1]
    df["label"] = df["label"].astype(float)
    if df["label"].max() > 1.0:
        df["label"] = df["label"] / df["label"].max()

    return df[["sentence1", "sentence2", "label"]]


def load_flores_data(languages: list = None) -> Dict[str, pd.DataFrame]:
    """
    Load FLORES-200 sentences for alignment evaluation.
    Returns {lang_code: DataFrame(sentence, flores_id)}.
    """
    if languages is None:
        languages = list(LANGUAGES.keys())

    # FLORES language codes differ from SemRel codes
    flores_code_map = {
        "amh": "amh_Ethi",
        "hau": "hau_Latn",
        "kin": "kin_Latn",
        "eng": "eng_Latn",
    }

    flores = {}
    for lang in languages + ["eng"]:
        flores_code = flores_code_map.get(lang, lang)
        logger.info(f"Loading FLORES-200 for: {flores_code}")
        try:
            raw = load_dataset("facebook/flores", flores_code, split="devtest")
            df = raw.to_pandas()[["id", "sentence"]]
            df.columns = ["flores_id", "sentence"]
            flores[lang] = df
        except Exception as exc:
            logger.warning(f"Could not load FLORES for {lang}: {exc}")

    return flores


def get_dataset_stats(data: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """
    Compute summary statistics for the loaded dataset.
    Returns a DataFrame with counts and label distributions per language/split.
    """
    rows = []
    for lang, splits in data.items():
        for split, df in splits.items():
            rows.append({
                "Language":  LANGUAGES.get(lang, lang),
                "Code":      lang,
                "Split":     split,
                "N_pairs":   len(df),
                "Mean_score": round(df["label"].mean(), 4),
                "Std_score":  round(df["label"].std(),  4),
                "Min_score":  round(df["label"].min(),  4),
                "Max_score":  round(df["label"].max(),  4),
            })
    return pd.DataFrame(rows)


def compute_linguistic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add type-token ratio (TTR) and average word length to a SemRel DataFrame.
    These serve as morphological complexity proxies for error analysis.
    """
    def ttr(text: str) -> float:
        tokens = text.split()
        if not tokens:
            return 0.0
        return len(set(tokens)) / len(tokens)

    def avg_word_len(text: str) -> float:
        tokens = text.split()
        if not tokens:
            return 0.0
        return np.mean([len(t) for t in tokens])

    for col in ["sentence1", "sentence2"]:
        df[f"ttr_{col}"]      = df[col].apply(ttr)
        df[f"avg_wlen_{col}"] = df[col].apply(avg_word_len)

    df["ttr_mean"]      = (df["ttr_sentence1"]      + df["ttr_sentence2"])      / 2
    df["avg_wlen_mean"] = (df["avg_wlen_sentence1"] + df["avg_wlen_sentence2"]) / 2

    return df


if __name__ == "__main__":
    data = load_semrel_data()
    stats = get_dataset_stats(data)
    print("\n=== Dataset Statistics ===")
    print(stats.to_string(index=False))

    # Quick linguistic feature demo on Hausa train
    sample = data["hau"]["train"].head(20).copy()
    sample = compute_linguistic_features(sample)
    print("\n=== Hausa (sample) linguistic features ===")
    print(sample[["ttr_mean", "avg_wlen_mean", "label"]].describe())

"""
model.py
--------
Three LaBSE conditions for Semantic Textual Relatedness:
  1. Zero-shot   – cosine similarity with no fine-tuning.
  2. Cross-lingual – fine-tune on English SemRel only, test on African langs.
  3. Supervised  – fine-tune on each language's own training split.

Usage:
    from src.model import run_zero_shot, run_crosslingual, run_supervised
"""

import os
import logging
import numpy as np
import torch
import pandas as pd
from typing import Dict, List, Tuple

from sentence_transformers import (
    SentenceTransformer,
    InputExample,
    losses,
    evaluation,
)
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

MODEL_NAME      = "sentence-transformers/LaBSE"
ENGLISH_LANG    = "eng"
BATCH_SIZE      = 32
EPOCHS          = 3
WARMUP_FRACTION = 0.1
CHECKPOINT_DIR  = "checkpoints"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _df_to_examples(df: pd.DataFrame) -> List[InputExample]:
    """Convert a SemRel DataFrame to SentenceTransformer InputExamples."""
    return [
        InputExample(texts=[row.sentence1, row.sentence2], label=float(row.label))
        for row in df.itertuples()
    ]


def _compute_cosine_predictions(
    model: SentenceTransformer,
    df: pd.DataFrame,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Encode both sentences and return cosine similarity scores (numpy array)."""
    s1 = df["sentence1"].tolist()
    s2 = df["sentence2"].tolist()
    emb1 = model.encode(s1, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
    emb2 = model.encode(s2, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)

    # Normalise to unit length then dot = cosine
    emb1 = emb1 / (np.linalg.norm(emb1, axis=1, keepdims=True) + 1e-10)
    emb2 = emb2 / (np.linalg.norm(emb2, axis=1, keepdims=True) + 1e-10)
    scores = (emb1 * emb2).sum(axis=1)
    # Clip to [0, 1] so values match the label range
    return np.clip(scores, 0.0, 1.0)


def _fine_tune(
    model: SentenceTransformer,
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    output_path: str,
    epochs: int = EPOCHS,
) -> SentenceTransformer:
    """Fine-tune model with cosine-MSE loss. Returns updated model."""
    train_examples = _df_to_examples(train_df)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
    train_loss = losses.CosineSimilarityLoss(model)

    evaluator = evaluation.EmbeddingSimilarityEvaluator(
        sentences1=dev_df["sentence1"].tolist(),
        sentences2=dev_df["sentence2"].tolist(),
        scores=dev_df["label"].tolist(),
        name="dev",
    )

    warmup_steps = int(len(train_dataloader) * epochs * WARMUP_FRACTION)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=epochs,
        warmup_steps=warmup_steps,
        output_path=output_path,
        save_best_model=True,
        show_progress_bar=True,
    )
    # Load best checkpoint
    return SentenceTransformer(output_path)


# ── Condition 1: Zero-shot ───────────────────────────────────────────────────

def run_zero_shot(
    data: Dict[str, Dict[str, pd.DataFrame]],
    languages: List[str],
) -> Dict[str, np.ndarray]:
    """
    Apply raw LaBSE cosine similarity to each language's test set.

    Returns {lang: predictions_array}.
    """
    logger.info("=== Zero-shot condition ===")
    model = SentenceTransformer(MODEL_NAME)
    predictions = {}
    for lang in languages:
        test_df = data[lang]["test"]
        preds = _compute_cosine_predictions(model, test_df)
        predictions[lang] = preds
        logger.info(f"  {lang}: {len(preds)} predictions")
    return predictions


# ── Condition 2: Cross-lingual fine-tuned ───────────────────────────────────

def run_crosslingual(
    data: Dict[str, Dict[str, pd.DataFrame]],
    languages: List[str],
    english_data: Dict[str, pd.DataFrame],
) -> Dict[str, np.ndarray]:
    """
    Fine-tune LaBSE on English SemRel only, then test on African languages.

    english_data: {"train": df, "dev": df} where df has sentence1/sentence2/label.
    Returns {lang: predictions_array}.
    """
    logger.info("=== Cross-lingual condition ===")
    output_path = os.path.join(CHECKPOINT_DIR, "labse_crosslingual")
    os.makedirs(output_path, exist_ok=True)

    model = SentenceTransformer(MODEL_NAME)
    model = _fine_tune(
        model,
        train_df=english_data["train"],
        dev_df=english_data["dev"],
        output_path=output_path,
    )

    predictions = {}
    for lang in languages:
        test_df = data[lang]["test"]
        preds = _compute_cosine_predictions(model, test_df)
        predictions[lang] = preds
        logger.info(f"  {lang}: {len(preds)} predictions")
    return predictions


# ── Condition 3: Supervised fine-tuned ──────────────────────────────────────

def run_supervised(
    data: Dict[str, Dict[str, pd.DataFrame]],
    languages: List[str],
) -> Dict[str, np.ndarray]:
    """
    Fine-tune a fresh LaBSE on each language's own training split,
    then predict on that language's test set.

    Returns {lang: predictions_array}.
    """
    logger.info("=== Supervised condition ===")
    predictions = {}
    for lang in languages:
        output_path = os.path.join(CHECKPOINT_DIR, f"labse_supervised_{lang}")
        os.makedirs(output_path, exist_ok=True)

        model = SentenceTransformer(MODEL_NAME)
        model = _fine_tune(
            model,
            train_df=data[lang]["train"],
            dev_df=data[lang]["dev"],
            output_path=output_path,
        )
        preds = _compute_cosine_predictions(model, data[lang]["test"])
        predictions[lang] = preds
        logger.info(f"  {lang}: {len(preds)} predictions")
    return predictions


# ── FLORES alignment scores ──────────────────────────────────────────────────

def compute_flores_alignment(
    model: SentenceTransformer,
    flores_data: Dict[str, pd.DataFrame],
    languages: List[str],
) -> Dict[str, float]:
    """
    Compute alignment between each African language and English in FLORES-200.
    Uses mean cosine similarity of parallel sentence pairs as alignment score.

    Returns {lang: alignment_score}.
    """
    eng_df = flores_data.get("eng")
    if eng_df is None:
        logger.warning("English FLORES data not found; skipping alignment.")
        return {}

    eng_sents = eng_df["sentence"].tolist()
    eng_embs  = model.encode(eng_sents, batch_size=BATCH_SIZE, show_progress_bar=False, convert_to_numpy=True)
    eng_embs  = eng_embs / (np.linalg.norm(eng_embs, axis=1, keepdims=True) + 1e-10)

    alignment = {}
    for lang in languages:
        if lang not in flores_data:
            continue
        af_sents = flores_data[lang]["sentence"].tolist()
        # Match by index (FLORES is parallel)
        n = min(len(eng_sents), len(af_sents))
        af_embs = model.encode(af_sents[:n], batch_size=BATCH_SIZE, show_progress_bar=False, convert_to_numpy=True)
        af_embs = af_embs / (np.linalg.norm(af_embs, axis=1, keepdims=True) + 1e-10)
        scores  = (eng_embs[:n] * af_embs).sum(axis=1)
        alignment[lang] = float(np.mean(scores))
        logger.info(f"  FLORES alignment {lang}: {alignment[lang]:.4f}")

    return alignment

#!/usr/bin/env python3
"""
Gemma-4 E2B — plain LoRA fine-tuning for binary offensive-language classification.

Changes from the previous version:
  - Data now comes from a HuggingFace Hub dataset (via `datasets.load_dataset`)
    instead of a local CSV path. Set HF_DATASET_REPO_ID / HF_DATASET_SPLIT below.
    If the dataset only ships CSV files (no loading script / dataset_infos),
    load_dataset will still work as long as the repo has a csv config, or you
    can point HF_DATASET_DATA_FILES at the specific csv filename in the repo.
  - Removed the multi-encoding CSV fallback (read_csv_robust / chardet).
    If you ever fall back to a local file, it's read with plain pd.read_csv().
  - Everything else (LoRA config, training loop, logging) is unchanged.

ADDED IN THIS VERSION:
  - After the final TEST evaluation, a nonparametric bootstrap (resampling
    the test set with replacement, N_BOOTSTRAP = 10,000 times) is run over
    the already-computed test predictions/targets (no extra forward passes).
  - For every quantity that normally appears in a classification_report
    (per-class precision / recall / f1-score / support, accuracy, macro
    avg, weighted avg) we report the point estimate on the full test set
    AND the bootstrap mean +/- standard deviation, all at 5 decimal digits,
    plus a 95% percentile CI for reference.

Requirements (install before running):
    pip install "transformers>=5.0.0" accelerate bitsandbytes peft \
                torch pandas numpy scikit-learn tqdm datasets huggingface_hub
"""

import os
import sys
import gc
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    precision_recall_fscore_support,
)


# ============================================================================
# PATHS & CONFIG  — edit these for your server environment
# ============================================================================

# --- Input data (HuggingFace Hub) -------------------------------------------
# https://huggingface.co/datasets/NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset
# The repo has TWO csv files with different schemas (sentence-level and
# word-level annotations), so the plain auto-loader fails with a
# DatasetGenerationCastError. We point directly at the sentence-level file,
# which is the one with the Sentence / Hate_speech columns we need.
HF_DATASET_REPO_ID = "NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset"
HF_DATASET_SPLIT = "train"
HF_DATASET_DATA_FILES = {"train": "sentence-level-annotation.csv"}

# --- Model --------------------------------------------------------------
GEMMA_MODEL = "google/gemma-4-E2B-it"

# --- Outputs ------------------------------------------------------------
OUTPUT_DIR = "/home/cse_g3/Madhuni/nlp/lora-only/gemma-sinhala"
SAVE_DIR = os.path.join(OUTPUT_DIR, "lora_gemma4")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

# --- Data split / training hyperparameters -------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.1
VAL_SIZE = 0.1

# Memory fix: small micro-batch, more accumulation steps
MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 16  # effective batch size = 64 (4 x 16)

MAX_LEN = 128
EPOCHS = 2
LR = 2e-4
WEIGHT_DECAY = 0.01
COMPUTE_DTYPE = torch.bfloat16
PATIENCE = 3

# --- Bootstrap settings (added) ---
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 42

# --- LoRA config (unchanged — same number of adapters as the original) -----
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)


# ============================================================================
# LOGGING SETUP — everything printed also goes to LOG_FILE
# ============================================================================

def setup_logging() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)

    logger = logging.getLogger("lora_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger


log = setup_logging()


# ============================================================================
# STAGE 1: DATA PREPARATION
# ============================================================================

def load_dataframe() -> pd.DataFrame:
    """
    Load the dataset directly from the HuggingFace Hub. No local file, no
    encoding-fallback gymnastics.
    """
    log.info(f"Loading dataset from HuggingFace Hub: {HF_DATASET_REPO_ID} "
              f"(split={HF_DATASET_SPLIT})")

    from datasets import load_dataset

    if HF_DATASET_DATA_FILES:
        # Passing the repo id (not "csv") as the first arg tells `datasets`
        # to resolve data_files relative to that Hub repo, not the local
        # filesystem.
        ds = load_dataset(
            HF_DATASET_REPO_ID, data_files=HF_DATASET_DATA_FILES, split=HF_DATASET_SPLIT
        )
    else:
        ds = load_dataset(HF_DATASET_REPO_ID, split=HF_DATASET_SPLIT)

    df = ds.to_pandas()
    log.info(f"Loaded {len(df)} rows from HuggingFace dataset")
    return df


def load_and_split_data():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    df = load_dataframe()

    label_map = {"Not offensive": 0, "Abusive": 1, "Hate-Inducing": 1}
    df["label"] = df["Hate_speech"].map(label_map)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    sentences = df["Sentence"].astype(str).tolist()
    labels = df["label"].values

    log.info(f"Total examples: {len(sentences)}")
    log.info(f"Class distribution: {np.bincount(labels)}")

    X_train, X_test, y_train, y_test = train_test_split(
        sentences, labels, test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=labels,
    )

    train_idx, val_idx = train_test_split(
        np.arange(len(y_train)), test_size=VAL_SIZE,
        stratify=y_train, random_state=RANDOM_SEED,
    )

    X_train_arr = np.array(X_train, dtype=object)
    X_adapter_train = X_train_arr[train_idx].tolist()
    X_adapter_val = X_train_arr[val_idx].tolist()
    y_adapter_train = y_train[train_idx]
    y_adapter_val = y_train[val_idx]

    log.info(
        f"Train: {len(X_adapter_train)}  Val: {len(X_adapter_val)}  Test: {len(X_test)}"
    )

    return (
        X_adapter_train, y_adapter_train,
        X_adapter_val, y_adapter_val,
        X_test, y_test,
    )


# ============================================================================
# STAGE 2: LOAD GEMMA 4 E2B + LoRA  (plain LoRA adapters, no BGE conditioning)
# ============================================================================

def load_model_and_tokenizer():
    from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig

    log.info("=" * 80)
    log.info("STAGE 2: GEMMA 4 E2B + LoRA")
    log.info("=" * 80)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,
    )

    log.info("Loading processor...")
    processor = AutoProcessor.from_pretrained(GEMMA_MODEL)
    tokenizer = processor.tokenizer

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log.info("Loading Gemma 4 E2B...")
    model = AutoModelForMultimodalLM.from_pretrained(
        GEMMA_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=COMPUTE_DTYPE,
    )

    log.info(f"Model loaded: {type(model).__name__}")
    if torch.cuda.is_available():
        log.info(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ------------------------------------------------------------------
    # LOCATE THE TEXT LANGUAGE MODEL
    # ------------------------------------------------------------------
    if hasattr(model, "language_model"):
        language_model = model.language_model
    elif hasattr(model, "model") and hasattr(model.model, "language_model"):
        language_model = model.model.language_model
    elif hasattr(model, "model") and hasattr(model.model, "model"):
        language_model = model.model.model
    else:
        raise RuntimeError("Could not locate Gemma 4 text language model.")

    log.info(f"Text model type: {type(language_model).__name__}")

    # ------------------------------------------------------------------
    # PRUNE VISION / AUDIO TOWERS — not needed for text-only classification
    # ------------------------------------------------------------------
    log.info("Pruning multimodal towers...")
    pruned = []
    for attr_name in ["vision_tower", "audio_tower", "embed_vision", "embed_audio"]:
        if hasattr(model.model, attr_name):
            delattr(model.model, attr_name)
            pruned.append(attr_name)
    log.info(f"Pruned: {pruned if pruned else '(nothing found under model.model)'}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        log.info(
            f"GPU memory allocated after pruning: {torch.cuda.memory_allocated() / 1e9:.2f} GB"
        )

    # ------------------------------------------------------------------
    # GRADIENT CHECKPOINTING + NORM UPCAST
    # ------------------------------------------------------------------
    log.info("Enabling gradient checkpointing...")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    norm_upcast_count = 0
    for name, module in model.named_modules():
        cls_name = type(module).__name__.lower()
        if "norm" in cls_name and hasattr(module, "weight") and module.weight is not None:
            module.to(torch.float32)
            norm_upcast_count += 1
    log.info(f"Upcast {norm_upcast_count} norm layers to fp32")
    if torch.cuda.is_available():
        log.info(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # ------------------------------------------------------------------
    # TOKEN IDs FOR "0" / "1" ANSWER CLASSIFICATION
    # ------------------------------------------------------------------
    id0 = tokenizer("0", add_special_tokens=False).input_ids[0]
    id1 = tokenizer("1", add_special_tokens=False).input_ids[0]
    bos_id = tokenizer.bos_token_id

    log.info(f"Token '0': {id0}")
    log.info(f"Token '1': {id1}")
    log.info(f"BOS:      {bos_id}")

    # ------------------------------------------------------------------
    # LoRA — precisely scoped to language_model attention + MLP only
    # (same target modules / rank as the original — nothing reduced)
    # ------------------------------------------------------------------
    from peft import LoraConfig, get_peft_model

    log.info("Injecting LoRA (language_model attention + MLP only)...")

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_REGEX,
    )

    model = get_peft_model(model, lora_config)

    model.print_trainable_parameters()  # prints to stdout via peft's own logger

    lora_param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    non_lm_leaks = [n for n in lora_param_names if "language_model" not in n]
    log.info(f"Trainable LoRA params: {len(lora_param_names)}")
    log.info(f"Leaked outside language_model: {len(non_lm_leaks)}")
    if non_lm_leaks:
        log.warning(f"WARNING — these should not be here: {non_lm_leaks[:5]}")

    if torch.cuda.is_available():
        log.info(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        log.info(f"GPU memory reserved:  {torch.cuda.memory_reserved() / 1e9:.2f} GB")

    return model, tokenizer, language_model, id0, id1, bos_id


# ============================================================================
# DATASET / COLLATE  (plain text classification — no BGE embeddings)
# ============================================================================

class TextClassificationDataset(Dataset):
    def __init__(self, sentences, labels, tokenizer, bos_id, id0, id1, max_len=128):
        self.sentences = sentences
        self.labels = labels
        self.tokenizer = tokenizer
        self.bos_id = bos_id
        self.id0 = id0
        self.id1 = id1
        self.max_len = max_len

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        text = (
            'Classify the following text as either '
            '"not offensive" (0) or "offensive" (1). '
            'Answer with only the number.\n\n'
            f'Text: {self.sentences[idx]}\n'
            'Answer: '
        )
        text_ids = self.tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=self.max_len,
        ).input_ids

        if self.bos_id is not None:
            text_ids = [self.bos_id] + text_ids

        target_id = self.id1 if int(self.labels[idx]) == 1 else self.id0

        return {
            "input_ids": text_ids,
            "attention_mask": [1] * len(text_ids),
            "target_id": target_id,
        }


def make_collate_fn(tokenizer):
    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, target_ids = [], [], []

        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append([tokenizer.pad_token_id] * pad_len + x["input_ids"])
            attention_mask.append([0] * pad_len + x["attention_mask"])
            target_ids.append(x["target_id"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
        }

    return collate_fn


# ============================================================================
# FORWARD PASS — plain LoRA forward (no PLE / BGE conditioning)
# ============================================================================

def run_batch(model, batch, id0, id1, class_weights_tensor, device):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    target_ids = batch["target_ids"].to(device)

    with torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        logits = outputs.logits
        last_logits = logits[:, -1, :]

    binary_logits = last_logits[:, [id0, id1]]
    binary_targets = (target_ids == id1).long()

    loss = F.cross_entropy(binary_logits.float(), binary_targets, weight=class_weights_tensor)

    return loss, binary_logits.detach(), binary_targets.detach()


# ============================================================================
# EVALUATION HELPER — runs a loader end-to-end and returns loss + report
# ============================================================================

@torch.no_grad()
def evaluate_loader(model, loader, id0, id1, class_weights_tensor, device, desc="eval"):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    bar = tqdm(loader, desc=desc, leave=False, unit="batch")
    for batch in bar:
        loss, binary_logits, binary_targets = run_batch(
            model, batch, id0, id1, class_weights_tensor, device
        )
        total_loss += loss.item()

        preds = (binary_logits[:, 1] > binary_logits[:, 0]).long()
        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(binary_targets.cpu().numpy().tolist())

        bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    return avg_loss, np.array(all_targets), np.array(all_preds)


# ============================================================================
# TRAINING LOOP — logs + prints a classification report after every epoch
# ============================================================================

def train(model, train_loader, val_loader, optimizer, id0, id1, class_weights_tensor, device):
    best_val_loss = np.inf
    best_state = None
    epochs_no_improve = 0

    epoch_bar = tqdm(range(EPOCHS), desc="Epochs", unit="epoch")

    for epoch in epoch_bar:
        # ---------------- TRAIN ----------------
        model.train()
        total_train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        train_bar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [train]", leave=False, unit="batch"
        )

        for step, batch in enumerate(train_bar):
            loss, _, _ = run_batch(model, batch, id0, id1, class_weights_tensor, device)
            scaled_loss = loss / GRAD_ACCUM_STEPS
            scaled_loss.backward()

            total_train_loss += loss.item()

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            train_bar.set_postfix(loss=f"{loss.item():.4f}")

            del loss, scaled_loss

        if len(train_loader) % GRAD_ACCUM_STEPS != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = total_train_loss / len(train_loader)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---------------- VALIDATION ----------------
        val_loss, val_targets, val_preds = evaluate_loader(
            model, val_loader, id0, id1, class_weights_tensor, device,
            desc=f"Epoch {epoch + 1}/{EPOCHS} [val]",
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        epoch_bar.set_postfix(train_loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}")

        log.info(
            f"Epoch {epoch + 1}/{EPOCHS} | Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f}"
        )

        # ---------------- PER-EPOCH CLASSIFICATION REPORT ----------------
        val_report = classification_report(
            val_targets, val_preds, target_names=["Non-toxic", "Toxic"], zero_division=0,
        )
        log.info(f"\nValidation classification report (epoch {epoch + 1}/{EPOCHS}):\n{val_report}")

        # ---------------- SAVE BEST ----------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if "lora" in k
            }

            epochs_no_improve = 0
            log.info(f"New best validation loss: {best_val_loss:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                log.info("Early stopping.")
                break

    return best_state


# ============================================================================
# BOOTSTRAP CLASSIFICATION REPORT (added)
# ============================================================================

# Metric keys in the same shape as a 2-class classification_report:
#   per-class precision/recall/f1/support for class 0 and class 1,
#   accuracy, and macro-avg / weighted-avg precision/recall/f1.
_METRIC_KEYS = [
    "precision_0", "recall_0", "f1_0", "support_0",
    "precision_1", "recall_1", "f1_1", "support_1",
    "accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
]


def _report_row(y_true, y_pred):
    """Compute one full set of classification-report-style metrics."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    pm, rm, fm, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="macro", zero_division=0
    )
    pw, rw, fw, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="weighted", zero_division=0
    )
    return {
        "precision_0": p[0], "recall_0": r[0], "f1_0": f[0], "support_0": s[0],
        "precision_1": p[1], "recall_1": r[1], "f1_1": f[1], "support_1": s[1],
        "accuracy": acc,
        "macro_precision": pm, "macro_recall": rm, "macro_f1": fm,
        "weighted_precision": pw, "weighted_recall": rw, "weighted_f1": fw,
    }


def bootstrap_classification_report(y_true, y_pred, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """
    Nonparametric bootstrap over the test set predictions.

    Resamples (y_true, y_pred) pairs WITH replacement n_boot times (same
    size as the original test set each time), recomputes the full set of
    classification-report metrics on each resample, and returns:
      - point:   the metrics computed once on the full (un-resampled) test set
      - dists:   dict of key -> np.array of length n_boot (the bootstrap distribution)
      - mean:    dict of key -> bootstrap mean
      - std:     dict of key -> bootstrap standard deviation
      - ci_lo/ci_hi: dict of key -> 2.5th / 97.5th percentile (95% percentile CI),
                      reported alongside mean +/- std for reference
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    assert n == len(y_pred), "y_true and y_pred must be the same length"

    rng = np.random.default_rng(seed)

    dists = {k: np.empty(n_boot, dtype=np.float64) for k in _METRIC_KEYS}

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        row = _report_row(y_true[idx], y_pred[idx])
        for k in _METRIC_KEYS:
            dists[k][i] = row[k]

    point = _report_row(y_true, y_pred)
    mean = {k: float(np.mean(dists[k])) for k in _METRIC_KEYS}
    std = {k: float(np.std(dists[k], ddof=1)) for k in _METRIC_KEYS}
    ci_lo = {k: float(np.percentile(dists[k], 2.5)) for k in _METRIC_KEYS}
    ci_hi = {k: float(np.percentile(dists[k], 97.5)) for k in _METRIC_KEYS}

    return {
        "point": point,
        "dists": dists,
        "mean": mean,
        "std": std,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def format_bootstrap_report(boot_result, n_boot=N_BOOTSTRAP, digits=5):
    """
    Render the bootstrap result as a classification_report-shaped table,
    with every value at `digits` decimal places, each cell shown as:
        point_estimate  (bootstrap_mean +/- bootstrap_std)  [95% CI: lo, hi]
    """
    point = boot_result["point"]
    mean = boot_result["mean"]
    std = boot_result["std"]
    ci_lo = boot_result["ci_lo"]
    ci_hi = boot_result["ci_hi"]

    def fmt(k):
        return (
            f"{point[k]:.{digits}f}  "
            f"({mean[k]:.{digits}f} +/- {std[k]:.{digits}f})  "
            f"[95% CI: {ci_lo[k]:.{digits}f}, {ci_hi[k]:.{digits}f}]"
        )

    lines = []
    lines.append(f"Bootstrap resamples: N = {n_boot}")
    lines.append(
        "Each cell = point_estimate_on_full_test_set  "
        "(bootstrap_mean +/- bootstrap_std)  [95% percentile CI]"
    )
    lines.append("-" * 100)
    header = f"{'':<14}{'precision':<40}{'recall':<40}{'f1-score':<40}{'support':<20}"
    lines.append(header)

    lines.append(
        f"{'Non-toxic':<14}"
        f"{fmt('precision_0'):<40}"
        f"{fmt('recall_0'):<40}"
        f"{fmt('f1_0'):<40}"
        f"{fmt('support_0'):<20}"
    )
    lines.append(
        f"{'Toxic':<14}"
        f"{fmt('precision_1'):<40}"
        f"{fmt('recall_1'):<40}"
        f"{fmt('f1_1'):<40}"
        f"{fmt('support_1'):<20}"
    )
    lines.append("")
    lines.append(f"{'accuracy':<14}{fmt('accuracy')}")
    lines.append(
        f"{'macro avg':<14}"
        f"{fmt('macro_precision'):<40}"
        f"{fmt('macro_recall'):<40}"
        f"{fmt('macro_f1'):<40}"
    )
    lines.append(
        f"{'weighted avg':<14}"
        f"{fmt('weighted_precision'):<40}"
        f"{fmt('weighted_recall'):<40}"
        f"{fmt('weighted_f1'):<40}"
    )
    return "\n".join(lines)


# ============================================================================
# MAIN
# ============================================================================

def main():
    log.info(f"Log file for this run: {LOG_FILE}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    # ---- Data ----
    (
        X_adapter_train, y_adapter_train,
        X_adapter_val, y_adapter_val,
        X_test, y_test,
    ) = load_and_split_data()

    # ---- Model + tokenizer + LoRA ----
    model, tokenizer, language_model, id0, id1, bos_id = load_model_and_tokenizer()

    # ---- Datasets / loaders ----
    collate_fn = make_collate_fn(tokenizer)

    train_dataset = TextClassificationDataset(
        X_adapter_train, y_adapter_train, tokenizer, bos_id, id0, id1, MAX_LEN
    )
    val_dataset = TextClassificationDataset(
        X_adapter_val, y_adapter_val, tokenizer, bos_id, id0, id1, MAX_LEN
    )
    test_dataset = TextClassificationDataset(
        X_test, y_test, tokenizer, bos_id, id0, id1, MAX_LEN
    )

    train_loader = DataLoader(
        train_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    class_counts = np.bincount(y_adapter_train)
    class_weights_tensor = torch.tensor(
        [1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32, device=model.device,
    )
    class_weights_tensor = class_weights_tensor / class_weights_tensor.sum()
    log.info(f"Class weights: {class_weights_tensor}")

    # ---- Optimizer (plain LoRA params only — no projector params) ----
    import bitsandbytes as bnb_opt

    lora_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = bnb_opt.optim.AdamW8bit(
        [{"params": lora_params, "lr": LR}],
        weight_decay=WEIGHT_DECAY,
    )
    log.info(f"LoRA params: {sum(p.numel() for p in lora_params):,}")

    # ---- Gradient flow sanity check ----
    model.train()
    optimizer.zero_grad(set_to_none=True)
    probe_batch = next(iter(train_loader))
    probe_loss, _, _ = run_batch(model, probe_batch, id0, id1, class_weights_tensor, model.device)
    probe_loss.backward()

    lora_grad_norms = [p.grad.norm().item() for p in lora_params if p.grad is not None]
    log.info(f"LoRA params with grad: {len(lora_grad_norms)} / {len(lora_params)}")
    if lora_grad_norms:
        log.info(f"Mean LoRA grad norm: {np.mean(lora_grad_norms):.6f}")
    else:
        log.info("Mean LoRA grad norm: (none)")

    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Train ----
    best_state = train(
        model, train_loader, val_loader, optimizer, id0, id1, class_weights_tensor, model.device
    )

    # Restore best LoRA weights before final test evaluation, if we have any.
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
        log.info("Restored best LoRA weights (lowest validation loss) for test evaluation.")

    # ---- Final test evaluation ----
    log.info("=" * 80)
    log.info("TEST EVALUATION")
    log.info("=" * 80)

    test_loss, test_targets, test_preds = evaluate_loader(
        model, test_loader, id0, id1, class_weights_tensor, model.device, desc="Evaluating"
    )

    acc = accuracy_score(test_targets, test_preds)
    f1 = f1_score(test_targets, test_preds)

    log.info("=" * 80)
    log.info("FINAL RESULTS")
    log.info("=" * 80)
    log.info(f"Test loss: {test_loss:.5f}")
    log.info(f"Accuracy:  {acc:.5f}")
    log.info(f"F1 (Toxic): {f1:.5f}")

    test_report = classification_report(
        test_targets, test_preds, target_names=["Non-toxic", "Toxic"], digits=5, zero_division=0,
    )
    log.info(f"\nTest classification report (point estimate, 5 digits):\n{test_report}")

    # ---- BOOTSTRAP CI ON TEST SET (added) ----
    log.info("=" * 80)
    log.info(f"BOOTSTRAP RESAMPLING ON TEST SET (N = {N_BOOTSTRAP})")
    log.info("=" * 80)

    boot_result = bootstrap_classification_report(
        test_targets, test_preds, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )

    boot_report_str = format_bootstrap_report(boot_result, n_boot=N_BOOTSTRAP, digits=5)
    log.info(f"Bootstrap classification report (mean +/- std, 5 digits):\n{boot_report_str}")

    # Also dump every single metric explicitly, one per line, at 5 digits,
    # so nothing is left implicit in the table formatting above.
    log.info("-" * 80)
    log.info("Bootstrap metrics, one per line (point | mean +/- std | 95% CI), 5 digits:")
    label_map = {
        "precision_0": "Non-toxic precision",
        "recall_0": "Non-toxic recall",
        "f1_0": "Non-toxic f1-score",
        "support_0": "Non-toxic support",
        "precision_1": "Toxic precision",
        "recall_1": "Toxic recall",
        "f1_1": "Toxic f1-score",
        "support_1": "Toxic support",
        "accuracy": "Accuracy",
        "macro_precision": "Macro avg precision",
        "macro_recall": "Macro avg recall",
        "macro_f1": "Macro avg f1-score",
        "weighted_precision": "Weighted avg precision",
        "weighted_recall": "Weighted avg recall",
        "weighted_f1": "Weighted avg f1-score",
    }
    for key, label in label_map.items():
        pt = boot_result["point"][key]
        mn = boot_result["mean"][key]
        sd = boot_result["std"][key]
        lo = boot_result["ci_lo"][key]
        hi = boot_result["ci_hi"][key]
        log.info(
            f"{label:<24}: point={pt:.5f} | mean +/- std = {mn:.5f} +/- {sd:.5f} "
            f"| 95% CI = [{lo:.5f}, {hi:.5f}]"
        )

    # ---- Save ----
    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    log.info(f"Saved LoRA adapter to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
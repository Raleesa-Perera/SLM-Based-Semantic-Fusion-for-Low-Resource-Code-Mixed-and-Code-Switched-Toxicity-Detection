"""
Tamil code-mixed offensive-language classification.
Qwen3.5-2B + LoRA -- plain LoRA fine-tuning, no BGE-M3 conditioning.

Converted from tamil-gemma-4-2b-experiment.ipynb, then stripped down to a
normal LoRA run:
  - BGE-M3 sentence-embedding conditioner / PLE-injection pathway removed
  - LoRA config (rank, target modules, adapter count) left untouched
  - EPOCHS set to 2
  - A classification report is printed after every epoch (on the val set)
  - No model/adapter checkpoint is written to disk. The ONLY artifact this
    script produces is a single run log file, written under LOG_DIR.

ADDED IN THIS VERSION:
  - After the final TEST evaluation, a nonparametric bootstrap (resampling
    the test set with replacement, N_BOOTSTRAP = 10,000 times) is run over
    the already-computed test predictions/targets (no extra forward passes).
  - For every quantity that normally appears in a classification_report
    (per-class precision / recall / f1-score / support, accuracy, macro
    avg, weighted avg) we report the point estimate on the full test set
    AND the bootstrap mean +/- standard deviation, all at 5 decimal digits.
"""

import gc
import os
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    precision_recall_fscore_support,
)

from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import bitsandbytes as bnb_opt


# ============================================================================
# CONFIG -- edit these directly
# ============================================================================

TRAIN_PATH = "/home/cse_g3/Madhuni/nlp/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_train.csv"
DEV_PATH = "/home/cse_g3/Madhuni/nlp/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_dev.csv"
TEST_PATH = "/home/cse_g3/Madhuni/nlp/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_test.csv"

# Only output of this script: a run log written to this folder.
# Moved under the Tharani home directory on the server.
LOG_DIR = "/home/cse_g3/Tharani/lora-only/qwen-tamil"

GEMMA_MODEL = "Qwen/Qwen3.5-2B"

RANDOM_SEED = 42

# Memory fix: much smaller micro-batch, more accumulation steps
MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 16  # effective batch size = 64 (4 x 16)

MAX_LEN = 128
EPOCHS = 2
LR = 2e-4
WEIGHT_DECAY = 0.01
COMPUTE_DTYPE = torch.bfloat16

PATIENCE = 3

# --- Bootstrap settings ---
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 42

# LoRA config left exactly as-is -- same rank / alpha / dropout as the
# Gemma run, so the adapter capacity does not change.
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)

LABEL_MAP = {
    "Not_offensive": 0,
    "Offensive_Untargetede": 1,
    "Offensive_Untargeted": 1,
    "Offensive_Targeted_Insult_Individual": 1,
    "Offensive_Targeted_Insult_Group": 1,
    "Offensive_Targeted_Insult_Other": 1,
}


# ============================================================================
# LOGGING SETUP -- the single output artifact of this script
# ============================================================================

def setup_logger():
    os.makedirs(LOG_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"tamil_gemma4_lora_{timestamp}.log")

    logger = logging.getLogger("tamil_lora")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger, log_path


# ============================================================================
# DATA LOADING
# ============================================================================

def load_and_clean(path, split_name, logger):
    """Load a tab-delimited Tamil offensive split and preprocess."""
    df = pd.read_csv(path, sep="\t", header=None, on_bad_lines="skip")

    df_clean = df[[0, 1]].copy()
    df_clean.columns = ["comment", "category"]
    df_clean = df_clean.dropna(subset=["comment", "category"]).reset_index(drop=True)

    df_filtered = df_clean[df_clean["category"] != "not-Tamil"].copy()
    df_filtered["label"] = df_filtered["category"].map(LABEL_MAP)

    unmapped = df_filtered[df_filtered["label"].isna()]["category"].unique()
    if len(unmapped) > 0:
        logger.info(f"  WARNING: Unmapped categories in {split_name}: {list(unmapped)}")

    df_filtered = df_filtered.dropna(subset=["label"]).copy()
    df_filtered["label"] = df_filtered["label"].astype(int)

    logger.info(f"--- {split_name} ---")
    logger.info(f"Raw rows: {len(df)} | After cleaning: {len(df_filtered)}")
    logger.info(f"Class distribution:\n{df_filtered['label'].value_counts()}")

    return df_filtered["comment"].astype(str).tolist(), df_filtered["label"].values


# ============================================================================
# DATASET
# ============================================================================

class TamilDataset(Dataset):
    """Plain text classification dataset -- no BGE embeddings attached."""

    def __init__(self, sentences, labels, tokenizer, bos_id, id0, id1, max_len):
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
# FORWARD PASS HELPERS (plain LoRA -- standard HF forward, no PLE injection)
# ============================================================================

def run_batch(batch, model, id0, id1, class_weights_tensor, return_preds=False):
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)
    target_ids = batch["target_ids"].to(model.device)

    with torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = out.logits
        last_logits = logits[:, -1, :]

    binary_logits = last_logits[:, [id0, id1]]
    binary_targets = (target_ids == id1).long()

    loss = F.cross_entropy(binary_logits.float(), binary_targets, weight=class_weights_tensor)

    if return_preds:
        preds = (last_logits.float()[:, id1] > last_logits.float()[:, id0]).long()
        return loss, preds.cpu().numpy(), binary_targets.cpu().numpy()

    return loss


def evaluate(loader, desc, model, id0, id1, class_weights_tensor):
    """Run a full pass, returning (avg_loss, macro_f1, accuracy, preds, targets)."""
    model.eval()

    total_loss = 0.0
    all_preds, all_targets = [], []

    bar = tqdm(loader, desc=desc, leave=False, unit="batch")
    with torch.no_grad():
        for batch in bar:
            loss, preds, targets = run_batch(
                batch, model, id0, id1, class_weights_tensor, return_preds=True,
            )
            total_loss += loss.item()
            all_preds.extend(preds)
            all_targets.extend(targets)
            bar.set_postfix(loss=f"{loss.item():.4f}")
            del loss

    avg_loss = total_loss / len(loader)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, macro_f1, acc, all_preds, all_targets


# ============================================================================
# BOOTSTRAP CLASSIFICATION REPORT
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
    logger, log_path = setup_logger()
    logger.info("=" * 80)
    logger.info("TAMIL GEMMA4 LORA -- normal LoRA run (no BGE conditioning)")
    logger.info(f"Log file: {log_path}")
    logger.info("=" * 80)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    # ---------------- STAGE 1: DATA ----------------
    X_train, y_train = load_and_clean(TRAIN_PATH, "TRAIN", logger)
    X_val, y_val = load_and_clean(DEV_PATH, "DEV", logger)
    X_test, y_test = load_and_clean(TEST_PATH, "TEST", logger)

    logger.info(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    # ---------------- STAGE 2: LOAD GEMMA 4 E2B ----------------
    logger.info("=" * 80)
    logger.info("STAGE 2: GEMMA 4 E2B + LoRA")
    logger.info("=" * 80)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,
    )

    logger.info("Loading processor...")
    processor = AutoProcessor.from_pretrained(GEMMA_MODEL)
    tokenizer = processor.tokenizer

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading Gemma 4 E2B...")
    model = AutoModelForMultimodalLM.from_pretrained(
        GEMMA_MODEL,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=COMPUTE_DTYPE,
    )

    logger.info(f"Model loaded: {type(model).__name__}")
    if torch.cuda.is_available():
        logger.info(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Prune vision/audio towers -- not needed for text-only classification
    logger.info("Pruning multimodal towers...")
    pruned = []
    for attr_name in ["vision_tower", "audio_tower", "embed_vision", "embed_audio"]:
        if hasattr(model.model, attr_name):
            delattr(model.model, attr_name)
            pruned.append(attr_name)
    logger.info(f"Pruned: {pruned if pruned else '(nothing found under model.model)'}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info(f"GPU memory allocated after pruning: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Gradient checkpointing
    logger.info("Enabling gradient checkpointing...")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    norm_upcast_count = 0
    for name, module in model.named_modules():
        cls_name = type(module).__name__.lower()
        if "norm" in cls_name and hasattr(module, "weight") and module.weight is not None:
            module.to(torch.float32)
            norm_upcast_count += 1
    logger.info(f"Upcast {norm_upcast_count} norm layers to fp32")

    # Token IDs for "0" / "1" answer classification
    id0 = tokenizer("0", add_special_tokens=False).input_ids[0]
    id1 = tokenizer("1", add_special_tokens=False).input_ids[0]
    bos_id = tokenizer.bos_token_id
    logger.info(f"Token '0': {id0}")
    logger.info(f"Token '1': {id1}")
    logger.info(f"BOS: {bos_id}")

    # LoRA config left exactly as-is -- same rank / alpha / dropout / target
    # modules, so the number of adapted layers does not change.
    logger.info("Injecting LoRA (language_model attention + MLP only)...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_REGEX,
    )
    model = get_peft_model(model, lora_config)

    # print_trainable_parameters() writes straight to stdout -- capture it too
    trainable_params, all_param = 0, 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    logger.info(
        f"trainable params: {trainable_params:,} || all params: {all_param:,} "
        f"|| trainable%: {100 * trainable_params / all_param:.4f}"
    )

    lora_param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    non_lm_leaks = [n for n in lora_param_names if "language_model" not in n]
    logger.info(f"Trainable LoRA params: {len(lora_param_names)}")
    logger.info(f"Leaked outside language_model: {len(non_lm_leaks)}")
    if non_lm_leaks:
        logger.info(f"  WARNING -- these should not be here: {non_lm_leaks[:5]}")

    # ---------------- DATASETS / LOADERS ----------------
    collate_fn = make_collate_fn(tokenizer)

    train_dataset = TamilDataset(X_train, y_train, tokenizer, bos_id, id0, id1, MAX_LEN)
    val_dataset = TamilDataset(X_val, y_val, tokenizer, bos_id, id0, id1, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    class_counts = np.bincount(y_train)
    class_weights_tensor = torch.tensor(
        [1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32, device=model.device,
    )
    class_weights_tensor = class_weights_tensor / class_weights_tensor.sum()
    logger.info(f"Class weights: {class_weights_tensor}")

    # ---------------- OPTIMIZER (LoRA params only) ----------------
    lora_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = bnb_opt.optim.AdamW8bit(
        [{"params": lora_params, "lr": LR}],
        weight_decay=WEIGHT_DECAY,
    )

    logger.info(f"LoRA params: {sum(p.numel() for p in lora_params):,}")

    # ---------------- GRADIENT FLOW CHECK ----------------
    model.train()

    optimizer.zero_grad(set_to_none=True)
    probe_batch = next(iter(train_loader))
    probe_loss = run_batch(probe_batch, model, id0, id1, class_weights_tensor)
    probe_loss.backward()

    lora_grad_norms = [p.grad.norm().item() for p in lora_params if p.grad is not None]
    logger.info(f"LoRA params with grad: {len(lora_grad_norms)} / {len(lora_params)}")
    if lora_grad_norms:
        logger.info(f"Mean LoRA grad norm: {np.mean(lora_grad_norms):.6f}")
    else:
        logger.info("  (none)")

    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- TRAINING LOOP ----------------
    # Best checkpoint kept in memory only (by val macro-F1) so the final
    # test pass uses the best epoch's weights. Nothing is written to disk --
    # the log file is the only output of this script.
    best_val_macro_f1 = -np.inf
    best_state = None
    epochs_no_improve = 0

    epoch_bar = tqdm(range(EPOCHS), desc="Epochs", unit="epoch")

    for epoch in epoch_bar:
        # ---- TRAIN ----
        model.train()

        total_train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [train]", leave=False, unit="batch")

        for step, batch in enumerate(train_bar):
            loss = run_batch(batch, model, id0, id1, class_weights_tensor)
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

        # ---- VALIDATION ----
        val_loss, val_macro_f1, val_acc, val_preds, val_targets = evaluate(
            val_loader, f"Epoch {epoch + 1}/{EPOCHS} [val]",
            model, id0, id1, class_weights_tensor,
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_macro_f1=f"{val_macro_f1:.4f}",
        )

        logger.info(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val macro-F1: {val_macro_f1:.4f} | "
            f"Val acc: {val_acc:.4f}"
        )

        # ---- CLASSIFICATION REPORT (every epoch) ----
        report = classification_report(
            val_targets, val_preds, target_names=["Non-toxic", "Toxic"], digits=5
        )
        logger.info(f"Validation classification report -- epoch {epoch + 1}:\n{report}")

        # ---- TRACK BEST (in memory only, by macro-F1) ----
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if "lora" in k
            }
            epochs_no_improve = 0
            logger.info(f"New best validation macro-F1: {best_val_macro_f1:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                logger.info("Early stopping.")
                break

    # ---------------- RELOAD BEST CHECKPOINT (in memory, by macro-F1) ----------------
    if best_state is not None:
        logger.info(f"Reloading best in-memory checkpoint (val macro-F1: {best_val_macro_f1:.4f}) before test...")
        model.load_state_dict(best_state, strict=False)
    else:
        logger.info("No improved checkpoint was ever recorded -- using final epoch weights.")

    # ---------------- TEST ----------------
    test_dataset = TamilDataset(X_test, y_test, tokenizer, bos_id, id0, id1, MAX_LEN)
    test_loader = DataLoader(test_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    logger.info("=" * 80)
    logger.info("TEST EVALUATION")
    logger.info("=" * 80)

    _, test_macro_f1, test_acc, test_preds, test_targets = evaluate(
        test_loader, "Evaluating", model, id0, id1, class_weights_tensor,
    )

    test_preds = np.array(test_preds)
    test_targets = np.array(test_targets)

    acc = accuracy_score(test_targets, test_preds)
    f1 = f1_score(test_targets, test_preds)

    logger.info("=" * 80)
    logger.info("FINAL RESULTS")
    logger.info("=" * 80)
    logger.info(f"Accuracy:   {acc:.5f}")
    logger.info(f"F1 (Toxic): {f1:.5f}")
    logger.info(f"Macro-F1:   {test_macro_f1:.5f}")

    report = classification_report(
        test_targets, test_preds, target_names=["Non-toxic", "Toxic"], digits=5
    )
    logger.info(f"Test classification report (point estimate, 5 digits):\n{report}")

    # ---------------- BOOTSTRAP CI ON TEST SET ----------------
    logger.info("=" * 80)
    logger.info(f"BOOTSTRAP RESAMPLING ON TEST SET (N = {N_BOOTSTRAP})")
    logger.info("=" * 80)

    boot_result = bootstrap_classification_report(
        test_targets, test_preds, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )

    boot_report_str = format_bootstrap_report(boot_result, n_boot=N_BOOTSTRAP, digits=5)
    logger.info(f"Bootstrap classification report (mean +/- std, 5 digits):\n{boot_report_str}")

    # Also dump every single metric explicitly, one per line, at 5 digits,
    # so nothing is left implicit in the table formatting above.
    logger.info("-" * 80)
    logger.info("Bootstrap metrics, one per line (point | mean +/- std | 95% CI), 5 digits:")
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
        logger.info(
            f"{label:<24}: point={pt:.5f} | mean +/- std = {mn:.5f} +/- {sd:.5f} "
            f"| 95% CI = [{lo:.5f}, {hi:.5f}]"
        )

    logger.info(f"Run complete. Log saved to: {log_path}")


if __name__ == "__main__":
    main()

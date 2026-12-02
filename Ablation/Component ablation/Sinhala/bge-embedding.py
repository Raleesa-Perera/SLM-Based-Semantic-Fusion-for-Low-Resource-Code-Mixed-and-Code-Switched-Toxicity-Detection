# ================================================================
# ABLATION 2: BGE-ONLY CLASSIFIER (SENTENCE-LEVEL, NOT TOKEN-WISE)
# -- TAMIL DATASET VERSION (pre-split train/val/test TSV inputs) --
#
# What this removes compared to the full model:
#   - Gemma-4-E2B entirely
#   - The 7-way soft language embedding
#   - Cross-attention
#   - The gate
#
# What changes about how BGE is used:
#   - The full model used BGE's per-token outputs (a sequence of
#     1024-d vectors, one per token) as keys/values for cross
#     attention.
#   - This ablation instead mean-pools BGE's per-token outputs
#     into ONE 1024-d vector per sentence (using the attention
#     mask, same pooling trick used elsewhere in this project).
#     There is no token-wise processing here at all -- BGE is
#     used exactly like a sentence embedding model.
#
# What changed for the Tamil dataset:
#   - Instead of one CSV that gets split 80/10/10, this script now
#     takes three separate tab-delimited files (train / val / test)
#     as input, each already representing its split.
#   - Labels are different (Tamil offensive-language categories),
#     so a new load_and_clean() function does the label mapping
#     and filtering (dropping "not-Tamil" rows, mapping categories
#     via LABEL_MAP).
#
# What this keeps identical to the full model:
#   - Class weights / loss / optimizer / scheduler
#   - The training loop, early stopping, per-epoch classification
#     report, threshold search, final test evaluation
#   - The classifier head itself (Linear -> LayerNorm -> GELU ->
#     Dropout -> Linear, fusion_dim=768, classifier_hidden=256)
#
# Flow for a single sentence in this ablation:
#
#     Sentence -> BGE-M3 (frozen) -> per-token 1024-d vectors
#              -> mean-pool over tokens -> ONE 1024-d vector
#              -> "fusion" layer (1024 -> 768)
#              -> classifier (768 -> 256 -> 2)
#              -> prediction
#
# ================================================================


# ================================================================
# 1. IMPORTS
# ================================================================

import os
import gc
import sys
import random
import logging
from datetime import datetime

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split


# ================================================================
# 2. ALL PATHS / CONFIGURATION (edit these before running)
# ================================================================

# TRAIN_PATH = (
#     "/home/cse_g3/Subhagya/notebooks/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_train.csv"
# )
# VAL_PATH = (
#     "/home/cse_g3/Subhagya/notebooks/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_dev.csv"
# )
# TEST_PATH = (
#     "/home/cse_g3/Subhagya/notebooks/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_test.csv"
# )

DATA_PATH = "sentence-level-annotation.csv"

BGE_MODEL = "BAAI/bge-m3"

OUTPUT_DIR = "list-parsing/ablation_si/3-sinhala_v2"
TEXT_COL = "Sentence"     # <-- name of the text column in the CSV
LABEL_COL = "label"

VAL_FRAC = 0.10
TEST_FRAC = 0.10

# Only output of this script: a run log written to this folder.
LOG_DIR = os.path.join("logs", "llama-sinhala")

SEED = 42
RANDOM_SEED = 42

# ---------------------------------------------------------------
# Training (identical to the full model)
# ---------------------------------------------------------------

BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 0.01
PATIENCE = 3

BGE_MAX_LENGTH = 128
BGE_PRECOMPUTE_BATCH_SIZE = 8

# ---------------------------------------------------------------
# Classifier dimensions (identical to the full model)
# ---------------------------------------------------------------

FUSION_DIM = 768
CLASSIFIER_HIDDEN = 256
NUM_CLASSES = 2

# ================================================================
# EXPERIMENT NAME
# ================================================================

EXPERIMENT_NAME = "ablation2_bge_only_sentence_level_tamil"

# ================================================================
# DERIVED OUTPUT PATHS
# ================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

LOG_PATH = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_{RUN_TIMESTAMP}.log")
HISTORY_PATH = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_training_history.csv")
THRESHOLD_PATH = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_threshold_results.csv")
MODEL_PATH = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}.pt")


# ================================================================
# 3. LOGGING SETUP
# ================================================================

logger = logging.getLogger("training")
logger.setLevel(logging.INFO)
logger.propagate = False

_formatter = logging.Formatter("%(message)s")

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(_formatter)
logger.addHandler(_console_handler)

_file_handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
_file_handler.setFormatter(_formatter)
logger.addHandler(_file_handler)


def log(*args):
    """Drop-in replacement for print() that also writes to LOG_PATH."""
    logger.info(" ".join(str(a) for a in args))


log("\n" + "=" * 70)
log("ABLATION 2: BGE-ONLY CLASSIFIER (SENTENCE-LEVEL) -- TAMIL")
log("=" * 70)

# log("Train path:", TRAIN_PATH)
# log("Val path:", VAL_PATH)
# log("Test path:", TEST_PATH)
log("Output directory:", OUTPUT_DIR)
log("Log file:", LOG_PATH)
log("History file:", HISTORY_PATH)
log("Threshold results file:", THRESHOLD_PATH)
log("Model checkpoint file:", MODEL_PATH)


# ================================================================
# 4. DEVICE
# ================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

log("\n" + "=" * 70)
log("DEVICE")
log("=" * 70)

log("Device:", DEVICE)

if torch.cuda.is_available():

    log("GPU:", torch.cuda.get_device_name(0))

    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3

    log("GPU Memory:", round(total_memory, 2), "GB")


# ================================================================
# 5. REPRODUCIBILITY
# ================================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ================================================================
# 6. LABEL MAPPING (Tamil dataset -- edit categories to match
#    exactly what appears in your TSV's "category" column)
# ================================================================

# LABEL_MAP = {
#     "Not_offensive": 0,
#     "Offensive_Untargetede": 1,
#     "Offensive_Targeted_Insult_Individual": 1,
#     "Offensive_Targeted_Insult_Group": 1,
#     "Offensive_Targeted_Insult_Other": 1
# }
label_map = {"Not offensive": 0, "Abusive": 1, "Hate-Inducing": 1}


# ================================================================
# 7. LOAD + CLEAN A SINGLE TAMIL SPLIT
# ================================================================

# def load_and_clean(path, split_name):
#     """Load a tab-delimited Tamil offensive split and preprocess."""

#     df = pd.read_csv(path, sep="\t", header=None, on_bad_lines="skip")

#     df_clean = df[[0, 1]].copy()
#     df_clean.columns = ["comment", "category"]
#     df_clean = df_clean.dropna(subset=["comment", "category"]).reset_index(drop=True)

#     df_filtered = df_clean[df_clean["category"] != "not-Tamil"].copy()
#     df_filtered["label"] = df_filtered["category"].map(LABEL_MAP)

#     unmapped = df_filtered[df_filtered["label"].isna()]["category"].unique()
#     if len(unmapped) > 0:
#         log(f"  WARNING: Unmapped categories in {split_name}: {list(unmapped)}")

#     df_filtered = df_filtered.dropna(subset=["label"]).copy()
#     df_filtered["label"] = df_filtered["label"].astype(int)

#     log(f"\n--- {split_name} ---")
#     log(f"Raw rows: {len(df)} | After cleaning: {len(df_filtered)}")
#     log(f"Class distribution:\n{df_filtered['label'].value_counts()}")

#     df_filtered = df_filtered.reset_index(drop=True)

#     return df_filtered[["comment", "label"]]


# ================================================================
# 8. LOAD DATA (train / val / test are already separate files)
# ================================================================

def load_and_split(logger):
    """Load the single Sinhala CSV, clean it, and make stratified train/val/test splits."""
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Loaded {DATA_PATH}: {len(df)} raw rows | columns: {list(df.columns)}")

    df["label"] = df["Hate_speech"].map(label_map)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    df = df[[TEXT_COL, LABEL_COL]].copy()
    df.columns = ["Sentence", "label"]
    df = df.dropna(subset=["Sentence", "label"]).reset_index(drop=True)

    # df["label"] = df["category"].astype(str).str.strip().str.lower().map(LABEL_MAP)

    # unmapped = df[df["label"].isna()]["Hate_speech"].unique()
    # if len(unmapped) > 0:
    #     logger.info(f"  WARNING: Unmapped categories: {list(unmapped)}")

    # df = df.dropna(subset=["label"]).copy()
    # df["label"] = df["label"].astype(int)
    logger.info(f"After cleaning: {len(df)} rows")

    train_df, temp_df = train_test_split(
        df,
        test_size=VAL_FRAC + TEST_FRAC,
        stratify=df["label"],
        random_state=RANDOM_SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
    )

    # splits = {}
    # for name, part in (("TRAIN", train_df), ("DEV", val_df), ("TEST", test_df)):
    #     logger.info(f"--- {name} ---")
    #     logger.info(f"Rows: {len(part)}")
    #     logger.info(f"Class distribution:\n{part['label'].value_counts()}")
    #     splits[name] = (part["Sentence"].astype(str).tolist(), part["label"].values)

    return train_df, val_df, test_df

log("\n" + "=" * 70)
log("LOADING DATA")
log("=" * 70)

# train_df = load_and_clean(TRAIN_PATH, "train")
# val_df = load_and_clean(VAL_PATH, "val")
# test_df = load_and_clean(TEST_PATH, "test")

train_df, val_df, test_df = load_and_split(logger)

log("\n" + "=" * 70)
log("DATA SPLIT")
log("=" * 70)

log("Train:", len(train_df))
log("Validation:", len(val_df))
log("Test:", len(test_df))


# ================================================================
# 9. LOAD BGE-M3 (still frozen, now the ONLY feature source, and
#    used purely as a sentence embedder -- no token-wise use)
# ================================================================

log("\n" + "=" * 70)
log("LOADING BGE-M3")
log("=" * 70)

bge_tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL)

bge_model = AutoModel.from_pretrained(BGE_MODEL)

bge_model.to(DEVICE)
bge_model.eval()

for parameter in bge_model.parameters():
    parameter.requires_grad = False

BGE_HIDDEN_SIZE = bge_model.config.hidden_size

log("BGE hidden size:", BGE_HIDDEN_SIZE)


# ================================================================
# 10. MEAN POOLING
# ================================================================
#
# This turns BGE's per-token output sequence into a single
# sentence-level vector. This is the ONLY pooling used in this
# ablation -- there is no per-token / word-level processing.
# ================================================================

@torch.no_grad()
def mean_pool_hidden_states(hidden_states, attention_mask):

    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    masked_hidden = hidden_states * mask
    summed = masked_hidden.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)

    return summed / counts


# ================================================================
# 11. PRECOMPUTE BGE SENTENCE EMBEDDINGS
# ================================================================
#
# Since BGE is frozen and used only to produce one 1024-d vector
# per sentence, we precompute it once for the whole dataset and
# cache it on CPU as float16 -- exactly the same strategy the
# full model uses for Gemma.
# ================================================================

@torch.no_grad()
def precompute_bge_embeddings(texts, batch_size=8):

    log("\nPrecomputing BGE sentence embeddings...")

    embeddings = []
    total = len(texts)

    for start in range(0, total, batch_size):

        end = min(start + batch_size, total)
        batch_texts = texts[start:end]

        inputs = bge_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=BGE_MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

        outputs = bge_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        pooled = mean_pool_hidden_states(
            outputs.last_hidden_state,
            inputs["attention_mask"]
        )

        pooled = pooled.detach().cpu().half()

        embeddings.append(pooled)

        del inputs, outputs, pooled

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        if start == 0 or end == total or end % 500 == 0:
            log(f"  {end}/{total}")

    result = torch.cat(embeddings, dim=0)

    del embeddings
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    log("BGE cache shape:", tuple(result.shape))

    return result


# ================================================================
# 12. PRECOMPUTE BGE FEATURES
# ================================================================

log("\n" + "=" * 70)
log("PRECOMPUTING BGE FEATURES")
log("=" * 70)

train_bge = precompute_bge_embeddings(
    train_df["Sentence"].tolist(),
    batch_size=BGE_PRECOMPUTE_BATCH_SIZE
)

val_bge = precompute_bge_embeddings(
    val_df["Sentence"].tolist(),
    batch_size=BGE_PRECOMPUTE_BATCH_SIZE
)

test_bge = precompute_bge_embeddings(
    test_df["Sentence"].tolist(),
    batch_size=BGE_PRECOMPUTE_BATCH_SIZE
)


# ================================================================
# 13. RELEASE BGE (nothing else needs it now)
# ================================================================

log("\n" + "=" * 70)
log("RELEASING BGE")
log("=" * 70)

del bge_model, bge_tokenizer

gc.collect()

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

log("BGE released from GPU.")


# ================================================================
# 14. DATASET
# ================================================================
#
# Each example is just its precomputed sentence-level BGE vector
# plus its label -- no tokenization happens during training.
# ================================================================

class BGEOnlyDataset(Dataset):

    def __init__(self, dataframe, bge_embeddings):

        self.labels = dataframe["label"].tolist()
        self.bge_embeddings = bge_embeddings

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, idx):

        return {
            "label": self.labels[idx],
            "bge_hidden": self.bge_embeddings[idx]
        }


train_dataset = BGEOnlyDataset(train_df, train_bge)
val_dataset = BGEOnlyDataset(val_df, val_bge)
test_dataset = BGEOnlyDataset(test_df, test_bge)


# ================================================================
# 15. COLLATE FUNCTION
# ================================================================

def collate_fn(batch):

    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.long
    )

    bge_hidden = torch.stack(
        [item["bge_hidden"] for item in batch]
    )

    return {
        "bge_hidden": bge_hidden,
        "labels": labels
    }


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn
)


# ================================================================
# 16. MODEL
# ================================================================
#
#     BGE sentence embedding (1024)
#            |
#         Fusion            <- same shape/role as the full model's
#          768                 fusion layer (Linear+LayerNorm+GELU+Dropout)
#            |
#       Classifier          <- IDENTICAL to the full model's classifier
#            |
#         2 classes
#
# ================================================================

class BGEOnlyClassifier(nn.Module):

    def __init__(
        self,
        bge_dim,
        fusion_dim=768,
        classifier_hidden=256,
        num_classes=2
    ):

        super().__init__()

        # --------------------------------------------------------
        # Fusion (here just a projection of the pooled BGE vector,
        # kept so the classifier's input size still matches the
        # full model's fusion_dim)
        # --------------------------------------------------------

        self.fusion = nn.Sequential(
            nn.Linear(bge_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.20)
        )

        # --------------------------------------------------------
        # Classifier -- identical architecture to the full model
        # --------------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, classifier_hidden),
            nn.LayerNorm(classifier_hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(classifier_hidden, num_classes)
        )

    def forward(self, bge_hidden):

        bge_hidden = bge_hidden.float()

        fused = self.fusion(bge_hidden)

        logits = self.classifier(fused)

        return {"logits": logits}


# ================================================================
# 17. CREATE MODEL
# ================================================================

log("\n" + "=" * 70)
log("CREATING MODEL")
log("=" * 70)

model = BGEOnlyClassifier(
    bge_dim=BGE_HIDDEN_SIZE,
    fusion_dim=FUSION_DIM,
    classifier_hidden=CLASSIFIER_HIDDEN,
    num_classes=NUM_CLASSES
)

model.to(DEVICE)


# ================================================================
# 18. PARAMETER COUNT
# ================================================================

total_params = 0
trainable_params = 0

for name, parameter in model.named_parameters():

    count = parameter.numel()
    total_params += count

    if parameter.requires_grad:
        trainable_params += count

log("Total parameters:", f"{total_params:,}")
log("Trainable parameters:", f"{trainable_params:,}")


# ================================================================
# 19. CLASS WEIGHTS (identical to the full model)
# ================================================================

train_labels = train_df["label"].values

class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)

log("\n" + "=" * 70)
log("CLASS COUNTS")
log("=" * 70)

for i, count in enumerate(class_counts):
    log(f"Class {i}: {count}")

class_weights = len(train_labels) / (NUM_CLASSES * class_counts)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

log("\nClass weights:", class_weights_tensor)


# ================================================================
# 20. LOSS / OPTIMIZER / SCHEDULER (identical to the full model)
# ================================================================

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=1,
    min_lr=1e-6
)


# ================================================================
# 21. TRAINING FUNCTION
# ================================================================

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    for batch_idx, batch in enumerate(loader):

        bge_hidden = batch["bge_hidden"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(bge_hidden=bge_hidden)

        logits = outputs["logits"]

        loss = criterion(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(logits, dim=-1)

        all_labels.extend(labels.detach().cpu().numpy())
        all_predictions.extend(predictions.detach().cpu().numpy())

        if (batch_idx + 1) % 500 == 0:

            log(f"  Batch {batch_idx + 1}/{len(loader)} | Loss: {loss.item():.4f}")

    avg_loss = running_loss / len(loader)

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "labels": np.array(all_labels),
        "predictions": np.array(all_predictions)
    }


# ================================================================
# 22. EVALUATION FUNCTION
# ================================================================

@torch.no_grad()
def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    for batch in loader:

        bge_hidden = batch["bge_hidden"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(bge_hidden=bge_hidden)

        logits = outputs["logits"]

        loss = criterion(logits, labels)

        running_loss += loss.item()

        probabilities = torch.softmax(logits, dim=-1)
        predictions = torch.argmax(logits, dim=-1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())
        all_probabilities.extend(probabilities[:, 1].cpu().numpy())

    avg_loss = running_loss / len(loader)

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    try:
        roc_auc = roc_auc_score(all_labels, all_probabilities)
    except ValueError:
        roc_auc = float("nan")

    try:
        pr_auc = average_precision_score(all_labels, all_probabilities)
    except ValueError:
        pr_auc = float("nan")

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "labels": np.array(all_labels),
        "predictions": np.array(all_predictions),
        "probabilities": np.array(all_probabilities)
    }


# ================================================================
# 23. TRAINING LOOP
# ================================================================

log("\n" + "=" * 70)
log("START TRAINING")
log("=" * 70)

best_val_f1 = -float("inf")
best_epoch = 0
patience_counter = 0
history = []
best_model_state = None

for epoch in range(1, EPOCHS + 1):

    log("\n")
    log("=" * 70)
    log(f"EPOCH {epoch}/{EPOCHS}")
    log("=" * 70)

    train_metrics = train_one_epoch(model, train_loader, optimizer, criterion)

    val_metrics = evaluate(model, val_loader, criterion)

    scheduler.step(val_metrics["f1"])

    current_lr = optimizer.param_groups[0]["lr"]

    log("\nTRAIN")
    log(f"Loss      : {train_metrics['loss']:.6f}")
    log(f"Accuracy  : {train_metrics['accuracy']:.6f}")
    log(f"Precision : {train_metrics['precision']:.6f}")
    log(f"Recall    : {train_metrics['recall']:.6f}")
    log(f"Macro F1  : {train_metrics['f1']:.6f}")

    log("\nVALIDATION")
    log(f"Loss      : {val_metrics['loss']:.6f}")
    log(f"Accuracy  : {val_metrics['accuracy']:.6f}")
    log(f"Precision : {val_metrics['precision']:.6f}")
    log(f"Recall    : {val_metrics['recall']:.6f}")
    log(f"Macro F1  : {val_metrics['f1']:.6f}")
    log(f"ROC-AUC   : {val_metrics['roc_auc']:.6f}")
    log(f"PR-AUC    : {val_metrics['pr_auc']:.6f}")
    log(f"LR        : {current_lr:.8f}")

    log("\nVALIDATION CLASSIFICATION REPORT")
    log("-" * 70)

    log(
        classification_report(
            val_metrics["labels"],
            val_metrics["predictions"],
            target_names=["Not offensive", "Offensive"],
            digits=6,
            zero_division=0
        )
    )

    history.append({
        "experiment": EXPERIMENT_NAME,
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_accuracy": train_metrics["accuracy"],
        "train_precision": train_metrics["precision"],
        "train_recall": train_metrics["recall"],
        "train_f1": train_metrics["f1"],
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
        "val_roc_auc": val_metrics["roc_auc"],
        "val_pr_auc": val_metrics["pr_auc"],
        "lr": current_lr
    })

    if val_metrics["f1"] > best_val_f1:

        best_val_f1 = val_metrics["f1"]
        best_epoch = epoch
        patience_counter = 0

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        log("\n*** NEW BEST MODEL ***")
        log(f"Best validation Macro-F1: {best_val_f1:.6f}")

    else:

        patience_counter += 1

        log(f"\nNo improvement. Patience: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:

            log("\nEarly stopping.")
            break


# ================================================================
# 24. RESTORE BEST MODEL
# ================================================================

log("\n" + "=" * 70)
log("RESTORING BEST MODEL")
log("=" * 70)

if best_model_state is not None:
    model.load_state_dict(best_model_state)

model.to(DEVICE)

log("Best epoch:", best_epoch)
log("Best validation Macro-F1:", f"{best_val_f1:.6f}")


# ================================================================
# 25. FINAL VALIDATION
# ================================================================

log("\n" + "=" * 70)
log("FINAL VALIDATION EVALUATION")
log("=" * 70)

val_results = evaluate(model, val_loader, criterion)

log(f"Accuracy  : {val_results['accuracy']:.6f}")
log(f"Precision : {val_results['precision']:.6f}")
log(f"Recall    : {val_results['recall']:.6f}")
log(f"Macro F1  : {val_results['f1']:.6f}")
log(f"ROC-AUC   : {val_results['roc_auc']:.6f}")
log(f"PR-AUC    : {val_results['pr_auc']:.6f}")


# ================================================================
# 26. VALIDATION THRESHOLD SEARCH
# ================================================================

val_labels = val_results["labels"]
val_probabilities = val_results["probabilities"]

thresholds = np.arange(0.01, 0.51, 0.01)

threshold_results = []

for threshold in thresholds:

    predictions = (val_probabilities >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        val_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(val_labels, predictions)

    threshold_results.append({
        "experiment": EXPERIMENT_NAME,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

threshold_df = pd.DataFrame(threshold_results)

best_threshold_row = threshold_df.loc[threshold_df["f1"].idxmax()]

BEST_THRESHOLD = float(best_threshold_row["threshold"])

log("\n" + "=" * 70)
log("VALIDATION THRESHOLD SEARCH")
log("=" * 70)

log(threshold_df.sort_values("f1", ascending=False).head(10))

log("\nBest threshold:", BEST_THRESHOLD)
log("Best validation Macro-F1:", f"{best_threshold_row['f1']:.6f}")


# ================================================================
# 27. FINAL TEST EVALUATION
# ================================================================

log("\n" + "=" * 70)
log("FINAL TEST EVALUATION")
log("=" * 70)

test_results = evaluate(model, test_loader, criterion)

test_labels = test_results["labels"]
test_probabilities = test_results["probabilities"]

test_predictions = (test_probabilities >= BEST_THRESHOLD).astype(int)

test_accuracy = accuracy_score(test_labels, test_predictions)

test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
    test_labels,
    test_predictions,
    average="macro",
    zero_division=0
)

try:
    test_roc_auc = roc_auc_score(test_labels, test_probabilities)
except ValueError:
    test_roc_auc = float("nan")

try:
    test_pr_auc = average_precision_score(test_labels, test_probabilities)
except ValueError:
    test_pr_auc = float("nan")

log(f"Accuracy  : {test_accuracy:.6f}")
log(f"Precision : {test_precision:.6f}")
log(f"Recall    : {test_recall:.6f}")
log(f"Macro F1  : {test_f1:.6f}")
log(f"ROC-AUC   : {test_roc_auc:.6f}")
log(f"PR-AUC    : {test_pr_auc:.6f}")
log(f"Threshold : {BEST_THRESHOLD:.2f}")


# ================================================================
# 28. CLASSIFICATION REPORT (TEST)
# ================================================================

log("\n" + "=" * 70)
log("CLASSIFICATION REPORT (TEST)")
log("=" * 70)

log(
    classification_report(
        test_labels,
        test_predictions,
        target_names=["Not offensive", "Offensive"],
        digits=6,
        zero_division=0
    )
)


# ================================================================
# 29. CONFUSION MATRIX
# ================================================================

log("\n" + "=" * 70)
log("CONFUSION MATRIX")
log("=" * 70)

cm = confusion_matrix(test_labels, test_predictions)

log(cm)


# ================================================================
# 29B. BOOTSTRAP CONFIDENCE INTERVALS (TEST SET, 10,000 RESAMPLES)
# ================================================================

N_BOOTSTRAP = 10000

BOOTSTRAP_PATH = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_bootstrap_results.csv")

log("\n" + "=" * 70)
log("BOOTSTRAP EVALUATION (TEST SET)")
log("=" * 70)

log(f"Number of bootstrap resamples: {N_BOOTSTRAP}")

bootstrap_rng = np.random.default_rng(SEED)

n_test = len(test_labels)

bootstrap_accuracy = []
bootstrap_precision = []
bootstrap_recall = []
bootstrap_f1 = []
bootstrap_toxic_f1 = []
bootstrap_roc_auc = []
bootstrap_pr_auc = []

for bootstrap_idx in range(N_BOOTSTRAP):

    sample_indices = bootstrap_rng.integers(0, n_test, size=n_test)

    boot_labels = test_labels[sample_indices]
    boot_predictions = test_predictions[sample_indices]
    boot_probabilities = test_probabilities[sample_indices]

    if len(np.unique(boot_labels)) < 2:
        continue

    boot_accuracy = accuracy_score(boot_labels, boot_predictions)

    boot_precision, boot_recall, boot_f1, _ = precision_recall_fscore_support(
        boot_labels,
        boot_predictions,
        average="macro",
        zero_division=0
    )

    # Offensive/Toxic F1
    _, _, boot_toxic_f1, _ = precision_recall_fscore_support(
        boot_labels,
        boot_predictions,
        average="binary",
        pos_label=1,
        zero_division=0
    )

    try:
        boot_roc_auc = roc_auc_score(boot_labels, boot_probabilities)
    except ValueError:
        boot_roc_auc = float("nan")

    try:
        boot_pr_auc = average_precision_score(boot_labels, boot_probabilities)
    except ValueError:
        boot_pr_auc = float("nan")

    bootstrap_accuracy.append(boot_accuracy)
    bootstrap_precision.append(boot_precision)
    bootstrap_recall.append(boot_recall)
    bootstrap_f1.append(boot_f1)
    bootstrap_toxic_f1.append(boot_toxic_f1)
    bootstrap_roc_auc.append(boot_roc_auc)
    bootstrap_pr_auc.append(boot_pr_auc)

    if (bootstrap_idx + 1) % 1000 == 0:
        log(f"  Bootstrap resample {bootstrap_idx + 1}/{N_BOOTSTRAP}")

bootstrap_accuracy = np.array(bootstrap_accuracy)
bootstrap_precision = np.array(bootstrap_precision)
bootstrap_recall = np.array(bootstrap_recall)
bootstrap_f1 = np.array(bootstrap_f1)
bootstrap_toxic_f1 = np.array(bootstrap_toxic_f1)
bootstrap_roc_auc = np.array(bootstrap_roc_auc)
bootstrap_pr_auc = np.array(bootstrap_pr_auc)


def summarize_bootstrap(values):

    values = values[~np.isnan(values)]

    mean = float(np.mean(values))
    std = float(np.std(values))
    ci_lower = float(np.percentile(values, 2.5))
    ci_upper = float(np.percentile(values, 97.5))

    return mean, std, ci_lower, ci_upper


bootstrap_summary_rows = []

for metric_name, metric_values in [
    ("accuracy", bootstrap_accuracy),
    ("precision", bootstrap_precision),
    ("recall", bootstrap_recall),
    ("f1", bootstrap_f1),
    ("toxic-f1", bootstrap_toxic_f1),
    ("roc_auc", bootstrap_roc_auc),
    ("pr_auc", bootstrap_pr_auc)
]:

    mean, std, ci_lower, ci_upper = summarize_bootstrap(metric_values)

    bootstrap_summary_rows.append({
        "experiment": EXPERIMENT_NAME,
        "metric": metric_name,
        "mean": mean,
        "std": std,
        "ci_lower_95": ci_lower,
        "ci_upper_95": ci_upper,
        "n_bootstrap": N_BOOTSTRAP
    })

    log(f"{metric_name:10s} | mean: {mean:.6f} | std: {std:.6f} | 95% CI: [{ci_lower:.6f}, {ci_upper:.6f}]")

bootstrap_df = pd.DataFrame(bootstrap_summary_rows)
bootstrap_df.to_csv(BOOTSTRAP_PATH, index=False)

log("\nBootstrap results saved:")
log(BOOTSTRAP_PATH)


# ================================================================
# 30. SAVE TRAINING HISTORY / THRESHOLD RESULTS / MODEL
# ================================================================

history_df = pd.DataFrame(history)
history_df.to_csv(HISTORY_PATH, index=False)

log("\nTraining history saved:")
log(HISTORY_PATH)

threshold_df.to_csv(THRESHOLD_PATH, index=False)

log("Threshold results saved:")
log(THRESHOLD_PATH)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_threshold": BEST_THRESHOLD,
        "config": {
            "experiment_name": EXPERIMENT_NAME,
            "bge_model": BGE_MODEL,
            "bge_hidden_size": BGE_HIDDEN_SIZE,
            "fusion_dim": FUSION_DIM,
            "classifier_hidden": CLASSIFIER_HIDDEN,
            "num_classes": NUM_CLASSES
        }
    },
    MODEL_PATH
)

log("\nModel saved:")
log(MODEL_PATH)


# ================================================================
# 31. FINAL SUMMARY
# ================================================================

log("\n" + "=" * 70)
log("FINAL SUMMARY")
log("=" * 70)

log("Experiment:", EXPERIMENT_NAME)
log("Training:", len(train_df))
log("Validation:", len(val_df))
log("Test:", len(test_df))
log("BGE dimension:", BGE_HIDDEN_SIZE)
log("Best epoch:", best_epoch)
log("Best validation Macro-F1:", f"{best_val_f1:.6f}")
log("Test Accuracy:", f"{test_accuracy:.6f}")
log("Test Macro-F1:", f"{test_f1:.6f}")
log("Test ROC-AUC:", f"{test_roc_auc:.6f}")
log("Test PR-AUC:", f"{test_pr_auc:.6f}")
log("Selected threshold:", f"{BEST_THRESHOLD:.2f}")

log("\n" + "=" * 70)
log("ABLATION 2 (BGE-ONLY, SENTENCE-LEVEL, TAMIL) EXPERIMENT COMPLETE")
log("=" * 70)

log(f"\nFull run log saved to: {LOG_PATH}")
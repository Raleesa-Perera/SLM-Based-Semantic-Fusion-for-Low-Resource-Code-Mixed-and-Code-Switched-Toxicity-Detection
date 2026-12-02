# ================================================================
# ABLATION 4: BGE (TOKEN-WISE) + GEMMA -- CROSS-ATTENTION POOLING,
# THEN CONCATENATION (TAMIL)
#
# CHANGED from the previous "naive concatenation" version of this
# ablation: BGE is no longer mean-pooled before projection. Instead:
#   - BGE keeps its full per-token output sequence.
#   - Each token is projected 1024 -> 256 (same Linear/LayerNorm/
#     GELU/Dropout block as before, just applied per-token instead
#     of to a single pooled vector).
#   - A Gemma-conditioned cross-attention layer uses the Gemma
#     sentence embedding as a query over those 256-d BGE token
#     vectors, collapsing them into ONE 256-d attended vector.
#   - That attended vector is concatenated with the Gemma embedding
#     exactly as before (256 + 1536 = 1792-d), then fused and
#     classified with the unchanged fusion/classifier head.
#
# Still removed relative to the "full model" described in earlier
# ablations: the 7-way soft language embedding and the gate.
#
# What's still identical to the full model / earlier ablations:
#   - Both BGE and Gemma as frozen, precomputed feature sources
#   - Class weights / loss / optimizer / scheduler
#   - The training loop, early stopping, per-epoch classification
#     report, threshold search, final test evaluation
#   - The fusion + classifier head shapes (1792 -> 768 -> 256 -> 2)
#
# What's different in this version (data loading):
#   - Instead of loading ONE csv and splitting it 80/10/10, this
#     version loads three separate tab-delimited Tamil offensive
#     splits (train / val / test) that are already split.
#   - Label preprocessing now uses the Tamil offensive category
#     scheme (comment/category columns, "not-Tamil" rows dropped,
#     categories mapped to binary labels via LABEL_MAP).
#
# Flow for a single sentence in this ablation:
#
#     Sentence -> BGE-M3 (frozen) -> per-token 1024-d vectors (L, 1024)
#              -> BGE projection, per token (1024 -> 256)   -> (L, 256)
#
#     Sentence -> Gemma (frozen) -> mean-pooled 1536-d vector
#
#     Gemma 1536-d vector used as the QUERY into cross-attention
#     over the (L, 256) BGE token vectors -> ONE attended 256-d vector
#
#     [BGE-attended 256-d]  concatenate  [Gemma 1536-d]  ->  1792-d
#              -> fusion layer (1792 -> 768)
#              -> classifier (768 -> 256 -> 2)
#              -> prediction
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

from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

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

# TRAIN_PATH = "/home/cse_g3/Subhagya/notebooks/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_train.csv"
# VAL_PATH = "/home/cse_g3/Subhagya/notebooks/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_dev.csv"
# TEST_PATH = "/home/cse_g3/Subhagya/notebooks/data/dravidian_data/DravidianCodeMix/tamil_offensive_full_test.csv"

DATA_PATH = "sentence-level-annotation.csv"

BGE_MODEL = "BAAI/bge-m3"

GEMMA_MODEL = "google/gemma-4-E2B-it"

OUTPUT_DIR = "list-parsing/ablation_si/5-sinhala"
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

GEMMA_MAX_LENGTH = 256
GEMMA_PRECOMPUTE_BATCH_SIZE = 1

# ---------------------------------------------------------------
# Projection / fusion / classifier dimensions
# (identical to the full model)
# ---------------------------------------------------------------

BGE_PROJECTED_DIM = 256

FUSION_DIM = 768
CLASSIFIER_HIDDEN = 256
NUM_CLASSES = 2

# ================================================================
# EXPERIMENT NAME
# ================================================================

EXPERIMENT_NAME = "ablation3b_bge_token_crossattn_gemma_concat"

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
log("ABLATION 3B: BGE (TOKEN-WISE) + GEMMA -- CROSS-ATTENTION + CONCAT (TAMIL)")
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
# 6. LABEL MAPPING (TAMIL OFFENSIVE DATASET)
# ================================================================
#
# NOTE: adjust these category strings to exactly match what's in
# your tsv files. Any category not present here (other than
# "not-Tamil", which is dropped explicitly) will trigger the
# "Unmapped categories" warning below and those rows will be
# dropped.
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
# 7. LOAD + CLEAN A SINGLE TAB-DELIMITED SPLIT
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

#     return df_filtered["comment"].astype(str).tolist(), df_filtered["label"].values


# ================================================================
# 8. LOAD DATA (train / val / test come in as separate files)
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

# train_texts, train_labels_arr = load_and_clean(TRAIN_PATH, "Train")
# val_texts, val_labels_arr = load_and_clean(VAL_PATH, "Validation")
# test_texts, test_labels_arr = load_and_clean(TEST_PATH, "Test")

# train_df = pd.DataFrame({"Sentence": train_texts, "label": train_labels_arr})
# val_df = pd.DataFrame({"Sentence": val_texts, "label": val_labels_arr})
# test_df = pd.DataFrame({"Sentence": test_texts, "label": test_labels_arr})

train_df, val_df, test_df = load_and_split(logger)

log("\n" + "=" * 70)
log("DATA SPLIT")
log("=" * 70)

log("Train:", len(train_df))
log("Validation:", len(val_df))
log("Test:", len(test_df))


# ================================================================
# 9. LOAD BGE-M3 (frozen, used as a sentence embedder)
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
# 10. LOAD GEMMA-4-E2B (frozen)
# ================================================================

log("\n" + "=" * 70)
log("LOADING GEMMA-4-E2B")
log("=" * 70)

gemma_tokenizer = AutoTokenizer.from_pretrained(GEMMA_MODEL)

if gemma_tokenizer.pad_token is None:
    gemma_tokenizer.pad_token = gemma_tokenizer.eos_token

from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # nf4 is the standard choice, more accurate than fp4
    bnb_4bit_compute_dtype=torch.float16,  # matches your existing fp16 cache dtype
    bnb_4bit_use_double_quant=True       # extra ~0.4 bit/param saving, negligible cost
)

gemma_model = AutoModelForCausalLM.from_pretrained(
    GEMMA_MODEL,
    quantization_config=bnb_config,
    device_map="auto",       # required for quantized models — no manual .to(DEVICE)
    low_cpu_mem_usage=True
)


gemma_model.eval()

for parameter in gemma_model.parameters():
    parameter.requires_grad = False

gemma_backbone = gemma_model.model

log("Gemma backbone type:", type(gemma_backbone).__name__)

GEMMA_HIDDEN_SIZE = getattr(gemma_backbone.config, "hidden_size", None)

if GEMMA_HIDDEN_SIZE is None:

    text_config = getattr(gemma_model.config, "text_config", None)

    if text_config is not None:
        GEMMA_HIDDEN_SIZE = getattr(text_config, "hidden_size", None)

if GEMMA_HIDDEN_SIZE is None:

    log("Gemma hidden size not directly available in config.")
    log("Inferring hidden size from Gemma backbone output...")

    with torch.no_grad():

        dummy_inputs = gemma_tokenizer(
            "hello",
            return_tensors="pt",
            truncation=True,
            max_length=8
        )

        dummy_inputs = {
            key: value.to(DEVICE) for key, value in dummy_inputs.items()
        }

        dummy_outputs = gemma_backbone(
            input_ids=dummy_inputs["input_ids"],
            attention_mask=dummy_inputs["attention_mask"]
        )

        GEMMA_HIDDEN_SIZE = dummy_outputs.last_hidden_state.shape[-1]

        del dummy_inputs, dummy_outputs

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

log("Gemma hidden size:", GEMMA_HIDDEN_SIZE)


# ================================================================
# 11. MEAN POOLING
# ================================================================
#
# CHANGED: now only used for Gemma's per-token output sequence,
# turning it into a single sentence-level vector. BGE keeps its
# per-token outputs (see precompute_bge_embeddings below) so the
# model can cross-attend over them instead of pooling them here.
# ================================================================

@torch.no_grad()
def mean_pool_hidden_states(hidden_states, attention_mask):

    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    masked_hidden = hidden_states * mask
    summed = masked_hidden.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)

    return summed / counts


# ================================================================
# 12. GEMMA PROMPT
# ================================================================

def create_gemma_prompt(text):

    messages = [{"role": "user", "content": text}]

    return gemma_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )


# ================================================================
# 13. PRECOMPUTE BGE TOKEN-WISE EMBEDDINGS
# ================================================================
#
# CHANGED: this used to mean-pool each batch's BGE output into one
# sentence vector. It now keeps the full per-token hidden states so
# the model can cross-attend over them later. To be able to
# torch.cat every batch's (batch, seq_len, hidden) tensor into one
# dataset-wide (N, seq_len, hidden) tensor, every batch must produce
# the SAME seq_len -- so padding is changed from padding=True
# (pads to the longest sequence in each batch) to
# padding="max_length" (always pads to BGE_MAX_LENGTH). The
# per-example attention mask is also kept and returned, since the
# cross-attention step needs it to ignore padding tokens.
# ================================================================

@torch.no_grad()
def precompute_bge_embeddings(texts, batch_size=8):

    log("\nPrecomputing BGE token-wise embeddings...")

    embeddings = []
    attention_masks = []
    total = len(texts)

    for start in range(0, total, batch_size):

        end = min(start + batch_size, total)
        batch_texts = texts[start:end]

        inputs = bge_tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=BGE_MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

        outputs = bge_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        token_hidden = outputs.last_hidden_state.detach().cpu().half()
        batch_mask = inputs["attention_mask"].detach().cpu()

        embeddings.append(token_hidden)
        attention_masks.append(batch_mask)

        del inputs, outputs, token_hidden, batch_mask

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        if start == 0 or end == total or end % 500 == 0:
            log(f"  {end}/{total}")

    result = torch.cat(embeddings, dim=0)
    mask_result = torch.cat(attention_masks, dim=0)

    del embeddings, attention_masks
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    log("BGE token-wise cache shape:", tuple(result.shape))
    log("BGE attention mask cache shape:", tuple(mask_result.shape))

    return result, mask_result


# ================================================================
# 14. PRECOMPUTE GEMMA SENTENCE EMBEDDINGS
# ================================================================

@torch.no_grad()
def precompute_gemma_embeddings(texts, batch_size=1):

    log("\nPrecomputing Gemma representations...")

    prompts = [create_gemma_prompt(text) for text in texts]

    embeddings = []
    total = len(prompts)

    for start in range(0, total, batch_size):

        end = min(start + batch_size, total)
        batch_prompts = prompts[start:end]

        inputs = gemma_tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=GEMMA_MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

        outputs = gemma_backbone(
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

        if start == 0 or end == total or end % 100 == 0:
            log(f"  {end}/{total}")

    result = torch.cat(embeddings, dim=0)

    del embeddings, prompts
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    log("Gemma cache shape:", tuple(result.shape))

    return result


# ================================================================
# 15. PRECOMPUTE FEATURES (BOTH MODELS)
# ================================================================

log("\n" + "=" * 70)
log("PRECOMPUTING BGE FEATURES")
log("=" * 70)

train_bge, train_bge_mask = precompute_bge_embeddings(
    train_df["Sentence"].tolist(),
    batch_size=BGE_PRECOMPUTE_BATCH_SIZE
)

val_bge, val_bge_mask = precompute_bge_embeddings(
    val_df["Sentence"].tolist(),
    batch_size=BGE_PRECOMPUTE_BATCH_SIZE
)

test_bge, test_bge_mask = precompute_bge_embeddings(
    test_df["Sentence"].tolist(),
    batch_size=BGE_PRECOMPUTE_BATCH_SIZE
)

log("\n" + "=" * 70)
log("PRECOMPUTING GEMMA FEATURES")
log("=" * 70)

train_gemma = precompute_gemma_embeddings(
    train_df["Sentence"].tolist(),
    batch_size=GEMMA_PRECOMPUTE_BATCH_SIZE
)

val_gemma = precompute_gemma_embeddings(
    val_df["Sentence"].tolist(),
    batch_size=GEMMA_PRECOMPUTE_BATCH_SIZE
)

test_gemma = precompute_gemma_embeddings(
    test_df["Sentence"].tolist(),
    batch_size=GEMMA_PRECOMPUTE_BATCH_SIZE
)


# ================================================================
# 16. RELEASE BOTH MODELS (nothing else needs them now)
# ================================================================

log("\n" + "=" * 70)
log("RELEASING BGE AND GEMMA")
log("=" * 70)

del bge_model, bge_tokenizer
del gemma_backbone, gemma_model, gemma_tokenizer

gc.collect()

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

log("BGE and Gemma released from GPU.")


# ================================================================
# 17. DATASET
# ================================================================
#
# Each example is its precomputed BGE vector, its precomputed
# Gemma vector, and its label -- no tokenization at training time.
# ================================================================

class BGEGemmaConcatDataset(Dataset):

    def __init__(self, dataframe, bge_embeddings, bge_attention_masks, gemma_embeddings):

        self.labels = dataframe["label"].tolist()
        self.bge_embeddings = bge_embeddings
        self.bge_attention_masks = bge_attention_masks
        self.gemma_embeddings = gemma_embeddings

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, idx):

        return {
            "label": self.labels[idx],
            "bge_hidden": self.bge_embeddings[idx],
            "bge_attention_mask": self.bge_attention_masks[idx],
            "gemma_hidden": self.gemma_embeddings[idx]
        }


train_dataset = BGEGemmaConcatDataset(train_df, train_bge, train_bge_mask, train_gemma)
val_dataset = BGEGemmaConcatDataset(val_df, val_bge, val_bge_mask, val_gemma)
test_dataset = BGEGemmaConcatDataset(test_df, test_bge, test_bge_mask, test_gemma)


# ================================================================
# 18. COLLATE FUNCTION
# ================================================================

def collate_fn(batch):

    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.long
    )

    bge_hidden = torch.stack([item["bge_hidden"] for item in batch])
    bge_attention_mask = torch.stack([item["bge_attention_mask"] for item in batch])
    gemma_hidden = torch.stack([item["gemma_hidden"] for item in batch])

    return {
        "bge_hidden": bge_hidden,
        "bge_attention_mask": bge_attention_mask,
        "gemma_hidden": gemma_hidden,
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
# 19. MODEL
# ================================================================
#
#   BGE per-token embeddings (L, 1024)   Gemma sentence embedding (1536)
#            |                                    |
#      BGE projection, per token                  |
#       (1024 -> 256) -> (L, 256)                  |
#            |                                    |
#            +---- cross-attention (Gemma query   |
#            |      over BGE token keys/values) --+
#            |      -> ONE attended 256-d vector
#            |                                    |
#            +------------ concatenate ------------+
#                             |
#                          1792-d
#                             |
#                          Fusion
#                          (1792 -> 768)
#                             |
#                        Classifier          <- IDENTICAL to the
#                        (768 -> 256 -> 2)      full model's classifier
#                             |
#                          2 classes
#
# CHANGED: cross-attention added back in (Gemma-conditioned, over
# BGE's token-wise projected embeddings). Still no gate, no
# language embedding.
# ================================================================

# ================================================================
# CHANGED: new module. Uses the Gemma sentence embedding as a
# single query that attends over BGE's (already-projected) 256-d
# per-token vectors, collapsing the (L, 256) sequence into ONE
# 256-d vector. Padding tokens are masked out with -inf before the
# softmax so they get zero attention weight.
# ================================================================

class GemmaQueryCrossAttention(nn.Module):

    def __init__(self, gemma_dim, bge_projected_dim):

        super().__init__()

        self.query_proj = nn.Linear(gemma_dim, bge_projected_dim)
        self.scale = bge_projected_dim ** 0.5

    def forward(self, gemma_hidden, bge_token_embeddings, bge_attention_mask):

        # gemma_hidden: (B, gemma_dim)
        # bge_token_embeddings: (B, L, bge_projected_dim)
        # bge_attention_mask: (B, L)

        query = self.query_proj(gemma_hidden).unsqueeze(1)  # (B, 1, D)

        scores = torch.matmul(
            query, bge_token_embeddings.transpose(-2, -1)
        ) / self.scale  # (B, 1, L)

        padding_mask = (bge_attention_mask == 0).unsqueeze(1)  # (B, 1, L)
        scores = scores.masked_fill(padding_mask, float("-inf"))

        attention_weights = torch.softmax(scores, dim=-1)  # (B, 1, L)

        attended = torch.matmul(attention_weights, bge_token_embeddings)  # (B, 1, D)

        return attended.squeeze(1)  # (B, D)


class BGEGemmaConcatClassifier(nn.Module):

    def __init__(
        self,
        bge_dim,
        gemma_dim,
        bge_projected_dim=256,
        fusion_dim=768,
        classifier_hidden=256,
        num_classes=2
    ):

        super().__init__()

        # --------------------------------------------------------
        # BGE projection: 1024 -> 256 (applied per token; nn.Linear/
        # LayerNorm/GELU/Dropout all operate on the last dimension,
        # so this Sequential is unchanged and now just receives a
        # (B, L, bge_dim) tensor instead of a (B, bge_dim) tensor)
        # --------------------------------------------------------

        self.bge_projection = nn.Sequential(
            nn.Linear(bge_dim, bge_projected_dim),
            nn.LayerNorm(bge_projected_dim),
            nn.GELU(),
            nn.Dropout(0.10)
        )

        # --------------------------------------------------------
        # CHANGED: cross-attention pooling, Gemma query over BGE
        # per-token projected keys/values -> single 256-d vector
        # --------------------------------------------------------

        self.cross_attention = GemmaQueryCrossAttention(
            gemma_dim=gemma_dim,
            bge_projected_dim=bge_projected_dim
        )

        # --------------------------------------------------------
        # Fusion: (256 + 1536) = 1792 -> 768
        # --------------------------------------------------------

        self.fusion = nn.Sequential(
            nn.Linear(bge_projected_dim + gemma_dim, fusion_dim),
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

    def forward(self, bge_hidden, bge_attention_mask, gemma_hidden):

        bge_hidden = bge_hidden.float()
        gemma_hidden = gemma_hidden.float()

        # ========================================================
        # BGE PROJECTION (now per token: bge_hidden is (B, L, bge_dim)
        # -> bge_projected is (B, L, bge_projected_dim))
        # ========================================================

        bge_projected = self.bge_projection(bge_hidden)

        # ========================================================
        # CHANGED: CROSS-ATTENTION POOLING (Gemma query attends over
        # BGE's projected token vectors, collapsing them to one
        # 256-d vector) -- replaces the old direct use of a single
        # pre-pooled BGE vector
        # ========================================================

        bge_attended = self.cross_attention(
            gemma_hidden=gemma_hidden,
            bge_token_embeddings=bge_projected,
            bge_attention_mask=bge_attention_mask
        )

        # ========================================================
        # CONCATENATION (unchanged: attended BGE vector + Gemma
        # vector, same 256 + 1536 = 1792-d width as before)
        # ========================================================

        concatenated = torch.cat([bge_attended, gemma_hidden], dim=-1)

        # ========================================================
        # FUSION + CLASSIFICATION
        # ========================================================

        fused = self.fusion(concatenated)

        logits = self.classifier(fused)

        return {"logits": logits}


# ================================================================
# 20. CREATE MODEL
# ================================================================

log("\n" + "=" * 70)
log("CREATING MODEL")
log("=" * 70)

model = BGEGemmaConcatClassifier(
    bge_dim=BGE_HIDDEN_SIZE,
    gemma_dim=GEMMA_HIDDEN_SIZE,
    bge_projected_dim=BGE_PROJECTED_DIM,
    fusion_dim=FUSION_DIM,
    classifier_hidden=CLASSIFIER_HIDDEN,
    num_classes=NUM_CLASSES
)

model.to(DEVICE)


# ================================================================
# 21. PARAMETER COUNT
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
# 22. CLASS WEIGHTS (identical to the full model)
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
# 23. LOSS / OPTIMIZER / SCHEDULER (identical to the full model)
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
# 24. TRAINING FUNCTION
# ================================================================

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0.0

    all_labels = []
    all_predictions = []

    for batch_idx, batch in enumerate(loader):

        bge_hidden = batch["bge_hidden"].to(DEVICE, non_blocking=True)
        bge_attention_mask = batch["bge_attention_mask"].to(DEVICE, non_blocking=True)
        gemma_hidden = batch["gemma_hidden"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(
            bge_hidden=bge_hidden,
            bge_attention_mask=bge_attention_mask,
            gemma_hidden=gemma_hidden
        )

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
# 25. EVALUATION FUNCTION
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
        bge_attention_mask = batch["bge_attention_mask"].to(DEVICE, non_blocking=True)
        gemma_hidden = batch["gemma_hidden"].to(DEVICE, non_blocking=True)
        labels = batch["labels"].to(DEVICE, non_blocking=True)

        outputs = model(
            bge_hidden=bge_hidden,
            bge_attention_mask=bge_attention_mask,
            gemma_hidden=gemma_hidden
        )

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
# 26. TRAINING LOOP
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
# 27. RESTORE BEST MODEL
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
# 28. FINAL VALIDATION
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
# 29. VALIDATION THRESHOLD SEARCH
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
# 30. FINAL TEST EVALUATION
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
# 31. CLASSIFICATION REPORT (TEST)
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
# 32. CONFUSION MATRIX
# ================================================================

log("\n" + "=" * 70)
log("CONFUSION MATRIX")
log("=" * 70)

cm = confusion_matrix(test_labels, test_predictions)

log(cm)


# ================================================================
# 32B. BOOTSTRAP CONFIDENCE INTERVALS (TEST SET, 10,000 RESAMPLES)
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
# 33. SAVE TRAINING HISTORY / THRESHOLD RESULTS / MODEL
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
            "gemma_model": GEMMA_MODEL,
            "bge_hidden_size": BGE_HIDDEN_SIZE,
            "gemma_hidden_size": GEMMA_HIDDEN_SIZE,
            "bge_projected_dim": BGE_PROJECTED_DIM,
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
# 34. FINAL SUMMARY
# ================================================================

log("\n" + "=" * 70)
log("FINAL SUMMARY")
log("=" * 70)

log("Experiment:", EXPERIMENT_NAME)
log("Dataset size:", len(train_df) + len(val_df) + len(test_df))
log("Training:", len(train_df))
log("Validation:", len(val_df))
log("Test:", len(test_df))
log("BGE dimension:", BGE_HIDDEN_SIZE)
log("BGE projected dimension:", BGE_PROJECTED_DIM)
log("Gemma dimension:", GEMMA_HIDDEN_SIZE)
log("Concatenated dimension:", BGE_PROJECTED_DIM + GEMMA_HIDDEN_SIZE)
log("Best epoch:", best_epoch)
log("Best validation Macro-F1:", f"{best_val_f1:.6f}")
log("Test Accuracy:", f"{test_accuracy:.6f}")
log("Test Macro-F1:", f"{test_f1:.6f}")
log("Test ROC-AUC:", f"{test_roc_auc:.6f}")
log("Test PR-AUC:", f"{test_pr_auc:.6f}")
log("Selected threshold:", f"{BEST_THRESHOLD:.2f}")

log("\n" + "=" * 70)
log("ABLATION 3B (BGE TOKEN CROSS-ATTN + GEMMA CONCAT, TAMIL) EXPERIMENT COMPLETE")
log("=" * 70)

log(f"\nFull run log saved to: {LOG_PATH}")

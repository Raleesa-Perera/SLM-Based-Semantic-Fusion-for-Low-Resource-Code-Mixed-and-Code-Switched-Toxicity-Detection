# ================================================================
# GEMMA-4-E2B + TOKEN-TYPE EMBEDDINGS (NO BGE MODEL, NO GATE)
# 8-WAY SOFT LANGUAGE / CHARACTER EMBEDDING
# CROSS-ATTENTION CLASSIFIER  --  ABLATION
#
# SINHALA VERSION
# WITH:
#   - 4-bit NF4 Gemma quantization
#   - English / Romanized-SINHALA split
#   - NO gating module
#   - NO BGE model forward pass (BGE TOKENIZER only)
#   - Bootstrap CIs on the test set (N_BOOTSTRAP = 10,000)
#
# ----------------------------------------------------------------
# ARCHITECTURE (this ablation)
# ----------------------------------------------------------------
#
# For every sentence:
#
#   1) BGE tokenizer splits the sentence into sub-word tokens.
#      NOTE: the BGE MODEL is never run. Only the BGE TOKENIZER
#      is used, purely to get token boundaries / word_ids so that
#      each sub-word token can be mapped back to its original word
#      and given a soft 8-way language-type distribution.
#
#   2) Each token's soft language distribution [T,8] is turned into
#      a token-wise TYPE EMBEDDING of size LANG_EMBED_DIM, via a
#      learned embedding table of shape [8, LANG_EMBED_DIM]:
#
#           token_type_embedding = language_probs @ embedding.weight
#           shape: [B, T, LANG_EMBED_DIM]
#
#   3) Gemma-4 produces one pooled sentence embedding per sentence
#      (dimension = GEMMA_HIDDEN_SIZE, precomputed once and cached
#      as float16 on CPU, exactly as before).
#
#   4) The Gemma embedding is projected down to LANG_EMBED_DIM and
#      used as the CROSS-ATTENTION QUERY:
#
#           gemma_query = Linear(GEMMA_HIDDEN_SIZE -> LANG_EMBED_DIM)
#
#   5) Cross attention:
#
#           query = gemma_query                  [B, 1, LANG_EMBED_DIM]
#           key   = token_type_embeddings        [B, T, LANG_EMBED_DIM]
#           value = token_type_embeddings        [B, T, LANG_EMBED_DIM]
#
#      This produces a WEIGHTED SUM of the token-wise type
#      embeddings (weighted by attention over the Gemma query),
#      giving one attended type embedding of size LANG_EMBED_DIM
#      per sentence. The original 1024-d BGE token embeddings are
#      NEVER computed and NEVER used anywhere in this model.
#
#   6) The attended type embedding (LANG_EMBED_DIM) is concatenated
#      with the RAW Gemma sentence embedding (GEMMA_HIDDEN_SIZE):
#
#           fused_input = concat(gemma_hidden, attended_type)
#           dim = GEMMA_HIDDEN_SIZE + LANG_EMBED_DIM
#
#   7) Fusion -> Classifier -> 2 classes.
#
#      There is NO gate in this ablation.
# ================================================================


# ================================================================
# 1. IMPORTS
# ================================================================

import os
import re
import gc
import sys
import logging
import unicodedata
import functools
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# ================================================================
# 2. PATHS
# ================================================================

# TRAIN_PATH = (
#     "/home/cse_g3/Madhuni/nlp/data/dravidian_data/DravidianCodeMix/SINHALA_offensive_full_train.csv"
# )

# VAL_PATH = (
#     "/home/cse_g3/Madhuni/nlp/data/dravidian_data/DravidianCodeMix/SINHALA_offensive_full_dev.csv"
# )

# TEST_PATH = (
#     "/home/cse_g3/Madhuni/nlp/data/dravidian_data/DravidianCodeMix/SINHALA_offensive_full_test.csv"
# )

DATA_PATH = "sentence-level-annotation.csv"

# Separate output directory so this ablation never overwrites
# the gated run's files.
OUTPUT_DIR = "list-parsing/ablation_si/5-sinhala"
TEXT_COL = "Sentence"     # <-- name of the text column in the CSV
LABEL_COL = "label"

VAL_FRAC = 0.10
TEST_FRAC = 0.10

# Only output of this script: a run log written to this folder.
LOG_DIR = os.path.join("logs", "llama-sinhala")

SEED = 42
RANDOM_SEED = 42


# ================================================================
# 3. CONFIGURATION
# ================================================================

# Only the TOKENIZER of this model is loaded (never the model).
BGE_TOKENIZER_NAME = "BAAI/bge-m3"

GEMMA_MODEL = "google/gemma-4-E2B-it"

# SEED = 42

# ---------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------

COMPUTE_DTYPE = torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    bnb_4bit_use_double_quant=True,
)

# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------

BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 0.01
PATIENCE = 3

# ---------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------

N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 42

# ---------------------------------------------------------------
# Sequence lengths
# ---------------------------------------------------------------

BGE_MAX_LENGTH = 128        # tokenizer truncation length only
GEMMA_MAX_LENGTH = 256

# ---------------------------------------------------------------
# Type embedding / attention / classifier
# ---------------------------------------------------------------

LANG_EMBED_DIM = 64

NUM_ATTENTION_HEADS = 8

ATTENTION_DROPOUT = 0.10

FUSION_DIM = 768

CLASSIFIER_HIDDEN = 256

NUM_CLASSES = 2

assert LANG_EMBED_DIM % NUM_ATTENTION_HEADS == 0, (
    "LANG_EMBED_DIM must be divisible by NUM_ATTENTION_HEADS "
    f"(got {LANG_EMBED_DIM} and {NUM_ATTENTION_HEADS})"
)


# ================================================================
# AUTOMATIC EXPERIMENT NAME
# ================================================================

EXPERIMENT_NAME = (
    f"SINHALA_langdim_{LANG_EMBED_DIM}"
    f"_nogate"
    f"_typeonly_xattn"
    f"_langsplit"
    f"_gemma4bit"
)


# ================================================================
# LOGGING
# ================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

_logger = logging.getLogger("SINHALA_experiment_nogate")


def print(*args, sep=" ", end="\n", **kwargs):
    """Drop-in print() replacement: stdout + log file."""
    message = sep.join(str(a) for a in args) + end
    _logger.info(message.rstrip("\n"))


print("\n" + "=" * 70)
print("LOGGING")
print("=" * 70)
print("Log file:", LOG_PATH)

print("\n" + "=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print("Ablation: NO GATE, NO BGE MODEL (tokenizer only)")
print("Language (type) embedding dimension:", LANG_EMBED_DIM)
print("Attention heads:", NUM_ATTENTION_HEADS)
print("Gemma:", GEMMA_MODEL)
print("Gemma quantization: 4-bit NF4")
print("Compute dtype:", COMPUTE_DTYPE)
print("BGE tokenizer (tokenizer only):", BGE_TOKENIZER_NAME)
print("Experiment name:", EXPERIMENT_NAME)


# ================================================================
# 4. DEVICE
# ================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n" + "=" * 70)
print("DEVICE")
print("=" * 70)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("GPU Memory:", round(total_memory, 2), "GB")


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
# 6. SINHALA LABEL MAP + DATASET LOADER
# ================================================================

# SINHALA_LABEL_MAP = {
#     "Not_offensive": 0,
#     "Offensive_Untargetede": 1,
#     "Offensive_Targeted_Insult_Individual": 1,
#     "Offensive_Targeted_Insult_Group": 1,
#     "Offensive_Targeted_Insult_Other": 1,
# }

label_map = {"Not offensive": 0, "Abusive": 1, "Hate-Inducing": 1}


# def load_SINHALA_dataset(path, split_name):

#     print("\n" + "=" * 70)
#     print(f"LOADING SINHALA {split_name.upper()} DATASET")
#     print("=" * 70)

#     df = pd.read_csv(
#         path,
#         sep="\t",
#         header=None,
#         on_bad_lines="skip",
#         encoding="utf-8",
#     )

#     print("\nOriginal shape:", df.shape)
#     print("\nOriginal columns:", df.columns.tolist())
#     print("\nFirst 5 rows:")
#     print(df.head())

#     df_clean = df[[0, 1]].copy()
#     df_clean.columns = ["comment", "category"]

#     df_clean = df_clean.dropna(subset=["comment", "category"]).copy()
#     df_clean["comment"] = df_clean["comment"].astype(str).str.strip()
#     df_clean["category"] = df_clean["category"].astype(str).str.strip()
#     df_clean = df_clean[df_clean["comment"] != ""].copy()

#     before_filter = len(df_clean)
#     df_filtered = df_clean[df_clean["category"] != "not-SINHALA"].copy()
#     print("\nRemoved not-SINHALA samples:", before_filter - len(df_filtered))

#     df_filtered["label"] = df_filtered["category"].map(SINHALA_LABEL_MAP)

#     unknown_categories = df_filtered[df_filtered["label"].isna()]["category"].unique()

#     if len(unknown_categories) > 0:
#         print("\nWARNING: Unknown categories found:")
#         print(unknown_categories)
#         df_filtered = df_filtered.dropna(subset=["label"]).copy()

#     df_filtered["label"] = df_filtered["label"].astype(int)
#     df_filtered = df_filtered.reset_index(drop=True)

#     print("\n" + "-" * 70)
#     print(f"SINHALA {split_name} dataset after cleaning:")
#     print("Number of samples:", len(df_filtered))
#     print("\nCategory distribution:")
#     print(df_filtered["category"].value_counts())
#     print("\nBinary label distribution:")
#     print(df_filtered["label"].value_counts().sort_index())
#     print("\nFirst 5 cleaned rows:")
#     print(df_filtered.head())

#     return df_filtered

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

# ================================================================
# 7. LOAD TRAIN / VAL / TEST
# ================================================================

# train_df = load_SINHALA_dataset(TRAIN_PATH, "train")
# val_df = load_SINHALA_dataset(VAL_PATH, "dev")
# test_df = load_SINHALA_dataset(TEST_PATH, "test")

train_df, val_df, test_df = load_and_split(_logger)

print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ================================================================
# 8. LANGUAGE CATEGORIES
# ================================================================

LANG_SINHALA = 0
LANG_ENGLISH = 1
LANG_ROMANIZED_SINHALA = 2
LANG_SINHALA_LATIN_MIXED = 3
LANG_NUMERIC = 4
LANG_EMOJI = 5
LANG_PUNCT_SYMBOL = 6
LANG_OTHER = 7

NUM_LANGUAGE_TYPES = 8

LANGUAGE_NAMES = {
    LANG_SINHALA: "SINHALA",
    LANG_ENGLISH: "ENGLISH",
    LANG_ROMANIZED_SINHALA: "ROMANIZED_SINHALA",
    LANG_SINHALA_LATIN_MIXED: "SINHALA_LATIN_MIXED",
    LANG_NUMERIC: "NUMERIC",
    LANG_EMOJI: "EMOJI",
    LANG_PUNCT_SYMBOL: "PUNCT_SYMBOL",
    LANG_OTHER: "OTHER",
}

print("\n" + "=" * 70)
print("LANGUAGE CATEGORIES")
print("=" * 70)
for idx, name in LANGUAGE_NAMES.items():
    print(f"{idx}: {name}")


# ================================================================
# 9. UNICODE PATTERNS
# ================================================================

SINHALA_PATTERN = re.compile(r"[\u0D80-\u0DFF]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

VARIATION_SELECTOR = "\uFE0F"
VARIATION_SELECTOR_TEXT = "\uFE0E"
ZERO_WIDTH_JOINER = "\u200D"
ZERO_WIDTH_NON_JOINER = "\u200C"

ATTACHING_MARKS = {
    VARIATION_SELECTOR,
    VARIATION_SELECTOR_TEXT,
    ZERO_WIDTH_JOINER,
    ZERO_WIDTH_NON_JOINER,
}


# ================================================================
# 10. EMOJI / PUNCT DETECTION
# ================================================================

EMOJI_RANGES = [
    (0x1F300, 0x1F5FF),
    (0x1F600, 0x1F64F),
    (0x1F680, 0x1F6FF),
    (0x1F700, 0x1F77F),
    (0x1F780, 0x1F7FF),
    (0x1F800, 0x1F8FF),
    (0x1F900, 0x1F9FF),
    (0x1FA00, 0x1FAFF),
    (0x2600, 0x26FF),
    (0x2700, 0x27BF),
]


def is_emoji_character(ch):
    code = ord(ch)
    for start, end in EMOJI_RANGES:
        if start <= code <= end:
            return True
    return False


def is_punctuation_or_symbol(ch):
    category = unicodedata.category(ch)
    return category.startswith("P") or category.startswith("S")


# ================================================================
# 11. ENGLISH VS ROMANIZED-SINHALA
# ================================================================

ENGLISH_SEED_WORDS = [
    "the", "be", "to", "of", "and", "a", "in",
    "that", "have", "i", "it", "for", "not",
    "on", "with", "he", "as", "you", "do",
    "at", "this", "but", "his", "by", "from",
    "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would",
    "there", "their", "what", "so", "up", "out",
    "if", "about", "who", "get", "which", "go",
    "me", "when", "make", "can", "like", "time",
    "no", "just", "him", "know", "take", "people",
    "into", "year", "your", "good", "some",
    "could", "them", "see", "other", "than",
    "then", "now", "look", "only", "come", "its",
    "over", "think", "also", "back", "after",
    "use", "two", "how", "our", "work", "first",
    "well", "way", "even", "new", "want",
    "because", "any", "these", "give", "day",
    "most", "us", "is", "are", "was", "were",
    "been", "being", "am", "hello", "hi", "hey",
    "please", "thank", "thanks", "sorry", "yes",
    "okay", "ok", "love", "hate", "video",
    "channel", "subscribe", "comment", "like",
    "share", "watch", "movie", "song", "music",
    "actor", "actress", "hero", "fan", "fans",
    "beautiful", "nice", "great", "awesome",
    "amazing", "bad", "worst", "stupid",
    "idiot", "fool", "shut", "stop", "cant",
    "cannot", "wont", "isnt", "super",
    "excellent", "fantastic", "wonderful",
    "brilliant", "content", "quality", "editing",
    "camera", "story", "script", "director",
    "acting", "performance", "trailer", "release",
    "review", "rating", "box", "office", "hit",
    "flop", "waste", "money", "watching",
]

ROMANIZED_SINHALA_SEED_WORDS = [
    "ayubowan", "kohomada", "kese", "keseda",
    "hari", "harima", "harida", "elakiri",
    "puluwan", "puluwannam", "baha", "bae",
    "one", "epa", "epaa", "yanna", "enna",
    "kiyanna", "kiyapan", "kiyala", "kiyalaa",
    "mokakda", "mokada", "monawada", "monada",
    "oyata", "oyage", "oyaa", "oyaala", "mata",
    "apita", "api", "mama", "kauda", "kawda",
    "adarei", "adare", "sanda", "sathutui",
    "sthuthi", "sthuti", "isthuthi", "bohoma",
    "aiyo", "aney", "chuti", "lassana",
    "lassanai", "hodai", "hondai", "hondata",
    "hondatama", "hondama", "hondak", "narakai",
    "narakak", "modaya", "modayo", "pissu",
    "pissek", "kaale", "machan", "malli",
    "akki", "aiya", "nangi", "amma", "thaththa",
    "seeya", "hamuwenna", "yaluwa", "yaluwo",
    "sellam", "sellan", "sinduwa", "sindu",
    "paata", "wenawa", "wenna", "karanna",
    "karala", "karala thiyenawa", "danne",
    "dannawa", "danne na", "puluwannata",
    "niyamai", "niyama", "supiri", "supiriyak",
    "seri", "hondin", "waradi", "waradak",
    "kadala", "gahala", "gahanna", "welawa",
    "welaawa", "raata", "davasa", "irida",
    "sathiya", "masaya", "adha", "heta", "iiye",
    "wathura", "kaama", "kanna", "kannako",
    "bonna", "bonawada", "thamai", "namuth",
    "eth", "saha", "godak", "godakma", "tikak",
    "tika", "wadi", "loku", "podi", "maru",
    "marui", "sik", "issara", "issellenma",
    "dan", "danata", "dannako", "oka", "meka",
    "eka", "meya", "eeya", "eyaa", "eyala",
    "umbala", "thamuse", "monaawa", "kohedha",
    "kohoma", "aththa", "aththatama", "boru",
    "boruwa", "sathya", "hitha", "hithanawa",
    "hithuwa", "kiyuwoth", "innawa", "indala",
    "yanawa", "gියා", "hamba", "hambenna",
    "denna", "denawa", "genna", "gihin",
    "wisthara", "wenas", "wenaskam", "star",
    "hero", "heroine", "acting", "director",
    "comedy", "action", "climax", "adui",
]


def _char_trigrams(word):
    padded = f"^^{word.lower()}$$"
    return [padded[i:i + 3] for i in range(len(padded) - 2)]


def _build_trigram_model(words):
    counts = {}
    total = 0
    for word in words:
        for tg in _char_trigrams(word):
            counts[tg] = counts.get(tg, 0) + 1
            total += 1
    total = max(total, 1)
    return {tg: count / total for tg, count in counts.items()}


_ENGLISH_TRIGRAM_MODEL = _build_trigram_model(ENGLISH_SEED_WORDS)
_ROMANIZED_SINHALA_TRIGRAM_MODEL = _build_trigram_model(ROMANIZED_SINHALA_SEED_WORDS)
_TRIGRAM_FLOOR = 1e-6


@functools.lru_cache(maxsize=100_000)
def romanized_SINHALA_score(word):

    word = word.lower().strip()
    if not word:
        return 0.5

    trigrams = _char_trigrams(word)
    if not trigrams:
        return 0.5

    english_ll = 0.0
    romanized_ll = 0.0

    for tg in trigrams:
        english_ll += np.log(_ENGLISH_TRIGRAM_MODEL.get(tg, _TRIGRAM_FLOOR))
        romanized_ll += np.log(_ROMANIZED_SINHALA_TRIGRAM_MODEL.get(tg, _TRIGRAM_FLOOR))

    log_likelihood_ratio = (romanized_ll - english_ll) / len(trigrams)

    return float(1.0 / (1.0 + np.exp(-log_likelihood_ratio)))


# ================================================================
# 12. SOFT 8-WAY LANGUAGE DISTRIBUTION
# ================================================================

MIXING_TEMPERATURE = 1.0


def _classify_char(ch):
    if SINHALA_PATTERN.match(ch):
        return "sinhala"
    if LATIN_PATTERN.match(ch):
        return "latin"
    if ch.isnumeric():
        return "numeric"
    if is_emoji_character(ch):
        return "emoji"
    if is_punctuation_or_symbol(ch):
        return "punct_symbol"
    if ch.isspace():
        return "space"
    return "other"


def _build_char_labels(token):
    labels = []
    for ch in token:
        category = unicodedata.category(ch)
        is_combining_mark = category.startswith("M")
        if ch in ATTACHING_MARKS or is_combining_mark:
            if labels:
                continue
            labels.append("other")
            continue
        labels.append(_classify_char(ch))
    return labels


def _apply_digit_in_word_heuristic(labels):

    if len(labels) < 2:
        return labels

    latin_count = labels.count("latin")
    numeric_count = labels.count("numeric")

    if latin_count == 0 or numeric_count == 0:
        return labels
    if numeric_count > latin_count:
        return labels

    new_labels = list(labels)
    for i, label in enumerate(labels):
        if label != "numeric":
            continue
        has_latin_before = any(l == "latin" for l in labels[:i])
        has_latin_after = any(l == "latin" for l in labels[i + 1:])
        if has_latin_before and has_latin_after:
            new_labels[i] = "latin"
    return new_labels


def _other_only():
    probs = np.zeros(NUM_LANGUAGE_TYPES, dtype=np.float32)
    probs[LANG_OTHER] = 1.0
    return probs


@functools.lru_cache(maxsize=200_000)
def _get_soft_language_distribution_cached(token, mixing_temperature):

    if not token:
        return _other_only()

    labels = _build_char_labels(token)
    labels = _apply_digit_in_word_heuristic(labels)

    SINHALA_count = labels.count("sinhala")
    latin_count = labels.count("latin")
    numeric_count = labels.count("numeric")
    emoji_count = labels.count("emoji")
    punctuation_symbol_count = labels.count("punct_symbol")
    other_count = labels.count("other")

    total = (
        SINHALA_count + latin_count + numeric_count
        + emoji_count + punctuation_symbol_count + other_count
    )

    if total == 0:
        return _other_only()

    probs = np.zeros(NUM_LANGUAGE_TYPES, dtype=np.float32)

    script_total = SINHALA_count + latin_count

    if script_total > 0:

        s = SINHALA_count / script_total
        l = latin_count / script_total

        t = max(mixing_temperature, 1e-3)
        exponent = 2.0 / t

        SINHALA_prob = s ** exponent
        latin_prob = l ** exponent
        mixed_prob = max(1.0 - SINHALA_prob - latin_prob, 0.0)

        norm = SINHALA_prob + latin_prob + mixed_prob
        if norm > 0:
            SINHALA_prob /= norm
            latin_prob /= norm
            mixed_prob /= norm

        script_fraction = script_total / total

        probs[LANG_SINHALA] += script_fraction * SINHALA_prob
        probs[LANG_SINHALA_LATIN_MIXED] += script_fraction * mixed_prob

        if latin_prob > 0:
            p_romanized = romanized_SINHALA_score(token)
            probs[LANG_ENGLISH] += script_fraction * latin_prob * (1.0 - p_romanized)
            probs[LANG_ROMANIZED_SINHALA] += script_fraction * latin_prob * p_romanized

    probs[LANG_NUMERIC] += numeric_count / total
    probs[LANG_EMOJI] += emoji_count / total
    probs[LANG_PUNCT_SYMBOL] += punctuation_symbol_count / total
    probs[LANG_OTHER] += other_count / total

    probability_sum = probs.sum()
    if probability_sum <= 0:
        probs[LANG_OTHER] = 1.0
    else:
        probs /= probability_sum

    return probs.astype(np.float32)


def get_soft_language_distribution(token, mixing_temperature=MIXING_TEMPERATURE):

    token = str(token).replace("▁", "").strip()
    token = unicodedata.normalize("NFC", token)

    if not token:
        return _other_only()

    return _get_soft_language_distribution_cached(
        token, float(mixing_temperature)
    ).copy()


# ================================================================
# 13. TEST LANGUAGE CATEGORIES
# ================================================================

print("\n" + "=" * 70)
print("TESTING LANGUAGE CATEGORIES")
print("=" * 70)

test_tokens = [
    "සිංහල",
    "ආයුබෝවන්",
    "hello",
    "kohomada",
    "sthuthi",
    "harima",
    "machan",
    "beautiful",
    "thank",
    "සිංහලhello",
    "12345",
    "😂",
    "❤️",
    "!!!",
    "@@@",
    "hello123",
    "h3llo",
    "සිංහල123",
    "සිංහල😂",
]

for token in test_tokens:
    probs = get_soft_language_distribution(token)
    print(f"\nToken: {token}")
    for idx, probability in enumerate(probs):
        if probability > 0.001:
            print(f"  {LANGUAGE_NAMES[idx]:25s}: {probability:.4f}")


# ================================================================
# 14. LOAD BGE TOKENIZER ONLY (NO BGE MODEL)
# ================================================================

print("\n" + "=" * 70)
print("LOADING BGE-M3 TOKENIZER (TOKENIZER ONLY - MODEL NOT LOADED)")
print("=" * 70)

bge_tokenizer = AutoTokenizer.from_pretrained(BGE_TOKENIZER_NAME)

if not bge_tokenizer.is_fast:
    raise RuntimeError(
        "A fast tokenizer is required for word_ids(). "
        "Install `tokenizers` / use a fast tokenizer."
    )

print("BGE tokenizer loaded (fast):", bge_tokenizer.is_fast)
print("BGE model forward pass: NEVER RUN in this ablation")


# ================================================================
# 15. LOAD GEMMA-4-E2B WITH 4-BIT QUANTIZATION
# ================================================================

print("\n" + "=" * 70)
print("LOADING GEMMA-4-E2B")
print("=" * 70)
print("Quantization: 4-bit NF4")
print("Compute dtype:", COMPUTE_DTYPE)
print("Double quantization: enabled")

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(GEMMA_MODEL)

gemma_tokenizer = processor.tokenizer

if gemma_tokenizer.pad_token is None:
    gemma_tokenizer.pad_token = gemma_tokenizer.eos_token

print("\nLoading Gemma 4 E2B...")

gemma_model = AutoModelForMultimodalLM.from_pretrained(
    GEMMA_MODEL,
    quantization_config=bnb_config,
    device_map={"": 0},
    dtype=COMPUTE_DTYPE,
    low_cpu_mem_usage=True,
)

gemma_model.eval()

for parameter in gemma_model.parameters():
    parameter.requires_grad = False

gemma_backbone = gemma_model.model

print("Gemma backbone type:", type(gemma_backbone).__name__)

# ---------------------------------------------------------------
# Hidden size
# ---------------------------------------------------------------

GEMMA_HIDDEN_SIZE = getattr(gemma_backbone.config, "hidden_size", None)

if GEMMA_HIDDEN_SIZE is None:
    text_config = getattr(gemma_model.config, "text_config", None)
    if text_config is not None:
        GEMMA_HIDDEN_SIZE = getattr(text_config, "hidden_size", None)

if GEMMA_HIDDEN_SIZE is None:

    print("Gemma hidden size not directly available in config.")
    print("Inferring hidden size...")

    with torch.no_grad():

        dummy_inputs = gemma_tokenizer(
            "hello", return_tensors="pt", truncation=True, max_length=8,
        )
        dummy_inputs = {k: v.to(DEVICE) for k, v in dummy_inputs.items()}

        dummy_outputs = gemma_backbone(
            input_ids=dummy_inputs["input_ids"],
            attention_mask=dummy_inputs["attention_mask"],
        )

        GEMMA_HIDDEN_SIZE = dummy_outputs.last_hidden_state.shape[-1]

        del dummy_inputs, dummy_outputs

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

print("Gemma hidden size:", GEMMA_HIDDEN_SIZE)


# ================================================================
# 16. MEAN POOLING
# ================================================================

@torch.no_grad()
def mean_pool_hidden_states(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1)
    return summed / counts


# ================================================================
# 17. GEMMA PROMPT
# ================================================================

def create_gemma_prompt(text):
    messages = [{"role": "user", "content": text}]
    return gemma_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
    )


# ================================================================
# 18. PRECOMPUTE GEMMA REPRESENTATIONS
# ================================================================

@torch.no_grad()
def precompute_gemma_embeddings(texts, batch_size=1):

    print("\nPrecomputing quantized Gemma representations...")

    prompts = [create_gemma_prompt(text) for text in texts]

    embeddings = []
    total = len(prompts)

    for start in range(0, total, batch_size):

        end = min(start + batch_size, total)

        inputs = gemma_tokenizer(
            prompts[start:end],
            padding=True,
            truncation=True,
            max_length=GEMMA_MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        outputs = gemma_backbone(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        pooled = mean_pool_hidden_states(
            outputs.last_hidden_state, inputs["attention_mask"],
        )

        # Cache as float16 on CPU to save RAM.
        embeddings.append(pooled.detach().cpu().half())

        del inputs, outputs, pooled

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        if start == 0 or end == total or end % 100 == 0:
            print(f"  {end}/{total}")

    result = torch.cat(embeddings, dim=0)

    del embeddings, prompts
    gc.collect()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    print("Gemma cache shape:", tuple(result.shape))

    return result


# ================================================================
# 19. PRECOMPUTE GEMMA FEATURES
# ================================================================

print("\n" + "=" * 70)
print("PRECOMPUTING GEMMA FEATURES")
print("=" * 70)

train_gemma = precompute_gemma_embeddings(train_df["Sentence"].tolist(), batch_size=1)
val_gemma = precompute_gemma_embeddings(val_df["Sentence"].tolist(), batch_size=1)
test_gemma = precompute_gemma_embeddings(test_df["Sentence"].tolist(), batch_size=1)


# ================================================================
# 20. RELEASE GEMMA
# ================================================================

print("\n" + "=" * 70)
print("RELEASING GEMMA")
print("=" * 70)

del gemma_backbone, gemma_model, gemma_tokenizer, processor

gc.collect()

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

print("Quantized Gemma released from GPU.")


# ================================================================
# 21. DATASET
# ================================================================

class HateSpeechDataset(Dataset):

    def __init__(self, dataframe, gemma_embeddings):
        self.texts = dataframe["Sentence"].tolist()
        self.labels = dataframe["label"].tolist()
        self.gemma_embeddings = gemma_embeddings

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "label": self.labels[idx],
            "gemma_hidden": self.gemma_embeddings[idx],
        }


train_dataset = HateSpeechDataset(train_df, train_gemma)
val_dataset = HateSpeechDataset(val_df, val_gemma)
test_dataset = HateSpeechDataset(test_df, test_gemma)


# ================================================================
# 22. COLLATE FUNCTION
# ================================================================
# The BGE tokenizer is used ONLY to obtain sub-word boundaries and
# word_ids. input_ids are NOT returned / NOT used by the model.
# Special tokens (<s>, </s>) get a one-hot OTHER distribution and
# remain attendable (attention_mask = 1); padding is masked out.

def collate_fn(batch):

    texts = [item["text"] for item in batch]

    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

    gemma_hidden = torch.stack([item["gemma_hidden"] for item in batch])

    word_lists = [text.split() for text in texts]
    word_lists = [words if len(words) > 0 else [""] for words in word_lists]

    encoding = bge_tokenizer(
        word_lists,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        max_length=BGE_MAX_LENGTH,
        return_tensors="pt",
    )

    language_probs_batch = []

    for batch_idx in range(len(batch)):

        word_ids = encoding.word_ids(batch_index=batch_idx)

        token_probabilities = []

        for word_id in word_ids:

            if word_id is None:
                probs = _other_only()
            else:
                probs = get_soft_language_distribution(
                    word_lists[batch_idx][word_id]
                )

            token_probabilities.append(probs)

        language_probs_batch.append(
            torch.tensor(np.stack(token_probabilities, axis=0), dtype=torch.float32)
        )

    language_probs = torch.stack(language_probs_batch, dim=0)

    return {
        "attention_mask": encoding["attention_mask"],
        "language_probs": language_probs,
        "gemma_hidden": gemma_hidden,
        "labels": labels,
        "texts": texts,
    }


# ================================================================
# 23. DATALOADERS
# ================================================================

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=True, collate_fn=collate_fn,
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=True, collate_fn=collate_fn,
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=True, collate_fn=collate_fn,
)


# ================================================================
# 24. TEST DATALOADER
# ================================================================

print("\n" + "=" * 70)
print("TESTING DATALOADER")
print("=" * 70)

sample_batch = next(iter(train_loader))

print("Attention mask:", sample_batch["attention_mask"].shape)
print("Language probabilities:", sample_batch["language_probs"].shape)
print("Gemma hidden:", sample_batch["gemma_hidden"].shape)
print("Labels:", sample_batch["labels"].shape)
print("Language probability sums:", sample_batch["language_probs"].sum(dim=-1)[0])


# ================================================================
# 25. MODEL  (NO GATE, NO BGE HIDDEN STATES)
# ================================================================

class GemmaTypeEmbeddingCrossAttentionClassifier(nn.Module):
    """
    query = Linear(gemma_hidden)                      [B, 1, D_type]
    key   = value = language_probs @ E_type           [B, T, D_type]
    attended_type = MHA(query, key, value)            [B, D_type]
    fused = concat(gemma_hidden, attended_type)       [B, G + D_type]
    logits = classifier(fusion(fused))                [B, 2]
    """

    def __init__(
        self,
        gemma_dim,
        num_language_types=8,
        language_embedding_dim=64,
        num_heads=8,
        attention_dropout=0.10,
        fusion_dim=768,
        classifier_hidden=256,
        num_classes=2,
    ):

        super().__init__()

        # [8, LANG_EMBED_DIM] learned type-embedding table
        self.language_embedding = nn.Embedding(
            num_language_types, language_embedding_dim
        )

        # Gemma -> LANG_EMBED_DIM query
        self.gemma_query_projection = nn.Linear(
            gemma_dim, language_embedding_dim
        )

        # Cross attention over token-type embeddings
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=language_embedding_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=attention_dropout,
        )

        # Fusion: [gemma_hidden ; attended_type]
        self.fusion = nn.Sequential(
            nn.Linear(gemma_dim + language_embedding_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, classifier_hidden),
            nn.LayerNorm(classifier_hidden),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(classifier_hidden, num_classes),
        )

    def forward(self, attention_mask, language_probs, gemma_hidden):

        language_probs = language_probs.float()
        gemma_hidden = gemma_hidden.float()

        # (2) token-wise type embeddings: [B, T, D_type]
        token_type_embeddings = torch.matmul(
            language_probs, self.language_embedding.weight
        )

        # (4) Gemma query: [B, 1, D_type]
        gemma_query = self.gemma_query_projection(gemma_hidden).unsqueeze(1)

        # (5) cross attention (padding masked out)
        key_padding_mask = attention_mask == 0

        attended_type, attention_weights = self.cross_attention(
            query=gemma_query,
            key=token_type_embeddings,
            value=token_type_embeddings,
            key_padding_mask=key_padding_mask,
        )

        attended_type = attended_type.squeeze(1)          # [B, D_type]

        # (6) concat with RAW Gemma embedding
        fused = torch.cat([gemma_hidden, attended_type], dim=-1)

        # (7) fusion -> classifier
        fused = self.fusion(fused)
        logits = self.classifier(fused)

        return {
            "logits": logits,
            "attention_weights": attention_weights,       # [B, 1, T]
        }


# ================================================================
# 26. CREATE MODEL
# ================================================================

print("\n" + "=" * 70)
print("CREATING MODEL")
print("=" * 70)

model = GemmaTypeEmbeddingCrossAttentionClassifier(
    gemma_dim=GEMMA_HIDDEN_SIZE,
    num_language_types=NUM_LANGUAGE_TYPES,
    language_embedding_dim=LANG_EMBED_DIM,
    num_heads=NUM_ATTENTION_HEADS,
    attention_dropout=ATTENTION_DROPOUT,
    fusion_dim=FUSION_DIM,
    classifier_hidden=CLASSIFIER_HIDDEN,
    num_classes=NUM_CLASSES,
)

model.to(DEVICE)

print(model)


# ================================================================
# 27. PARAMETER COUNT
# ================================================================

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("Total parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")


# ================================================================
# 28. CLASS WEIGHTS
# ================================================================

train_labels = train_df["label"].values

class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)

print("\n" + "=" * 70)
print("CLASS COUNTS")
print("=" * 70)

for i, count in enumerate(class_counts):
    print(f"Class {i}: {count}")

class_weights = len(train_labels) / (NUM_CLASSES * class_counts)

class_weights_tensor = torch.tensor(
    class_weights, dtype=torch.float32, device=DEVICE,
)

print("\nClass weights:", class_weights_tensor)


# ================================================================
# 29. LOSS / OPTIMIZER / SCHEDULER
# ================================================================

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=1, min_lr=1e-6,
)


# ================================================================
# 30. BATCH -> DEVICE HELPER
# ================================================================

def move_batch(batch):
    return (
        batch["attention_mask"].to(DEVICE, non_blocking=True),
        batch["language_probs"].to(DEVICE, non_blocking=True),
        batch["gemma_hidden"].to(DEVICE, non_blocking=True),
        batch["labels"].to(DEVICE, non_blocking=True),
    )


# ================================================================
# 31. TRAINING FUNCTION
# ================================================================

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    for batch_idx, batch in enumerate(loader):

        attention_mask, language_probs, gemma_hidden, labels = move_batch(batch)

        outputs = model(
            attention_mask=attention_mask,
            language_probs=language_probs,
            gemma_hidden=gemma_hidden,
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
            print(
                f"  Batch {batch_idx + 1}/{len(loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    avg_loss = running_loss / len(loader)
    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average="macro", zero_division=0,
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ================================================================
# 32. EVALUATION FUNCTION
# ================================================================

@torch.no_grad()
def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    for batch in loader:

        attention_mask, language_probs, gemma_hidden, labels = move_batch(batch)

        outputs = model(
            attention_mask=attention_mask,
            language_probs=language_probs,
            gemma_hidden=gemma_hidden,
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
        all_labels, all_predictions, average="macro", zero_division=0,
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
        "probabilities": np.array(all_probabilities),
    }


# ================================================================
# 33. BOOTSTRAP CLASSIFICATION REPORT
# ================================================================

_CLS_METRIC_KEYS = [
    "precision_0", "recall_0", "f1_0", "support_0",
    "precision_1", "recall_1", "f1_1", "support_1",
    "accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
]


def _classification_report_row(y_true, y_pred):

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


def bootstrap_classification_report(
    y_true, y_pred, y_score=None, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n = len(y_true)
    assert n == len(y_pred), "y_true and y_pred must be the same length"

    use_scores = y_score is not None
    if use_scores:
        y_score = np.asarray(y_score)
        assert n == len(y_score), "y_true and y_score must be the same length"

    keys = list(_CLS_METRIC_KEYS)
    if use_scores:
        keys += ["roc_auc", "pr_auc"]

    rng = np.random.default_rng(seed)
    dists = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

    for i in range(n_boot):

        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]

        row = _classification_report_row(yt, yp)
        for k in _CLS_METRIC_KEYS:
            dists[k][i] = row[k]

        if use_scores:
            ys = y_score[idx]
            try:
                dists["roc_auc"][i] = roc_auc_score(yt, ys)
            except ValueError:
                dists["roc_auc"][i] = np.nan
            try:
                dists["pr_auc"][i] = average_precision_score(yt, ys)
            except ValueError:
                dists["pr_auc"][i] = np.nan

    point = _classification_report_row(y_true, y_pred)

    if use_scores:
        try:
            point["roc_auc"] = roc_auc_score(y_true, y_score)
        except ValueError:
            point["roc_auc"] = float("nan")
        try:
            point["pr_auc"] = average_precision_score(y_true, y_score)
        except ValueError:
            point["pr_auc"] = float("nan")

    return {
        "point": point,
        "dists": dists,
        "mean": {k: float(np.nanmean(dists[k])) for k in keys},
        "std": {k: float(np.nanstd(dists[k], ddof=1)) for k in keys},
        "ci_lo": {k: float(np.nanpercentile(dists[k], 2.5)) for k in keys},
        "ci_hi": {k: float(np.nanpercentile(dists[k], 97.5)) for k in keys},
    }


def format_bootstrap_classification_report(boot_result, n_boot=N_BOOTSTRAP, digits=5):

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

    lines = [
        f"Bootstrap resamples: N = {n_boot}",
        "Each cell = point_estimate_on_full_test_set  "
        "(bootstrap_mean +/- bootstrap_std)  [95% percentile CI]",
        "-" * 100,
    ]

    for row_name, cls in [("Not offensive", 0), ("Offensive", 1)]:
        lines.append(f"{row_name}")
        lines.append(f"  {'precision':<12}{fmt(f'precision_{cls}')}")
        lines.append(f"  {'recall':<12}{fmt(f'recall_{cls}')}")
        lines.append(f"  {'f1-score':<12}{fmt(f'f1_{cls}')}")
        lines.append(f"  {'support':<12}{fmt(f'support_{cls}')}")

    lines.append("")
    lines.append(f"{'accuracy':<14}{fmt('accuracy')}")

    for row_name, prefix in [("macro avg", "macro"), ("weighted avg", "weighted")]:
        lines.append(f"{row_name}")
        lines.append(f"  {'precision':<12}{fmt(f'{prefix}_precision')}")
        lines.append(f"  {'recall':<12}{fmt(f'{prefix}_recall')}")
        lines.append(f"  {'f1-score':<12}{fmt(f'{prefix}_f1')}")

    if "roc_auc" in point:
        lines.append("")
        lines.append(f"{'ROC-AUC':<14}{fmt('roc_auc')}")
        lines.append(f"{'PR-AUC':<14}{fmt('pr_auc')}")

    return "\n".join(lines)


# ================================================================
# 34. TRAINING LOOP
# ================================================================

print("\n" + "=" * 70)
print("START TRAINING")
print("=" * 70)
print(f"LANGUAGE (TYPE) EMBEDDING DIMENSION = {LANG_EMBED_DIM}")
print("GATING = NONE (removed)")
print("BGE MODEL = NOT USED (tokenizer only)")
print(f"NUM LANGUAGE TYPES = {NUM_LANGUAGE_TYPES}")
print("GEMMA QUANTIZATION = 4-bit NF4")

best_val_f1 = -float("inf")
best_epoch = 0
patience_counter = 0
history = []
best_model_state = None

for epoch in range(1, EPOCHS + 1):

    print("\n" + "=" * 70)
    print(f"EPOCH {epoch}/{EPOCHS}")
    print("=" * 70)

    train_metrics = train_one_epoch(model, train_loader, optimizer, criterion)
    val_metrics = evaluate(model, val_loader, criterion)

    scheduler.step(val_metrics["f1"])
    current_lr = optimizer.param_groups[0]["lr"]

    print("\nTRAIN")
    print(f"Loss      : {train_metrics['loss']:.6f}")
    print(f"Accuracy  : {train_metrics['accuracy']:.6f}")
    print(f"Precision : {train_metrics['precision']:.6f}")
    print(f"Recall    : {train_metrics['recall']:.6f}")
    print(f"Macro F1  : {train_metrics['f1']:.6f}")

    print("\nVALIDATION")
    print(f"Loss      : {val_metrics['loss']:.6f}")
    print(f"Accuracy  : {val_metrics['accuracy']:.6f}")
    print(f"Precision : {val_metrics['precision']:.6f}")
    print(f"Recall    : {val_metrics['recall']:.6f}")
    print(f"Macro F1  : {val_metrics['f1']:.6f}")
    print(f"ROC-AUC   : {val_metrics['roc_auc']:.6f}")
    print(f"PR-AUC    : {val_metrics['pr_auc']:.6f}")
    print(f"LR        : {current_lr:.8f}")

    history.append({
        "experiment": EXPERIMENT_NAME,
        "language_embedding_dim": LANG_EMBED_DIM,
        "gating_mode": "none_removed",
        "bge_model_used": False,
        "num_language_types": NUM_LANGUAGE_TYPES,
        "gemma_quantization": "4bit_nf4",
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
        "lr": current_lr,
    })

    if val_metrics["f1"] > best_val_f1:

        best_val_f1 = val_metrics["f1"]
        best_epoch = epoch
        patience_counter = 0

        best_model_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

        print("\n*** NEW BEST MODEL ***")
        print(f"Best validation Macro-F1: {best_val_f1:.6f}")

    else:

        patience_counter += 1
        print(f"\nNo improvement. Patience: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("\nEarly stopping.")
            break


# ================================================================
# 35. RESTORE BEST MODEL
# ================================================================

print("\n" + "=" * 70)
print("RESTORING BEST MODEL")
print("=" * 70)

if best_model_state is not None:
    model.load_state_dict(best_model_state)

model.to(DEVICE)

print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", f"{best_val_f1:.6f}")


# ================================================================
# 36. FINAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION EVALUATION")
print("=" * 70)

val_results = evaluate(model, val_loader, criterion)

print(f"Accuracy  : {val_results['accuracy']:.6f}")
print(f"Precision : {val_results['precision']:.6f}")
print(f"Recall    : {val_results['recall']:.6f}")
print(f"Macro F1  : {val_results['f1']:.6f}")
print(f"ROC-AUC   : {val_results['roc_auc']:.6f}")
print(f"PR-AUC    : {val_results['pr_auc']:.6f}")


# ================================================================
# 37. VALIDATION THRESHOLD SEARCH
# ================================================================

val_labels = val_results["labels"]
val_probabilities = val_results["probabilities"]

thresholds = np.arange(0.01, 0.51, 0.01)

threshold_results = []

for threshold in thresholds:

    predictions = (val_probabilities >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        val_labels, predictions, average="macro", zero_division=0,
    )

    accuracy = accuracy_score(val_labels, predictions)

    threshold_results.append({
        "experiment": EXPERIMENT_NAME,
        "language_embedding_dim": LANG_EMBED_DIM,
        "gating_mode": "none_removed",
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

threshold_df = pd.DataFrame(threshold_results)

best_threshold_row = threshold_df.loc[threshold_df["f1"].idxmax()]

BEST_THRESHOLD = float(best_threshold_row["threshold"])

print("\n" + "=" * 70)
print("VALIDATION THRESHOLD SEARCH")
print("=" * 70)
print(threshold_df.sort_values("f1", ascending=False).head(10))
print("\nBest threshold:", BEST_THRESHOLD)
print("Best validation Macro-F1:", f"{best_threshold_row['f1']:.6f}")


# ================================================================
# 38. FINAL TEST EVALUATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_results = evaluate(model, test_loader, criterion)

test_labels = test_results["labels"]
test_probabilities = test_results["probabilities"]

test_predictions = (test_probabilities >= BEST_THRESHOLD).astype(int)

test_accuracy = accuracy_score(test_labels, test_predictions)

test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
    test_labels, test_predictions, average="macro", zero_division=0,
)

try:
    test_roc_auc = roc_auc_score(test_labels, test_probabilities)
except ValueError:
    test_roc_auc = float("nan")

try:
    test_pr_auc = average_precision_score(test_labels, test_probabilities)
except ValueError:
    test_pr_auc = float("nan")

print(f"Accuracy  : {test_accuracy:.6f}")
print(f"Precision : {test_precision:.6f}")
print(f"Recall    : {test_recall:.6f}")
print(f"Macro F1  : {test_f1:.6f}")
print(f"ROC-AUC   : {test_roc_auc:.6f}")
print(f"PR-AUC    : {test_pr_auc:.6f}")
print(f"Threshold : {BEST_THRESHOLD:.2f}")


# ================================================================
# 39. CLASSIFICATION REPORT / CONFUSION MATRIX
# ================================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        test_labels,
        test_predictions,
        target_names=["Not offensive", "Offensive"],
        digits=6,
        zero_division=0,
    )
)

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(confusion_matrix(test_labels, test_predictions))


# ================================================================
# 40. BOOTSTRAP CONFIDENCE INTERVALS ON TEST SET
# ================================================================

print("\n" + "=" * 70)
print(f"BOOTSTRAP RESAMPLING ON TEST SET (N = {N_BOOTSTRAP})")
print("=" * 70)

test_boot_result = bootstrap_classification_report(
    test_labels,
    test_predictions,
    y_score=test_probabilities,
    n_boot=N_BOOTSTRAP,
    seed=BOOTSTRAP_SEED,
)

print("\nBootstrap classification report (point | mean +/- std | 95% CI), 5 digits:")
print(format_bootstrap_classification_report(test_boot_result, n_boot=N_BOOTSTRAP, digits=5))

print("\n" + "-" * 70)
print("Bootstrap metrics, one per line (point | mean +/- std | 95% CI), 5 digits:")

_boot_label_map = {
    "precision_0": "Not offensive precision",
    "recall_0": "Not offensive recall",
    "f1_0": "Not offensive f1-score",
    "support_0": "Not offensive support",
    "precision_1": "Offensive precision",
    "recall_1": "Offensive recall",
    "f1_1": "Offensive f1-score",
    "support_1": "Offensive support",
    "accuracy": "Accuracy",
    "macro_precision": "Macro avg precision",
    "macro_recall": "Macro avg recall",
    "macro_f1": "Macro avg f1-score",
    "weighted_precision": "Weighted avg precision",
    "weighted_recall": "Weighted avg recall",
    "weighted_f1": "Weighted avg f1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}

boot_rows = []

for _key, _label in _boot_label_map.items():

    if _key not in test_boot_result["point"]:
        continue

    _pt = test_boot_result["point"][_key]
    _mn = test_boot_result["mean"][_key]
    _sd = test_boot_result["std"][_key]
    _lo = test_boot_result["ci_lo"][_key]
    _hi = test_boot_result["ci_hi"][_key]

    print(
        f"{_label:<26}: point={_pt:.5f} | "
        f"mean +/- std = {_mn:.5f} +/- {_sd:.5f} | "
        f"95% CI = [{_lo:.5f}, {_hi:.5f}]"
    )

    boot_rows.append({
        "metric": _label, "point": _pt, "mean": _mn,
        "std": _sd, "ci_lo": _lo, "ci_hi": _hi,
    })


# ================================================================
# 41. SAVE HISTORY / THRESHOLDS / BOOTSTRAP / MODEL
# ================================================================

history_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_training_history.csv")
pd.DataFrame(history).to_csv(history_path, index=False)
print("\nTraining history saved:", history_path)

threshold_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_threshold_results.csv")
threshold_df.to_csv(threshold_path, index=False)
print("Threshold results saved:", threshold_path)

bootstrap_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}_bootstrap_test.csv")
pd.DataFrame(boot_rows).to_csv(bootstrap_path, index=False)
print("Bootstrap results saved:", bootstrap_path)

model_path = os.path.join(OUTPUT_DIR, f"{EXPERIMENT_NAME}.pt")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_threshold": BEST_THRESHOLD,
        "language_categories": LANGUAGE_NAMES,
        "config": {
            "experiment_name": EXPERIMENT_NAME,
            "ablation": "no_gate__no_bge_model__type_embedding_only_xattn",
            "bge_tokenizer": BGE_TOKENIZER_NAME,
            "bge_model_used": False,
            "gemma_model": GEMMA_MODEL,
            "gemma_quantization": "4bit",
            "gemma_quant_type": "nf4",
            "gemma_double_quant": True,
            "gemma_compute_dtype": str(COMPUTE_DTYPE),
            "gemma_hidden_size": GEMMA_HIDDEN_SIZE,
            "language_embedding_dim": LANG_EMBED_DIM,
            "num_language_types": NUM_LANGUAGE_TYPES,
            "num_attention_heads": NUM_ATTENTION_HEADS,
            "attention_dropout": ATTENTION_DROPOUT,
            "fusion_dim": FUSION_DIM,
            "classifier_hidden": CLASSIFIER_HIDDEN,
            "num_classes": NUM_CLASSES,
            "gating_mode": "none_removed",
        },
    },
    model_path,
)

print("\nModel saved:", model_path)


# ================================================================
# 42. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print("Experiment:", EXPERIMENT_NAME)
print("Ablation: no gate, no BGE model (tokenizer only), type-only cross-attention")
print("Language (type) embedding dimension:", LANG_EMBED_DIM)
print("Num language types:", NUM_LANGUAGE_TYPES)
print("Gemma quantization:", "4-bit NF4")
print("Gemma compute dtype:", COMPUTE_DTYPE)
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))
print("Gemma dimension:", GEMMA_HIDDEN_SIZE)
print("Fusion input dimension:", GEMMA_HIDDEN_SIZE + LANG_EMBED_DIM)
print("Trainable parameters:", f"{trainable_params:,}")
print("Best epoch:", best_epoch)
print("Best validation Macro-F1:", f"{best_val_f1:.6f}")
print("Test Accuracy:", f"{test_accuracy:.6f}")
print("Test Macro-F1:", f"{test_f1:.6f}")
print("Test ROC-AUC:", f"{test_roc_auc:.6f}")
print("Test PR-AUC:", f"{test_pr_auc:.6f}")
print("Selected threshold:", f"{BEST_THRESHOLD:.2f}")

print("\nLanguage categories:")
for idx, name in LANGUAGE_NAMES.items():
    print(f"  {idx}: {name}")

print("\n" + "=" * 70)
print(
    f"SINHALA TYPE-EMBEDDING DIM {LANG_EMBED_DIM} "
    f"NO-GATE / NO-BGE-MODEL ABLATION "
    f"(8-WAY LANG SPLIT) (4-BIT GEMMA NF4) "
    f"EXPERIMENT COMPLETE"
)
print("=" * 70)
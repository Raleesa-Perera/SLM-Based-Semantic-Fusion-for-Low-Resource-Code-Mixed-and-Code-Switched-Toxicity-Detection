# ================================================================
# GEMMA-4-E2B + BGE-M3
# 8-WAY SOFT LANGUAGE / CHARACTER EMBEDDING
# GATED CROSS-ATTENTION CLASSIFIER
#
# SINHALA VERSION
# WITH:
#   - 4-bit NF4 Gemma quantization
#   - English / Romanized-Sinhala split
#   - Gating ablation
#
# Gemma is loaded using:
#   AutoProcessor
#   AutoModelForMultimodalLM
#   BitsAndBytesConfig
#
# Gemma backbone is frozen and used only to precompute
# sentence-level representations.
#
# NOTE ON THIS VERSION:
#   This is the Tamil script with ONLY the dataset-loading
#   section changed (single CSV instead of three files, a
#   simple binary label map instead of the multi-category
#   Tamil map, no "not-Tamil" filtering step -- none of that
#   applies here) and the language-detection layer re-pointed
#   at the Sinhala Unicode block instead of the Tamil one, with
#   a Romanized-Sinhala seed-word list replacing the
#   Romanized-Tamil one. Everything else -- the model
#   architecture, the gating mechanism, training loop,
#   evaluation, threshold search, and the bootstrap section --
#   is unchanged from the Tamil script.
#
#   The bootstrap (resampling the test set WITH replacement,
#   N_BOOTSTRAP = 10,000 times) is run on the final test
#   predictions/probabilities (no extra forward passes; it
#   reuses test_labels / test_predictions / test_probabilities
#   computed in section 34). For every quantity in the test
#   classification_report (per-class precision/recall/f1/support,
#   accuracy, macro avg, weighted avg) it reports the point
#   estimate AND the bootstrap mean +/- standard deviation, all
#   at 5 decimal digits, plus a 95% percentile CI. ROC-AUC and
#   PR-AUC also get the same bootstrap treatment since the test
#   probabilities are already available.
#
#   TWO THINGS TO DOUBLE-CHECK BEFORE RUNNING:
#     1. DATA_PATH below -- confirm it matches the actual
#        location/filename of the Sinhala sentence-level CSV.
#     2. ROMANIZED_SINHALA_SEED_WORDS -- this is a best-effort
#        list of common romanized-Sinhala tokens (chat/YouTube-
#        comment style). It plays the same role the Tamil
#        script's ROMANIZED_TAMIL_SEED_WORDS list played, i.e.
#        it trains the little character-trigram model that
#        separates "English" from "Romanized Sinhala" inside the
#        LATIN script. It is worth having a Sinhala speaker
#        skim/extend it before a real run, the same way you'd
#        want to sanity check the Tamil list.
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
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split

from transformers import (
    AutoTokenizer,
    AutoProcessor,
    AutoModel,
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


# ================================================================
# 2. PATHS
# ================================================================
# All file-system paths used by this script live here, at the top,
# so they are easy to find and edit in one place.

# ---------------------------------------------------------------
# Input data
# ---------------------------------------------------------------
# Unlike the Tamil version, there is only ONE Sinhala file, so it
# has to be split into train / val / test ourselves (see section 6).

DATA_PATH = os.environ.get(
    "ABLATION_DATA_PATH",
    # TODO(Tharani): confirm this is the correct CSV path before
    # running — this was carried over unchanged from the original
    # single-run script.
    "/home/cse_g3/nlp/data/sentence-level-annotation.csv",
)

# ---------------------------------------------------------------
# Output directory
# (training history, threshold sweep, saved model, and the
#  log file are all written here)
#
# Each ablation stage gets its own subfolder under this root so
# the runs don't overwrite each other. run_ablation_v2.py sets
# ABLATION_OUTPUT_DIR per stage; running this file directly (no
# ablation) falls back to a single "manual_run" subfolder.
#
# This is the "v2" / grouped-category ablation (English+Romanized
# Sinhala merged as one type through Types 3-7, splitting apart
# only at Types 8) -- kept in its own output folder, separate from
# any earlier ablation results.
# ---------------------------------------------------------------

OUTPUT_ROOT = "/home/cse_g3/Tharani/nlp/gemma-sinhala-ablation-v2-grouped"

OUTPUT_DIR = os.environ.get(
    "ABLATION_OUTPUT_DIR",
    os.path.join(OUTPUT_ROOT, "manual_run"),
)

if not OUTPUT_DIR.endswith(os.sep):
    OUTPUT_DIR = OUTPUT_DIR + os.sep


# ================================================================
# 3. CONFIGURATION
# ================================================================

BGE_MODEL = "BAAI/bge-m3"

GEMMA_MODEL = "google/gemma-4-E2B-it"

SEED = 42


# ---------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------

# Use float16 for the compute datatype.
# Gemma weights themselves are stored in 4-bit NF4.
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
# Bootstrap settings
# ---------------------------------------------------------------

N_BOOTSTRAP = 10000

BOOTSTRAP_SEED = 42


# ---------------------------------------------------------------
# Sequence lengths
# ---------------------------------------------------------------

BGE_MAX_LENGTH = 128

GEMMA_MAX_LENGTH = 256


# ---------------------------------------------------------------
# Language embedding dimension
# ---------------------------------------------------------------

LANG_EMBED_DIM = 64


# ---------------------------------------------------------------
# Projection dimensions
# ---------------------------------------------------------------

BGE_PROJECTED_DIM = 256

GEMMA_PROJECTED_DIM = 256


# ---------------------------------------------------------------
# Cross attention
# ---------------------------------------------------------------

NUM_ATTENTION_HEADS = 8


# ---------------------------------------------------------------
# Fusion / classifier
# ---------------------------------------------------------------

FUSION_DIM = 768

CLASSIFIER_HIDDEN = 256

NUM_CLASSES = 2


# ---------------------------------------------------------------
# Gating ablation
# ---------------------------------------------------------------

GATING_MODE = "highway_mix"

GATE_BIAS_INIT = 2.0


# ================================================================
# AUTOMATIC EXPERIMENT NAME
# ================================================================
# ABLATION_STAGE_NAME is set per stage by run_ablation_v2.py (e.g.
# "types3_sinhala_englishromanized_other", "types8_full_original").
# Left unset, this behaves like a normal single-run script.

STAGE_NAME = os.environ.get(
    "ABLATION_STAGE_NAME",
    "manual_run",
)

EXPERIMENT_NAME = (
    f"{STAGE_NAME}"
    f"_sinhala_langdim_{LANG_EMBED_DIM}"
    f"_gate_{GATING_MODE}"
    f"_langsplit"
    f"_gemma4bit"
)


# ================================================================
# LOGGING
# ================================================================
# Everything printed from this point on is written both to the
# console and to a log file inside OUTPUT_DIR.

os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(
    OUTPUT_DIR,
    f"{EXPERIMENT_NAME}.log",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

_logger = logging.getLogger("sinhala_experiment")


def print(*args, sep=" ", end="\n", **kwargs):
    """
    Drop-in replacement for the built-in print().
    Sends every message to both stdout and the log file
    in OUTPUT_DIR via the logging module above.
    """
    message = sep.join(str(a) for a in args) + end
    _logger.info(message.rstrip("\n"))


print("\n" + "=" * 70)
print("LOGGING")
print("=" * 70)
print("Log file:", LOG_PATH)

print("\n" + "=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print("Language embedding dimension:", LANG_EMBED_DIM)
print("Gating mode:", GATING_MODE)
print("Gate bias init:", GATE_BIAS_INIT)
print("Gemma:", GEMMA_MODEL)
print("Gemma quantization: 4-bit NF4")
print("Compute dtype:", COMPUTE_DTYPE)
print("Experiment name:", EXPERIMENT_NAME)


# ================================================================
# 3. DEVICE
# ================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\n" + "=" * 70)
print("DEVICE")
print("=" * 70)
print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    total_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    print(
        "GPU Memory:",
        round(total_memory, 2),
        "GB"
    )


# ================================================================
# 4. REPRODUCIBILITY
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
# 5. SINHALA LABEL MAP + DATASET LOADER
# ================================================================
# Sinhala only has one annotated file (Sentence / Hate_speech
# columns) and its own label set, so this section replaces the
# Tamil "load_tamil_dataset()" + "not-Tamil" filtering entirely.
# There is no per-split file and no non-Sinhala-language filter
# to apply here.

LABEL_MAP = {

    "Not offensive": 0,

    "Abusive": 1,

    "Hate-Inducing": 1,
}


def load_sinhala_dataset(path):

    print("\n" + "=" * 70)
    print("LOADING SINHALA DATASET")
    print("=" * 70)

    df = pd.read_csv(path)

    print("\nOriginal shape:", df.shape)

    print("\nOriginal columns:", df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    df_clean = df[["Sentence", "Hate_speech"]].copy()

    df_clean.columns = [
        "comment",
        "category"
    ]

    df_clean = df_clean.dropna(
        subset=["comment", "category"]
    ).copy()

    df_clean["comment"] = (
        df_clean["comment"]
        .astype(str)
        .str.strip()
    )

    df_clean["category"] = (
        df_clean["category"]
        .astype(str)
        .str.strip()
    )

    df_clean = df_clean[
        df_clean["comment"] != ""
    ].copy()

    df_clean["label"] = (
        df_clean["category"]
        .map(LABEL_MAP)
    )

    unknown_categories = (
        df_clean[
            df_clean["label"].isna()
        ]["category"]
        .unique()
    )

    if len(unknown_categories) > 0:

        print(
            "\nWARNING: Unknown categories found:"
        )

        print(unknown_categories)

        df_clean = (
            df_clean
            .dropna(subset=["label"])
            .copy()
        )

    df_clean["label"] = (
        df_clean["label"]
        .astype(int)
    )

    df_clean = (
        df_clean
        .reset_index(drop=True)
    )

    print("\n" + "-" * 70)

    print("Sinhala dataset after cleaning:")

    print(
        "Number of samples:",
        len(df_clean)
    )

    print("\nCategory distribution:")

    print(
        df_clean["category"]
        .value_counts()
    )

    print("\nBinary label distribution:")

    print(
        df_clean["label"]
        .value_counts()
        .sort_index()
    )

    print("\nFirst 5 cleaned rows:")

    print(df_clean.head())

    return df_clean


# ================================================================
# 6. LOAD + STRATIFIED 80 / 10 / 10 SPLIT
# ================================================================
# There is only one Sinhala file, so (unlike Tamil, which already
# came as separate train/dev/test files) we split it ourselves,
# stratified on the binary label, 80/10/10.

full_df = load_sinhala_dataset(
    DATA_PATH
)

train_df, temp_df = train_test_split(
    full_df,
    test_size=0.20,
    stratify=full_df["label"],
    random_state=SEED,
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=SEED,
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ================================================================
# 7. LANGUAGE CATEGORIES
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

    LANG_SINHALA:
        "SINHALA",

    LANG_ENGLISH:
        "ENGLISH",

    LANG_ROMANIZED_SINHALA:
        "ROMANIZED_SINHALA",

    LANG_SINHALA_LATIN_MIXED:
        "SINHALA_LATIN_MIXED",

    LANG_NUMERIC:
        "NUMERIC",

    LANG_EMOJI:
        "EMOJI",

    LANG_PUNCT_SYMBOL:
        "PUNCT_SYMBOL",

    LANG_OTHER:
        "OTHER",
}

print("\n" + "=" * 70)
print("LANGUAGE CATEGORIES")
print("=" * 70)

for idx, name in LANGUAGE_NAMES.items():

    print(
        f"{idx}: {name}"
    )


# ================================================================
# 7B. ABLATION: CATEGORY REMAP
# ================================================================
# For the single-run script this is a no-op identity remap (every
# category maps to itself -- identical to the original 8-way
# model). run_ablation_v2.py drives the ablation by setting
# ABLATION_CATEGORY_REMAP to a comma-separated list of 8 integers,
# CATEGORY_REMAP[i] = the slot that category i's probability mass
# should be added into for this stage.
#
# This is a strict generalization of "drop a category": remapping
# category i to itself keeps it standalone; remapping it to
# LANG_OTHER folds it into the catch-all bucket (used for every
# not-yet-introduced category); remapping it to a DIFFERENT
# standalone category (e.g. LANG_ROMANIZED_SINHALA -> LANG_ENGLISH)
# MERGES the two into one shared slot, which is how "English +
# Romanized Sinhala (Latin)" is treated as a single type in Types
# 3-7 before splitting apart again at Types 8.
#
# Nothing about the model architecture, training loop, or
# evaluation code is touched by this -- it only changes which of
# the 8 embedding slots a token's soft-distribution mass lands in
# before training starts. At Types 8 (the identity remap), this is
# byte-for-byte the same behavior as the original, unmodified
# script.

_remap_env = os.environ.get("ABLATION_CATEGORY_REMAP", "")

if _remap_env.strip():

    CATEGORY_REMAP = [
        int(x) for x in _remap_env.split(",") if x.strip() != ""
    ]

    assert len(CATEGORY_REMAP) == NUM_LANGUAGE_TYPES, (
        f"ABLATION_CATEGORY_REMAP must list exactly "
        f"{NUM_LANGUAGE_TYPES} targets, got {len(CATEGORY_REMAP)}"
    )

else:

    CATEGORY_REMAP = list(range(NUM_LANGUAGE_TYPES))

print("\n" + "=" * 70)
print("ABLATION: CATEGORY REMAP")
print("=" * 70)
print("Stage:", os.environ.get("ABLATION_STAGE_NAME", "manual_run (identity remap, i.e. original model)"))

for idx, name in LANGUAGE_NAMES.items():

    target = CATEGORY_REMAP[idx]

    if target == idx:

        print(f"{idx}: {name:22s} -> stays standalone")

    else:

        print(
            f"{idx}: {name:22s} -> folded/merged into "
            f"{LANGUAGE_NAMES[target]} (slot {target})"
        )


def apply_ablation_mask(probs):
    """
    Redistributes each category's probability mass to the slot
    named by CATEGORY_REMAP. Identity remap (default) is an exact
    no-op. Always produces a valid distribution summing to 1,
    since every unit of input mass lands in exactly one output
    slot.
    """

    remapped = np.zeros(
        NUM_LANGUAGE_TYPES,
        dtype=np.float32,
    )

    for _i in range(NUM_LANGUAGE_TYPES):

        remapped[CATEGORY_REMAP[_i]] += probs[_i]

    return remapped


# ================================================================
# 8. UNICODE PATTERNS
# ================================================================

SINHALA_PATTERN = re.compile(
    r"[\u0D80-\u0DFF]"
)

LATIN_PATTERN = re.compile(
    r"[A-Za-z]"
)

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
# 9. EMOJI DETECTION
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

    return (
        category.startswith("P")
        or category.startswith("S")
    )


# ================================================================
# 9B. ENGLISH VS ROMANIZED-SINHALA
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


# Best-effort list of common romanized-Sinhala tokens as they show
# up in YouTube/Facebook/Twitter-style comments. Worth a native
# speaker's pass before a real run, same as you'd want to double
# check the Tamil ROMANIZED_TAMIL_SEED_WORDS list.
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

    return [
        padded[i:i + 3]
        for i in range(len(padded) - 2)
    ]


def _build_trigram_model(words):

    counts = {}

    total = 0

    for word in words:

        for tg in _char_trigrams(word):

            counts[tg] = (
                counts.get(tg, 0) + 1
            )

            total += 1

    total = max(total, 1)

    return {
        tg: count / total
        for tg, count in counts.items()
    }


_ENGLISH_TRIGRAM_MODEL = (
    _build_trigram_model(
        ENGLISH_SEED_WORDS
    )
)

_ROMANIZED_SINHALA_TRIGRAM_MODEL = (
    _build_trigram_model(
        ROMANIZED_SINHALA_SEED_WORDS
    )
)

_TRIGRAM_FLOOR = 1e-6


@functools.lru_cache(maxsize=100_000)
def romanized_sinhala_score(word):

    word = word.lower().strip()

    if not word:
        return 0.5

    trigrams = _char_trigrams(word)

    if not trigrams:
        return 0.5

    english_ll = 0.0
    romanized_ll = 0.0

    for tg in trigrams:

        english_ll += np.log(
            _ENGLISH_TRIGRAM_MODEL.get(
                tg,
                _TRIGRAM_FLOOR
            )
        )

        romanized_ll += np.log(
            _ROMANIZED_SINHALA_TRIGRAM_MODEL.get(
                tg,
                _TRIGRAM_FLOOR
            )
        )

    log_likelihood_ratio = (
        romanized_ll - english_ll
    ) / len(trigrams)

    score = (
        1.0 /
        (1.0 + np.exp(-log_likelihood_ratio))
    )

    return float(score)


# ================================================================
# 10. SOFT 8-WAY LANGUAGE DISTRIBUTION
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

        is_combining_mark = (
            category.startswith("M")
        )

        if (
            ch in ATTACHING_MARKS
            or is_combining_mark
        ):

            if labels:
                continue
            else:
                labels.append("other")
                continue

        labels.append(
            _classify_char(ch)
        )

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

        has_latin_before = any(
            l == "latin"
            for l in labels[:i]
        )

        has_latin_after = any(
            l == "latin"
            for l in labels[i + 1:]
        )

        if (
            has_latin_before
            and has_latin_after
        ):
            new_labels[i] = "latin"

    return new_labels


@functools.lru_cache(maxsize=200_000)
def _get_soft_language_distribution_cached(
    token,
    mixing_temperature
):

    if not token:

        probs = np.zeros(
            NUM_LANGUAGE_TYPES,
            dtype=np.float32
        )

        probs[LANG_OTHER] = 1.0

        return probs

    labels = _build_char_labels(token)

    labels = _apply_digit_in_word_heuristic(
        labels
    )

    sinhala_count = labels.count("sinhala")

    latin_count = labels.count("latin")

    numeric_count = labels.count("numeric")

    emoji_count = labels.count("emoji")

    punctuation_symbol_count = (
        labels.count("punct_symbol")
    )

    other_count = labels.count("other")

    total = (
        sinhala_count
        + latin_count
        + numeric_count
        + emoji_count
        + punctuation_symbol_count
        + other_count
    )

    if total == 0:

        probs = np.zeros(
            NUM_LANGUAGE_TYPES,
            dtype=np.float32
        )

        probs[LANG_OTHER] = 1.0

        return probs

    probs = np.zeros(
        NUM_LANGUAGE_TYPES,
        dtype=np.float32
    )

    script_total = (
        sinhala_count + latin_count
    )

    if script_total > 0:

        s = sinhala_count / script_total

        l = latin_count / script_total

        t = max(
            mixing_temperature,
            1e-3
        )

        exponent = 2.0 / t

        sinhala_prob = s ** exponent

        latin_prob = l ** exponent

        mixed_prob = (
            1.0
            - sinhala_prob
            - latin_prob
        )

        mixed_prob = max(
            mixed_prob,
            0.0
        )

        norm = (
            sinhala_prob
            + latin_prob
            + mixed_prob
        )

        if norm > 0:

            sinhala_prob /= norm

            latin_prob /= norm

            mixed_prob /= norm

        script_fraction = (
            script_total / total
        )

        probs[LANG_SINHALA] += (
            script_fraction
            * sinhala_prob
        )

        probs[LANG_SINHALA_LATIN_MIXED] += (
            script_fraction
            * mixed_prob
        )

        if latin_prob > 0:

            p_romanized = (
                romanized_sinhala_score(
                    token
                )
            )

            probs[LANG_ENGLISH] += (
                script_fraction
                * latin_prob
                * (1.0 - p_romanized)
            )

            probs[LANG_ROMANIZED_SINHALA] += (
                script_fraction
                * latin_prob
                * p_romanized
            )

    probs[LANG_NUMERIC] += (
        numeric_count / total
    )

    probs[LANG_EMOJI] += (
        emoji_count / total
    )

    probs[LANG_PUNCT_SYMBOL] += (
        punctuation_symbol_count / total
    )

    probs[LANG_OTHER] += (
        other_count / total
    )

    probability_sum = probs.sum()

    if probability_sum <= 0:

        probs[LANG_OTHER] = 1.0

    else:

        probs /= probability_sum

    return probs.astype(
        np.float32
    )


def get_soft_language_distribution(
    token,
    mixing_temperature=MIXING_TEMPERATURE
):

    token = str(token)

    token = token.replace(
        "▁",
        ""
    ).strip()

    token = unicodedata.normalize(
        "NFC",
        token
    )

    if not token:

        probs = np.zeros(
            NUM_LANGUAGE_TYPES,
            dtype=np.float32
        )

        probs[LANG_OTHER] = 1.0

        return apply_ablation_mask(probs)

    result = (
        _get_soft_language_distribution_cached(
            token,
            float(mixing_temperature)
        )
    )

    return apply_ablation_mask(result.copy())


# ================================================================
# 11. TEST LANGUAGE CATEGORIES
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

    probs = (
        get_soft_language_distribution(
            token
        )
    )

    print(
        f"\nToken: {token}"
    )

    for idx, probability in enumerate(probs):

        if probability > 0.001:

            print(
                f"  "
                f"{LANGUAGE_NAMES[idx]:25s}: "
                f"{probability:.4f}"
            )


# ================================================================
# 12. LOAD BGE-M3
# ================================================================

print("\n" + "=" * 70)
print("LOADING BGE-M3")
print("=" * 70)

bge_tokenizer = (
    AutoTokenizer.from_pretrained(
        BGE_MODEL
    )
)

bge_model = (
    AutoModel.from_pretrained(
        BGE_MODEL
    )
)

bge_model.to(DEVICE)

bge_model.eval()

for parameter in bge_model.parameters():

    parameter.requires_grad = False


BGE_HIDDEN_SIZE = (
    bge_model.config.hidden_size
)

print(
    "BGE hidden size:",
    BGE_HIDDEN_SIZE
)


# ================================================================
# 13. LOAD GEMMA-4-E2B WITH 4-BIT QUANTIZATION
# ================================================================

print("\n" + "=" * 70)
print("LOADING GEMMA-4-E2B")
print("=" * 70)

print(
    "Quantization: 4-bit NF4"
)

print(
    "Compute dtype:",
    COMPUTE_DTYPE
)

print(
    "Double quantization: enabled"
)


# ---------------------------------------------------------------
# Processor
# ---------------------------------------------------------------

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(
    GEMMA_MODEL
)

gemma_tokenizer = processor.tokenizer

if gemma_tokenizer.pad_token is None:

    gemma_tokenizer.pad_token = (
        gemma_tokenizer.eos_token
    )


# ---------------------------------------------------------------
# Quantized Gemma
# ---------------------------------------------------------------

print("\nLoading Gemma 4 E2B...")

gemma_model = (
    AutoModelForMultimodalLM.from_pretrained(
        GEMMA_MODEL,

        quantization_config=bnb_config,

        device_map={"": 0},

        dtype=COMPUTE_DTYPE,

        low_cpu_mem_usage=True,
    )
)

gemma_model.eval()


# ---------------------------------------------------------------
# Freeze Gemma
# ---------------------------------------------------------------

for parameter in gemma_model.parameters():

    parameter.requires_grad = False


# ---------------------------------------------------------------
# Get Gemma text backbone
# ---------------------------------------------------------------

gemma_backbone = (
    gemma_model.model
)

print(
    "Gemma backbone type:",
    type(gemma_backbone).__name__
)


# ---------------------------------------------------------------
# Find hidden size
# ---------------------------------------------------------------

GEMMA_HIDDEN_SIZE = getattr(
    gemma_backbone.config,
    "hidden_size",
    None
)

if GEMMA_HIDDEN_SIZE is None:

    text_config = getattr(
        gemma_model.config,
        "text_config",
        None
    )

    if text_config is not None:

        GEMMA_HIDDEN_SIZE = getattr(
            text_config,
            "hidden_size",
            None
        )


if GEMMA_HIDDEN_SIZE is None:

    print(
        "Gemma hidden size not directly "
        "available in config."
    )

    print(
        "Inferring hidden size..."
    )

    with torch.no_grad():

        dummy_inputs = gemma_tokenizer(
            "hello",
            return_tensors="pt",
            truncation=True,
            max_length=8,
        )

        dummy_inputs = {
            k: v.to(DEVICE)
            for k, v in dummy_inputs.items()
        }

        dummy_outputs = gemma_backbone(
            input_ids=dummy_inputs[
                "input_ids"
            ],
            attention_mask=dummy_inputs[
                "attention_mask"
            ],
        )

        GEMMA_HIDDEN_SIZE = (
            dummy_outputs
            .last_hidden_state
            .shape[-1]
        )

        del (
            dummy_inputs,
            dummy_outputs
        )

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()


print(
    "Gemma hidden size:",
    GEMMA_HIDDEN_SIZE
)


# ================================================================
# 14. MEAN POOLING
# ================================================================

@torch.no_grad()
def mean_pool_hidden_states(
    hidden_states,
    attention_mask
):

    mask = (
        attention_mask
        .unsqueeze(-1)
        .to(hidden_states.dtype)
    )

    masked_hidden = (
        hidden_states * mask
    )

    summed = masked_hidden.sum(
        dim=1
    )

    counts = (
        mask.sum(dim=1)
        .clamp(min=1)
    )

    return summed / counts


# ================================================================
# 15. GEMMA PROMPT
# ================================================================

def create_gemma_prompt(text):

    messages = [
        {
            "role": "user",
            "content": text
        }
    ]

    return gemma_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


# ================================================================
# 16. PRECOMPUTE GEMMA REPRESENTATIONS
# ================================================================

@torch.no_grad()
def precompute_gemma_embeddings(
    texts,
    batch_size=1
):

    print(
        "\nPrecomputing quantized Gemma "
        "representations..."
    )

    prompts = [
        create_gemma_prompt(text)
        for text in texts
    ]

    embeddings = []

    total = len(prompts)

    for start in range(
        0,
        total,
        batch_size
    ):

        end = min(
            start + batch_size,
            total
        )

        batch_prompts = prompts[
            start:end
        ]

        inputs = gemma_tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=GEMMA_MAX_LENGTH,
            return_tensors="pt",
        )

        # Gemma is on GPU through device_map.
        inputs = {
            k: v.to(DEVICE)
            for k, v in inputs.items()
        }

        outputs = gemma_backbone(
            input_ids=inputs[
                "input_ids"
            ],
            attention_mask=inputs[
                "attention_mask"
            ],
        )

        pooled = mean_pool_hidden_states(
            outputs.last_hidden_state,
            inputs["attention_mask"],
        )

        # Store the cached representation
        # in float16 to save RAM.
        pooled = (
            pooled
            .detach()
            .cpu()
            .half()
        )

        embeddings.append(
            pooled
        )

        del (
            inputs,
            outputs,
            pooled
        )

        if DEVICE.type == "cuda":

            torch.cuda.empty_cache()

        if (
            start == 0
            or end == total
            or end % 100 == 0
        ):

            print(
                f"  {end}/{total}"
            )

    result = torch.cat(
        embeddings,
        dim=0
    )

    del (
        embeddings,
        prompts
    )

    gc.collect()

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    print(
        "Gemma cache shape:",
        tuple(result.shape)
    )

    return result


# ================================================================
# 17. PRECOMPUTE GEMMA FEATURES
# ================================================================

print("\n" + "=" * 70)
print("PRECOMPUTING GEMMA FEATURES")
print("=" * 70)

train_gemma = (
    precompute_gemma_embeddings(
        train_df["comment"].tolist(),
        batch_size=1,
    )
)

val_gemma = (
    precompute_gemma_embeddings(
        val_df["comment"].tolist(),
        batch_size=1,
    )
)

test_gemma = (
    precompute_gemma_embeddings(
        test_df["comment"].tolist(),
        batch_size=1,
    )
)


# ================================================================
# 18. RELEASE GEMMA
# ================================================================

print("\n" + "=" * 70)
print("RELEASING GEMMA")
print("=" * 70)

del (
    gemma_backbone,
    gemma_model,
    gemma_tokenizer,
    processor,
)

gc.collect()

if DEVICE.type == "cuda":

    torch.cuda.empty_cache()

print(
    "Quantized Gemma released from GPU."
)


# ================================================================
# 19. DATASET
# ================================================================

class HateSpeechDataset(Dataset):

    def __init__(
        self,
        dataframe,
        gemma_embeddings
    ):

        self.texts = (
            dataframe["comment"]
            .tolist()
        )

        self.labels = (
            dataframe["label"]
            .tolist()
        )

        self.gemma_embeddings = (
            gemma_embeddings
        )

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, idx):

        return {

            "text":
                self.texts[idx],

            "label":
                self.labels[idx],

            "gemma_hidden":
                self.gemma_embeddings[idx],
        }


train_dataset = HateSpeechDataset(
    train_df,
    train_gemma
)

val_dataset = HateSpeechDataset(
    val_df,
    val_gemma
)

test_dataset = HateSpeechDataset(
    test_df,
    test_gemma
)


# ================================================================
# 20. COLLATE FUNCTION
# ================================================================

def collate_fn(batch):

    texts = [
        item["text"]
        for item in batch
    ]

    labels = torch.tensor(
        [
            item["label"]
            for item in batch
        ],
        dtype=torch.long,
    )

    gemma_hidden = torch.stack(
        [
            item["gemma_hidden"]
            for item in batch
        ]
    )

    word_lists = [
        text.split()
        for text in texts
    ]

    word_lists = [
        words
        if len(words) > 0
        else [""]
        for words in word_lists
    ]

    encoding = bge_tokenizer(
        word_lists,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        max_length=BGE_MAX_LENGTH,
        return_tensors="pt",
    )

    language_probs_batch = []

    batch_size = len(batch)

    for batch_idx in range(
        batch_size
    ):

        word_ids = encoding.word_ids(
            batch_index=batch_idx
        )

        token_probabilities = []

        for word_id in word_ids:

            if word_id is None:

                probs = np.zeros(
                    NUM_LANGUAGE_TYPES,
                    dtype=np.float32
                )

                probs[LANG_OTHER] = 1.0

            else:

                original_word = (
                    word_lists[
                        batch_idx
                    ][word_id]
                )

                probs = (
                    get_soft_language_distribution(
                        original_word
                    )
                )

            token_probabilities.append(
                probs
            )

        token_probabilities = np.stack(
            token_probabilities,
            axis=0
        )

        language_probs_batch.append(
            torch.tensor(
                token_probabilities,
                dtype=torch.float32
            )
        )

    language_probs = torch.stack(
        language_probs_batch,
        dim=0
    )

    return {

        "input_ids":
            encoding["input_ids"],

        "attention_mask":
            encoding["attention_mask"],

        "language_probs":
            language_probs,

        "gemma_hidden":
            gemma_hidden,

        "labels":
            labels,

        "texts":
            texts,
    }


# ================================================================
# 21. DATALOADERS
# ================================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn,
)


# ================================================================
# 22. TEST DATALOADER
# ================================================================

print("\n" + "=" * 70)
print("TESTING DATALOADER")
print("=" * 70)

sample_batch = next(
    iter(train_loader)
)

print(
    "BGE input:",
    sample_batch["input_ids"].shape
)

print(
    "Attention mask:",
    sample_batch["attention_mask"].shape
)

print(
    "Language probabilities:",
    sample_batch["language_probs"].shape
)

print(
    "Gemma hidden:",
    sample_batch["gemma_hidden"].shape
)

print(
    "Labels:",
    sample_batch["labels"].shape
)

probability_sums = (
    sample_batch["language_probs"]
    .sum(dim=-1)
)

print(
    "Language probability sums:",
    probability_sums[0]
)


# ================================================================
# 23. MODEL
# ================================================================

class BGEGemmaSoftLanguageClassifier(
    nn.Module
):

    def __init__(
        self,
        bge_dim,
        gemma_dim,
        num_language_types=8,
        language_embedding_dim=32,
        bge_projected_dim=256,
        gemma_projected_dim=256,
        num_heads=8,
        fusion_dim=768,
        classifier_hidden=256,
        num_classes=2,
        gating_mode="multiplicative",
        gate_bias_init=2.0,
    ):

        super().__init__()

        assert gating_mode in (
            "multiplicative",
            "highway_additive",
            "highway_mix",
            "none",
        )

        self.gating_mode = (
            gating_mode
        )

        self.language_embedding = (
            nn.Embedding(
                num_language_types,
                language_embedding_dim
            )
        )

        self.bge_projection = (
            nn.Sequential(

                nn.Linear(
                    bge_dim
                    + language_embedding_dim,
                    bge_projected_dim
                ),

                nn.LayerNorm(
                    bge_projected_dim
                ),

                nn.GELU(),

                nn.Dropout(0.10),
            )
        )

        self.gemma_query_projection = (
            nn.Sequential(

                nn.Linear(
                    gemma_dim,
                    gemma_projected_dim
                ),

                nn.LayerNorm(
                    gemma_projected_dim
                ),

                nn.GELU(),
            )
        )

        self.cross_attention = (
            nn.MultiheadAttention(
                embed_dim=bge_projected_dim,
                num_heads=num_heads,
                batch_first=True,
                dropout=0.10,
            )
        )

        self.cross_attention_norm = (
            nn.LayerNorm(
                bge_projected_dim
            )
        )

        if self.gating_mode != "none":

            self.gate = nn.Sequential(

                nn.Linear(
                    bge_projected_dim
                    + gemma_projected_dim,
                    bge_projected_dim,
                ),

                nn.Sigmoid(),
            )

            with torch.no_grad():

                self.gate[0].bias.fill_(
                    gate_bias_init
                )

        if self.gating_mode in (
            "multiplicative",
            "highway_additive",
            "highway_mix",
        ):

            self.post_gate_norm = (
                nn.LayerNorm(
                    bge_projected_dim
                )
            )

        self.fusion = nn.Sequential(

            nn.Linear(
                bge_projected_dim
                + gemma_dim,
                fusion_dim
            ),

            nn.LayerNorm(
                fusion_dim
            ),

            nn.GELU(),

            nn.Dropout(0.20),
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                fusion_dim,
                classifier_hidden
            ),

            nn.LayerNorm(
                classifier_hidden
            ),

            nn.GELU(),

            nn.Dropout(0.20),

            nn.Linear(
                classifier_hidden,
                num_classes
            ),
        )


    def forward(
        self,
        bge_hidden,
        attention_mask,
        language_probs,
        gemma_hidden,
    ):

        bge_hidden = (
            bge_hidden.float()
        )

        language_probs = (
            language_probs.float()
        )

        gemma_hidden = (
            gemma_hidden.float()
        )

        soft_language_embedding = (
            torch.matmul(
                language_probs,
                self.language_embedding.weight,
            )
        )

        bge_with_language = (
            torch.cat(
                [
                    bge_hidden,
                    soft_language_embedding,
                ],
                dim=-1,
            )
        )

        bge_tokens = (
            self.bge_projection(
                bge_with_language
            )
        )

        gemma_query = (
            self.gemma_query_projection(
                gemma_hidden
            )
        )

        gemma_query = (
            gemma_query.unsqueeze(1)
        )

        key_padding_mask = (
            attention_mask == 0
        )

        attended_bge, attention_weights = (
            self.cross_attention(
                query=gemma_query,
                key=bge_tokens,
                value=bge_tokens,
                key_padding_mask=key_padding_mask,
            )
        )

        attended_bge = (
            attended_bge.squeeze(1)
        )

        valid_mask = (
            attention_mask
            .unsqueeze(-1)
            .float()
        )

        masked_bge = (
            bge_tokens
            * valid_mask
        )

        mean_bge = (
            masked_bge.sum(dim=1)
            /
            valid_mask.sum(dim=1)
            .clamp(min=1)
        )

        attended_bge = (
            self.cross_attention_norm(
                attended_bge
                + mean_bge
            )
        )

        gemma_projected = (
            gemma_query.squeeze(1)
        )

        gate_value = None

        if self.gating_mode == "none":

            gated_bge = (
                attended_bge
            )

        else:

            gate_input = torch.cat(
                [
                    attended_bge,
                    gemma_projected,
                ],
                dim=-1,
            )

            gate_value = (
                self.gate(
                    gate_input
                )
            )

            if (
                self.gating_mode
                == "multiplicative"
            ):

                gated_bge = (
                    gate_value
                    * attended_bge
                )

            elif (
                self.gating_mode
                == "highway_additive"
            ):

                gated_bge = (
                    attended_bge
                    + gate_value
                    * attended_bge
                )

            elif (
                self.gating_mode
                == "highway_mix"
            ):

                gated_bge = (
                    gate_value
                    * attended_bge
                    +
                    (1.0 - gate_value)
                    * mean_bge
                )

            gated_bge = (
                self.post_gate_norm(
                    gated_bge
                )
            )

        fused = torch.cat(
            [
                gated_bge,
                gemma_hidden,
            ],
            dim=-1,
        )

        fused = self.fusion(
            fused
        )

        logits = self.classifier(
            fused
        )

        return {

            "logits":
                logits,

            "attention_weights":
                attention_weights,

            "gate":
                gate_value,
        }


# ================================================================
# 24. CREATE MODEL
# ================================================================

print("\n" + "=" * 70)
print("CREATING MODEL")
print("=" * 70)

model = BGEGemmaSoftLanguageClassifier(

    bge_dim=BGE_HIDDEN_SIZE,

    gemma_dim=GEMMA_HIDDEN_SIZE,

    num_language_types=NUM_LANGUAGE_TYPES,

    language_embedding_dim=LANG_EMBED_DIM,

    bge_projected_dim=BGE_PROJECTED_DIM,

    gemma_projected_dim=GEMMA_PROJECTED_DIM,

    num_heads=NUM_ATTENTION_HEADS,

    fusion_dim=FUSION_DIM,

    classifier_hidden=CLASSIFIER_HIDDEN,

    num_classes=NUM_CLASSES,

    gating_mode=GATING_MODE,

    gate_bias_init=GATE_BIAS_INIT,
)

model.to(DEVICE)


# ================================================================
# 25. PARAMETER COUNT
# ================================================================

total_params = 0

trainable_params = 0

for name, parameter in (
    model.named_parameters()
):

    count = parameter.numel()

    total_params += count

    if parameter.requires_grad:

        trainable_params += count


print(
    "Total parameters:",
    f"{total_params:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_params:,}"
)


# ================================================================
# 26. CLASS WEIGHTS
# ================================================================

train_labels = (
    train_df["label"].values
)

class_counts = np.bincount(
    train_labels,
    minlength=NUM_CLASSES
)

print("\n" + "=" * 70)
print("CLASS COUNTS")
print("=" * 70)

for i, count in enumerate(
    class_counts
):

    print(
        f"Class {i}: {count}"
    )

class_weights = (
    len(train_labels)
    /
    (
        NUM_CLASSES
        * class_counts
    )
)

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)

print(
    "\nClass weights:",
    class_weights_tensor
)


# ================================================================
# 27. LOSS / OPTIMIZER / SCHEDULER
# ================================================================

criterion = (
    nn.CrossEntropyLoss(
        weight=class_weights_tensor
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

scheduler = (
    torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
        min_lr=1e-6,
    )
)


# ================================================================
# 28. TRAINING FUNCTION
# ================================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    model.train()

    running_loss = 0.0

    all_labels = []

    all_predictions = []

    for batch_idx, batch in enumerate(
        loader
    ):

        input_ids = (
            batch["input_ids"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        attention_mask = (
            batch["attention_mask"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        language_probs = (
            batch["language_probs"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        gemma_hidden = (
            batch["gemma_hidden"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        labels = (
            batch["labels"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        with torch.no_grad():

            bge_outputs = (
                bge_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
            )

            bge_hidden = (
                bge_outputs
                .last_hidden_state
            )

        outputs = model(

            bge_hidden=bge_hidden,

            attention_mask=attention_mask,

            language_probs=language_probs,

            gemma_hidden=gemma_hidden,
        )

        logits = (
            outputs["logits"]
        )

        loss = criterion(
            logits,
            labels
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        running_loss += (
            loss.item()
        )

        predictions = (
            torch.argmax(
                logits,
                dim=-1
            )
        )

        all_labels.extend(
            labels
            .detach()
            .cpu()
            .numpy()
        )

        all_predictions.extend(
            predictions
            .detach()
            .cpu()
            .numpy()
        )

        if (
            (batch_idx + 1)
            % 500
            == 0
        ):

            print(
                f"  Batch "
                f"{batch_idx + 1}/"
                f"{len(loader)} | "
                f"Loss: "
                f"{loss.item():.4f}"
            )

    avg_loss = (
        running_loss
        / len(loader)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        )
    )

    return {

        "loss":
            avg_loss,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,
    }


# ================================================================
# 29. EVALUATION FUNCTION
# ================================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    all_labels = []

    all_predictions = []

    all_probabilities = []

    for batch in loader:

        input_ids = (
            batch["input_ids"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        attention_mask = (
            batch["attention_mask"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        language_probs = (
            batch["language_probs"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        gemma_hidden = (
            batch["gemma_hidden"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        labels = (
            batch["labels"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        bge_outputs = (
            bge_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        )

        bge_hidden = (
            bge_outputs
            .last_hidden_state
        )

        outputs = model(

            bge_hidden=bge_hidden,

            attention_mask=attention_mask,

            language_probs=language_probs,

            gemma_hidden=gemma_hidden,
        )

        logits = (
            outputs["logits"]
        )

        loss = criterion(
            logits,
            labels
        )

        running_loss += (
            loss.item()
        )

        probabilities = (
            torch.softmax(
                logits,
                dim=-1
            )
        )

        predictions = (
            torch.argmax(
                logits,
                dim=-1
            )
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities[
                :, 1
            ]
            .cpu()
            .numpy()
        )

    avg_loss = (
        running_loss
        / len(loader)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        )
    )

    try:

        roc_auc = roc_auc_score(
            all_labels,
            all_probabilities
        )

    except ValueError:

        roc_auc = float("nan")

    try:

        pr_auc = average_precision_score(
            all_labels,
            all_probabilities
        )

    except ValueError:

        pr_auc = float("nan")

    return {

        "loss":
            avg_loss,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,

        "roc_auc":
            roc_auc,

        "pr_auc":
            pr_auc,

        "labels":
            np.array(all_labels),

        "predictions":
            np.array(all_predictions),

        "probabilities":
            np.array(all_probabilities),
    }


# ================================================================
# 29B. GATE DIAGNOSTIC
# ================================================================

@torch.no_grad()
def gate_stats(
    model,
    loader,
    max_batches=20
):

    if model.gating_mode == "none":

        return None

    model.eval()

    all_gates = []

    for i, batch in enumerate(
        loader
    ):

        if i >= max_batches:

            break

        input_ids = (
            batch["input_ids"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        attention_mask = (
            batch["attention_mask"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        language_probs = (
            batch["language_probs"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        gemma_hidden = (
            batch["gemma_hidden"]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        bge_outputs = (
            bge_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        )

        bge_hidden = (
            bge_outputs
            .last_hidden_state
        )

        outputs = model(

            bge_hidden=bge_hidden,

            attention_mask=attention_mask,

            language_probs=language_probs,

            gemma_hidden=gemma_hidden,
        )

        all_gates.append(
            outputs["gate"]
            .detach()
            .cpu()
        )

    gates = torch.cat(
        all_gates,
        dim=0
    )

    return {

        "mean":
            gates.mean().item(),

        "std":
            gates.std().item(),

        "frac_below_0.1":
            (
                gates < 0.1
            )
            .float()
            .mean()
            .item(),

        "frac_above_0.9":
            (
                gates > 0.9
            )
            .float()
            .mean()
            .item(),
    }


# ================================================================
# 29C. BOOTSTRAP CLASSIFICATION REPORT
# ================================================================
# A nonparametric bootstrap over already-computed test predictions:
# resample (y_true, y_pred[, y_score]) WITH replacement, same size
# as the test set, N_BOOTSTRAP times, recompute every metric that
# normally appears in classification_report on each resample, then
# report point estimate + bootstrap mean +/- std + 95% percentile CI.

_CLS_METRIC_KEYS = [
    "precision_0", "recall_0", "f1_0", "support_0",
    "precision_1", "recall_1", "f1_1", "support_1",
    "accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
]


def _classification_report_row(y_true, y_pred):
    """One full set of classification-report-style metrics."""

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
    y_true,
    y_pred,
    y_score=None,
    n_boot=N_BOOTSTRAP,
    seed=BOOTSTRAP_SEED,
):
    """
    Nonparametric bootstrap over the test set.

    Resamples (y_true, y_pred[, y_score]) WITH replacement n_boot
    times (same size as the original test set each time), recomputes
    the full classification-report metric set on every resample
    (plus ROC-AUC / PR-AUC when y_score is given), and returns:
      - point:   metrics computed once on the full (un-resampled) test set
      - dists:   dict of key -> np.array of length n_boot
      - mean:    dict of key -> bootstrap mean
      - std:     dict of key -> bootstrap standard deviation
      - ci_lo/ci_hi: dict of key -> 2.5th / 97.5th percentile (95% CI)
    """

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

    mean = {k: float(np.nanmean(dists[k])) for k in keys}
    std = {k: float(np.nanstd(dists[k], ddof=1)) for k in keys}
    ci_lo = {k: float(np.nanpercentile(dists[k], 2.5)) for k in keys}
    ci_hi = {k: float(np.nanpercentile(dists[k], 97.5)) for k in keys}

    return {
        "point": point,
        "dists": dists,
        "mean": mean,
        "std": std,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def format_bootstrap_classification_report(
    boot_result,
    n_boot=N_BOOTSTRAP,
    digits=5,
):
    """
    Render the bootstrap result as a classification_report-shaped
    table, all values at `digits` decimal places, each cell as:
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

    header = (
        f"{'':<16}{'precision':<40}{'recall':<40}"
        f"{'f1-score':<40}{'support':<20}"
    )

    lines.append(header)

    lines.append(
        f"{'Not offensive':<16}"
        f"{fmt('precision_0'):<40}"
        f"{fmt('recall_0'):<40}"
        f"{fmt('f1_0'):<40}"
        f"{fmt('support_0'):<20}"
    )

    lines.append(
        f"{'Offensive':<16}"
        f"{fmt('precision_1'):<40}"
        f"{fmt('recall_1'):<40}"
        f"{fmt('f1_1'):<40}"
        f"{fmt('support_1'):<20}"
    )

    lines.append("")

    lines.append(f"{'accuracy':<16}{fmt('accuracy')}")

    lines.append(
        f"{'macro avg':<16}"
        f"{fmt('macro_precision'):<40}"
        f"{fmt('macro_recall'):<40}"
        f"{fmt('macro_f1'):<40}"
    )

    lines.append(
        f"{'weighted avg':<16}"
        f"{fmt('weighted_precision'):<40}"
        f"{fmt('weighted_recall'):<40}"
        f"{fmt('weighted_f1'):<40}"
    )

    if "roc_auc" in point:

        lines.append("")
        lines.append(f"{'ROC-AUC':<16}{fmt('roc_auc')}")
        lines.append(f"{'PR-AUC':<16}{fmt('pr_auc')}")

    return "\n".join(lines)


# ================================================================
# 30. TRAINING LOOP
# ================================================================

print("\n" + "=" * 70)
print("START TRAINING")
print("=" * 70)

print(
    f"LANGUAGE EMBEDDING DIMENSION = "
    f"{LANG_EMBED_DIM}"
)

print(
    f"GATING MODE = "
    f"{GATING_MODE}"
)

print(
    f"NUM LANGUAGE TYPES = "
    f"{NUM_LANGUAGE_TYPES}"
)

print(
    "GEMMA QUANTIZATION = "
    "4-bit NF4"
)


best_val_f1 = -float("inf")

best_epoch = 0

patience_counter = 0

history = []

best_model_state = None


for epoch in range(
    1,
    EPOCHS + 1
):

    print("\n" + "=" * 70)

    print(
        f"EPOCH "
        f"{epoch}/{EPOCHS}"
    )

    print("=" * 70)

    train_metrics = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
    )

    val_metrics = evaluate(
        model,
        val_loader,
        criterion,
    )

    gstats = gate_stats(
        model,
        val_loader
    )

    scheduler.step(
        val_metrics["f1"]
    )

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )

    print("\nTRAIN")

    print(
        f"Loss      : "
        f"{train_metrics['loss']:.6f}"
    )

    print(
        f"Accuracy  : "
        f"{train_metrics['accuracy']:.6f}"
    )

    print(
        f"Precision : "
        f"{train_metrics['precision']:.6f}"
    )

    print(
        f"Recall    : "
        f"{train_metrics['recall']:.6f}"
    )

    print(
        f"Macro F1  : "
        f"{train_metrics['f1']:.6f}"
    )

    print("\nVALIDATION")

    print(
        f"Loss      : "
        f"{val_metrics['loss']:.6f}"
    )

    print(
        f"Accuracy  : "
        f"{val_metrics['accuracy']:.6f}"
    )

    print(
        f"Precision : "
        f"{val_metrics['precision']:.6f}"
    )

    print(
        f"Recall    : "
        f"{val_metrics['recall']:.6f}"
    )

    print(
        f"Macro F1  : "
        f"{val_metrics['f1']:.6f}"
    )

    print(
        f"ROC-AUC   : "
        f"{val_metrics['roc_auc']:.6f}"
    )

    print(
        f"PR-AUC    : "
        f"{val_metrics['pr_auc']:.6f}"
    )

    print(
        f"LR        : "
        f"{current_lr:.8f}"
    )

    if gstats is not None:

        print("\nGATE STATS")

        print(
            f"Mean           : "
            f"{gstats['mean']:.4f}"
        )

        print(
            f"Std            : "
            f"{gstats['std']:.4f}"
        )

        print(
            f"Frac below 0.1 : "
            f"{gstats['frac_below_0.1']:.2%}"
        )

        print(
            f"Frac above 0.9 : "
            f"{gstats['frac_above_0.9']:.2%}"
        )

    history.append({

        "experiment":
            EXPERIMENT_NAME,

        "language_embedding_dim":
            LANG_EMBED_DIM,

        "gating_mode":
            GATING_MODE,

        "num_language_types":
            NUM_LANGUAGE_TYPES,

        "gemma_quantization":
            "4bit_nf4",

        "epoch":
            epoch,

        "train_loss":
            train_metrics["loss"],

        "train_accuracy":
            train_metrics["accuracy"],

        "train_precision":
            train_metrics["precision"],

        "train_recall":
            train_metrics["recall"],

        "train_f1":
            train_metrics["f1"],

        "val_loss":
            val_metrics["loss"],

        "val_accuracy":
            val_metrics["accuracy"],

        "val_precision":
            val_metrics["precision"],

        "val_recall":
            val_metrics["recall"],

        "val_f1":
            val_metrics["f1"],

        "val_roc_auc":
            val_metrics["roc_auc"],

        "val_pr_auc":
            val_metrics["pr_auc"],

        "lr":
            current_lr,

        "gate_mean":
            (
                gstats["mean"]
                if gstats is not None
                else float("nan")
            ),

        "gate_std":
            (
                gstats["std"]
                if gstats is not None
                else float("nan")
            ),

        "gate_frac_below_0.1":
            (
                gstats[
                    "frac_below_0.1"
                ]
                if gstats is not None
                else float("nan")
            ),

        "gate_frac_above_0.9":
            (
                gstats[
                    "frac_above_0.9"
                ]
                if gstats is not None
                else float("nan")
            ),
    })


    if (
        val_metrics["f1"]
        > best_val_f1
    ):

        best_val_f1 = (
            val_metrics["f1"]
        )

        best_epoch = epoch

        patience_counter = 0

        best_model_state = {

            k:
                v.detach()
                .cpu()
                .clone()

            for k, v
            in model.state_dict().items()
        }

        print(
            "\n*** NEW BEST MODEL ***"
        )

        print(
            "Best validation "
            f"Macro-F1: "
            f"{best_val_f1:.6f}"
        )

    else:

        patience_counter += 1

        print(
            f"\nNo improvement. "
            f"Patience: "
            f"{patience_counter}/"
            f"{PATIENCE}"
        )

        if (
            patience_counter
            >= PATIENCE
        ):

            print(
                "\nEarly stopping."
            )

            break


# ================================================================
# 31. RESTORE BEST MODEL
# ================================================================

print("\n" + "=" * 70)
print("RESTORING BEST MODEL")
print("=" * 70)

if best_model_state is not None:

    model.load_state_dict(
        best_model_state
    )

model.to(DEVICE)

print(
    "Best epoch:",
    best_epoch
)

print(
    "Best validation Macro-F1:",
    f"{best_val_f1:.6f}"
)


# ================================================================
# 32. FINAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION EVALUATION")
print("=" * 70)

val_results = evaluate(
    model,
    val_loader,
    criterion
)

print(
    f"Accuracy  : "
    f"{val_results['accuracy']:.6f}"
)

print(
    f"Precision : "
    f"{val_results['precision']:.6f}"
)

print(
    f"Recall    : "
    f"{val_results['recall']:.6f}"
)

print(
    f"Macro F1  : "
    f"{val_results['f1']:.6f}"
)

print(
    f"ROC-AUC   : "
    f"{val_results['roc_auc']:.6f}"
)

print(
    f"PR-AUC    : "
    f"{val_results['pr_auc']:.6f}"
)

final_gate_stats = gate_stats(
    model,
    val_loader,
    max_batches=len(val_loader)
)

if final_gate_stats is not None:

    print(
        "\nFINAL GATE STATS "
        "(full validation set)"
    )

    print(
        f"Mean           : "
        f"{final_gate_stats['mean']:.4f}"
    )

    print(
        f"Std            : "
        f"{final_gate_stats['std']:.4f}"
    )

    print(
        f"Frac below 0.1 : "
        f"{final_gate_stats['frac_below_0.1']:.2%}"
    )

    print(
        f"Frac above 0.9 : "
        f"{final_gate_stats['frac_above_0.9']:.2%}"
    )


# ================================================================
# 33. VALIDATION THRESHOLD SEARCH
# ================================================================

val_labels = (
    val_results["labels"]
)

val_probabilities = (
    val_results["probabilities"]
)

thresholds = np.arange(
    0.01,
    0.51,
    0.01
)

threshold_results = []

for threshold in thresholds:

    predictions = (
        val_probabilities
        >= threshold
    ).astype(int)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            val_labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    accuracy = accuracy_score(
        val_labels,
        predictions
    )

    threshold_results.append({

        "experiment":
            EXPERIMENT_NAME,

        "language_embedding_dim":
            LANG_EMBED_DIM,

        "gating_mode":
            GATING_MODE,

        "threshold":
            threshold,

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1,
    })


threshold_df = pd.DataFrame(
    threshold_results
)

best_threshold_row = (
    threshold_df.loc[
        threshold_df["f1"].idxmax()
    ]
)

BEST_THRESHOLD = float(
    best_threshold_row[
        "threshold"
    ]
)

print("\n" + "=" * 70)
print("VALIDATION THRESHOLD SEARCH")
print("=" * 70)

print(
    threshold_df
    .sort_values(
        "f1",
        ascending=False
    )
    .head(10)
)

print(
    "\nBest threshold:",
    BEST_THRESHOLD
)

print(
    "Best validation Macro-F1:",
    f"{best_threshold_row['f1']:.6f}"
)


# ================================================================
# 34. FINAL TEST EVALUATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_results = evaluate(
    model,
    test_loader,
    criterion
)

test_labels = (
    test_results["labels"]
)

test_probabilities = (
    test_results["probabilities"]
)

test_predictions = (
    test_probabilities
    >= BEST_THRESHOLD
).astype(int)

test_accuracy = accuracy_score(
    test_labels,
    test_predictions
)

test_precision, test_recall, test_f1, _ = (
    precision_recall_fscore_support(
        test_labels,
        test_predictions,
        average="macro",
        zero_division=0,
    )
)

try:

    test_roc_auc = roc_auc_score(
        test_labels,
        test_probabilities
    )

except ValueError:

    test_roc_auc = float("nan")


try:

    test_pr_auc = average_precision_score(
        test_labels,
        test_probabilities
    )

except ValueError:

    test_pr_auc = float("nan")


print(
    f"Accuracy  : "
    f"{test_accuracy:.6f}"
)

print(
    f"Precision : "
    f"{test_precision:.6f}"
)

print(
    f"Recall    : "
    f"{test_recall:.6f}"
)

print(
    f"Macro F1  : "
    f"{test_f1:.6f}"
)

print(
    f"ROC-AUC   : "
    f"{test_roc_auc:.6f}"
)

print(
    f"PR-AUC    : "
    f"{test_pr_auc:.6f}"
)

print(
    f"Threshold : "
    f"{BEST_THRESHOLD:.2f}"
)


# ================================================================
# 35. CLASSIFICATION REPORT / CONFUSION MATRIX
# ================================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(

        test_labels,

        test_predictions,

        target_names=[
            "Not offensive",
            "Offensive"
        ],

        digits=6,

        zero_division=0,
    )
)


print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(
    confusion_matrix(
        test_labels,
        test_predictions
    )
)


# ================================================================
# 35B. BOOTSTRAP CONFIDENCE INTERVALS ON TEST SET
# ================================================================
# Reuses test_labels / test_predictions / test_probabilities computed
# in section 34 -- no extra forward passes through the model.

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

test_boot_report_str = format_bootstrap_classification_report(
    test_boot_result,
    n_boot=N_BOOTSTRAP,
    digits=5,
)

print(
    "\nBootstrap classification report "
    "(point | mean +/- std | 95% CI), 5 digits:"
)

print(test_boot_report_str)

print("\n" + "-" * 70)

print(
    "Bootstrap metrics, one per line "
    "(point | mean +/- std | 95% CI), 5 digits:"
)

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


# ================================================================
# 36. SAVE HISTORY / THRESHOLD RESULTS / MODEL
# ================================================================
# (OUTPUT_DIR is defined at the top of the script, in the PATHS section)

history_df = pd.DataFrame(
    history
)

history_path = (
    OUTPUT_DIR
    + f"{EXPERIMENT_NAME}"
    + "_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)

print(
    "\nTraining history saved:",
    history_path
)


threshold_path = (
    OUTPUT_DIR
    + f"{EXPERIMENT_NAME}"
    + "_threshold_results.csv"
)

threshold_df.to_csv(
    threshold_path,
    index=False
)

print(
    "Threshold results saved:",
    threshold_path
)


model_path = (
    OUTPUT_DIR
    + f"{EXPERIMENT_NAME}.pt"
)


torch.save(

    {

        "model_state_dict":
            model.state_dict(),

        "best_epoch":
            best_epoch,

        "best_val_f1":
            best_val_f1,

        "best_threshold":
            BEST_THRESHOLD,

        "language_categories":
            LANGUAGE_NAMES,

        "final_gate_stats":
            final_gate_stats,

        "config": {

            "experiment_name":
                EXPERIMENT_NAME,

            "bge_model":
                BGE_MODEL,

            "gemma_model":
                GEMMA_MODEL,

            "gemma_quantization":
                "4bit",

            "gemma_quant_type":
                "nf4",

            "gemma_double_quant":
                True,

            "gemma_compute_dtype":
                str(COMPUTE_DTYPE),

            "bge_hidden_size":
                BGE_HIDDEN_SIZE,

            "gemma_hidden_size":
                GEMMA_HIDDEN_SIZE,

            "language_embedding_dim":
                LANG_EMBED_DIM,

            "num_language_types":
                NUM_LANGUAGE_TYPES,

            "bge_projected_dim":
                BGE_PROJECTED_DIM,

            "gemma_projected_dim":
                GEMMA_PROJECTED_DIM,

            "num_attention_heads":
                NUM_ATTENTION_HEADS,

            "fusion_dim":
                FUSION_DIM,

            "classifier_hidden":
                CLASSIFIER_HIDDEN,

            "num_classes":
                NUM_CLASSES,

            "gating_mode":
                GATING_MODE,

            "gate_bias_init":
                GATE_BIAS_INIT,
        },
    },

    model_path,
)


print(
    "\nModel saved:",
    model_path
)


# ================================================================
# 37. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(
    "Experiment:",
    EXPERIMENT_NAME
)

print(
    "Language embedding dimension:",
    LANG_EMBED_DIM
)

print(
    "Gating mode:",
    GATING_MODE
)

print(
    "Num language types:",
    NUM_LANGUAGE_TYPES
)

print(
    "Gemma quantization:",
    "4-bit NF4"
)

print(
    "Gemma compute dtype:",
    COMPUTE_DTYPE
)

print(
    "Training:",
    len(train_df)
)

print(
    "Validation:",
    len(val_df)
)

print(
    "Test:",
    len(test_df)
)

print(
    "BGE dimension:",
    BGE_HIDDEN_SIZE
)

print(
    "Gemma dimension:",
    GEMMA_HIDDEN_SIZE
)

print(
    "Best epoch:",
    best_epoch
)

print(
    "Best validation Macro-F1:",
    f"{best_val_f1:.6f}"
)

print(
    "Test Accuracy:",
    f"{test_accuracy:.6f}"
)

print(
    "Test Macro-F1:",
    f"{test_f1:.6f}"
)

print(
    "Test ROC-AUC:",
    f"{test_roc_auc:.6f}"
)

print(
    "Test PR-AUC:",
    f"{test_pr_auc:.6f}"
)

print(
    "Selected threshold:",
    f"{BEST_THRESHOLD:.2f}"
)


if final_gate_stats is not None:

    print(
        "\nFinal gate stats:"
    )

    print(
        f"  Mean           : "
        f"{final_gate_stats['mean']:.4f}"
    )

    print(
        f"  Std            : "
        f"{final_gate_stats['std']:.4f}"
    )

    print(
        f"  Frac below 0.1 : "
        f"{final_gate_stats['frac_below_0.1']:.2%}"
    )

    print(
        f"  Frac above 0.9 : "
        f"{final_gate_stats['frac_above_0.9']:.2%}"
    )


print(
    "\nLanguage categories:"
)

for idx, name in LANGUAGE_NAMES.items():

    print(
        f"  {idx}: {name}"
    )


print("\n" + "=" * 70)

print(
    f"SINHALA LANGUAGE EMBEDDING DIMENSION "
    f"{LANG_EMBED_DIM} "
    f"GATING MODE {GATING_MODE} "
    f"(8-WAY LANG SPLIT) "
    f"(4-BIT GEMMA NF4) "
    f"EXPERIMENT COMPLETE"
)

print("=" * 70)


# ================================================================
# 38. ABLATION: APPEND RESULT ROW TO SHARED SUMMARY CSV
# ================================================================
# run_ablation_v2.py points ABLATION_SUMMARY_CSV at one shared
# file so every stage's headline numbers land in a single
# comparison table. No-op path (still writes, just to a default
# file) when this script is run manually outside the driver.

ABLATION_SUMMARY_CSV = os.environ.get(
    "ABLATION_SUMMARY_CSV",
    os.path.join(OUTPUT_ROOT, "ablation_summary.csv"),
)

os.makedirs(
    os.path.dirname(ABLATION_SUMMARY_CSV),
    exist_ok=True,
)

_remap_description = "; ".join(
    f"{LANGUAGE_NAMES[i]}->{LANGUAGE_NAMES[CATEGORY_REMAP[i]]}"
    for i in range(NUM_LANGUAGE_TYPES)
    if CATEGORY_REMAP[i] != i
)

if not _remap_description:
    _remap_description = "none (full 8-way, original model)"

summary_row = {
    "stage_name": STAGE_NAME,
    "experiment_name": EXPERIMENT_NAME,
    "num_distinct_types": len(set(CATEGORY_REMAP)),
    "merges_and_folds": _remap_description,
    "train_n": len(train_df),
    "val_n": len(val_df),
    "test_n": len(test_df),
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_val_f1,
    "test_accuracy": test_accuracy,
    "test_macro_f1": test_f1,
    "test_roc_auc": test_roc_auc,
    "test_pr_auc": test_pr_auc,
    "selected_threshold": BEST_THRESHOLD,
    "model_path": model_path,
    "log_path": LOG_PATH,
}

summary_row_df = pd.DataFrame([summary_row])

if os.path.exists(ABLATION_SUMMARY_CSV):

    summary_row_df.to_csv(
        ABLATION_SUMMARY_CSV,
        mode="a",
        header=False,
        index=False,
    )

else:

    summary_row_df.to_csv(
        ABLATION_SUMMARY_CSV,
        mode="w",
        header=True,
        index=False,
    )

print(
    "\nAblation summary row appended:",
    ABLATION_SUMMARY_CSV,
)
# ================================================================
# ABLATION DRIVER (v2 -- grouped categories)
# ================================================================
# Runs gemma_sinhala_ablation_v2_worker.py once per ablation stage.
#
# Unlike the first ablation, here English and Romanized Sinhala
# (Latin) are treated as ONE merged type all the way through
# Types 3-7, and only split apart into two separate types at
# Types 8 (which is then identical to the original, unmodified
# 8-way model). Categories not yet introduced at a given stage are
# folded into OTHER, same idea as before.
#
# Run order (as requested): Types 7 first, then Types 3, 4, 5, 6,
# 8 in sequence. Edit STAGE_ORDER below if you want a different
# order later.
#
# Usage:
#   python run_ablation_v2.py
# ================================================================

import os
import subprocess
import sys
import time

import pandas as pd


# ================================================================
# CONFIG
# ================================================================

WORKER_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "gemma_sinhala_ablation_v2_worker.py",
)

# TODO(Tharani): confirm/replace this with the real CSV path.
DATA_PATH = os.environ.get(
    "ABLATION_DATA_PATH",
    "/home/cse_g3/nlp/data/sentence-level-annotation.csv",
)

OUTPUT_ROOT = os.environ.get(
    "ABLATION_OUTPUT_ROOT",
    "/home/cse_g3/Tharani/nlp/gemma-sinhala-ablation-v2-grouped",
)

SUMMARY_CSV = os.path.join(
    OUTPUT_ROOT,
    "ablation_summary.csv",
)

# Category indices, matching LANG_* constants in the worker script:
#   0 SINHALA, 1 ENGLISH, 2 ROMANIZED_SINHALA,
#   3 SINHALA_LATIN_MIXED, 4 NUMERIC, 5 EMOJI,
#   6 PUNCT_SYMBOL, 7 OTHER

SINHALA, ENGLISH, ROMANIZED_SINHALA = 0, 1, 2
SINHALA_LATIN_MIXED, NUMERIC, EMOJI = 3, 4, 5
PUNCT_SYMBOL, OTHER = 6, 7


def build_remap(standalone_categories):
    """
    standalone_categories: the set of category indices that get
    their own slot at this stage (SINHALA/ENGLISH/OTHER are always
    the permanent base; ENGLISH's slot stands in for the merged
    English+Romanized-Sinhala group). Everything else not yet
    introduced folds into OTHER; ROMANIZED_SINHALA folds into
    ENGLISH's slot unless it's been given its own standalone slot
    (Types 8 only).
    """

    remap = [OTHER] * 8
    remap[SINHALA] = SINHALA
    remap[ENGLISH] = ENGLISH
    remap[OTHER] = OTHER

    # Romanized Sinhala: merged into English unless standalone
    remap[ROMANIZED_SINHALA] = (
        ROMANIZED_SINHALA
        if ROMANIZED_SINHALA in standalone_categories
        else ENGLISH
    )

    for cat in (
        SINHALA_LATIN_MIXED,
        NUMERIC,
        EMOJI,
        PUNCT_SYMBOL,
    ):
        remap[cat] = (
            cat if cat in standalone_categories else OTHER
        )

    return remap


STAGE_DEFINITIONS = {
    # "Types N" -> (stage_name, set of standalone categories
    #               beyond the permanent SINHALA/ENGLISH/OTHER base)
    "types3": (
        "types3_sinhala_englishromanized_other",
        set(),
    ),
    "types4": (
        "types4_add_sinhala_latin_mixed",
        {SINHALA_LATIN_MIXED},
    ),
    "types5": (
        "types5_add_numeric",
        {SINHALA_LATIN_MIXED, NUMERIC},
    ),
    "types6": (
        "types6_add_emoji",
        {SINHALA_LATIN_MIXED, NUMERIC, EMOJI},
    ),
    "types7": (
        "types7_add_punct_symbol",
        {SINHALA_LATIN_MIXED, NUMERIC, EMOJI, PUNCT_SYMBOL},
    ),
    "types8": (
        "types8_full_original_split_english_romanized",
        {
            SINHALA_LATIN_MIXED, NUMERIC, EMOJI, PUNCT_SYMBOL,
            ROMANIZED_SINHALA,  # splits apart from English here
        },
    ),
}

# Requested run order: Types 7 first, then 3, 4, 5, 6, 8.
STAGE_ORDER = ["types7", "types3", "types4", "types5", "types6", "types8"]

STAGES = [
    (STAGE_DEFINITIONS[key][0], build_remap(STAGE_DEFINITIONS[key][1]))
    for key in STAGE_ORDER
]


# ================================================================
# RUN EACH STAGE
# ================================================================

def run_stage(stage_name, remap):

    print("\n" + "=" * 70)
    print(f"ABLATION STAGE: {stage_name}")
    print(f"Category remap (index -> target index): {remap}")
    print("=" * 70)

    env = os.environ.copy()

    env["ABLATION_STAGE_NAME"] = stage_name
    env["ABLATION_CATEGORY_REMAP"] = ",".join(str(x) for x in remap)
    env["ABLATION_DATA_PATH"] = DATA_PATH
    env["ABLATION_OUTPUT_DIR"] = os.path.join(
        OUTPUT_ROOT,
        stage_name,
    )
    env["ABLATION_SUMMARY_CSV"] = SUMMARY_CSV

    start = time.time()

    result = subprocess.run(
        [sys.executable, WORKER_SCRIPT],
        env=env,
    )

    elapsed_minutes = (time.time() - start) / 60.0

    if result.returncode != 0:

        print(
            f"\n!!! STAGE {stage_name} FAILED "
            f"(exit code {result.returncode}) "
            f"after {elapsed_minutes:.1f} min -- stopping ablation.\n"
        )

        sys.exit(result.returncode)

    print(
        f"\nStage {stage_name} finished in "
        f"{elapsed_minutes:.1f} min."
    )


def main():

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # Fresh summary file for this ablation run (each stage appends
    # its own row as it finishes).
    if os.path.exists(SUMMARY_CSV):
        os.remove(SUMMARY_CSV)

    for stage_name, remap in STAGES:
        run_stage(stage_name, remap)

    print("\n" + "=" * 70)
    print("ABLATION COMPLETE")
    print("=" * 70)

    if os.path.exists(SUMMARY_CSV):

        df = pd.read_csv(SUMMARY_CSV)

        cols = [
            "stage_name",
            "num_distinct_types",
            "merges_and_folds",
            "test_accuracy",
            "test_macro_f1",
            "test_roc_auc",
            "test_pr_auc",
        ]

        print("\nSummary (also saved to", SUMMARY_CSV, "):\n")
        print(df[cols].to_string(index=False))

    else:

        print(
            "\nWARNING: no summary CSV was produced at",
            SUMMARY_CSV,
        )


if __name__ == "__main__":
    main()

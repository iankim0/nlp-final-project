"""Shared settings for every notebook. Change values here, not inside notebooks."""

import os

# Models
# Llama models are gated: each person must accept the license on the model's
# Hugging Face page and add an access token as the Colab secret HF_TOKEN.
MODEL_NAME = "meta-llama/Llama-3.2-3B"    # watermarked generator (base model, fits a T4 in fp16)
ORACLE_MODEL_NAME = "meta-llama/Llama-3.1-8B"  # scores perplexity of attacked text
ORACLE_LOAD_IN_4BIT = True                # 8B only fits a T4 in 4 bit; scoring only, so the small precision loss is fine
MLM_MODEL_NAME = "roberta-base"           # synonym substitution attack
PARAPHRASE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"  # paraphrase attack
BERTSCORE_MODEL = "roberta-large"         # bert_score's default English model

# Watermark (KGW, Kirchenbauer et al. 2023)
# Every (gamma, delta) pair below gets its own watermarked generation.
GAMMAS = [0.25, 0.5]         # fraction of the vocabulary that is green
DELTAS = [1.0, 2.0, 4.0]     # logit bias added to green tokens
WATERMARK_SETTINGS = [(g, d) for g in GAMMAS for d in DELTAS]
SEEDING_SCHEME = "simple_1"  # green list seeded by the previous token only
HASH_KEY = 15485863          # library default; detection must use the same key
IGNORE_REPEATED_BIGRAMS = False  # False matches the plain z score formula in the README
Z_THRESHOLD = 4.0            # placeholder; per length thresholds are calibrated later
TARGET_FPR = 0.01            # false positive rate used for calibration

# Data
DATASET_NAME = "allenai/c4"
DATASET_CONFIG = "realnewslike"
DATASET_SPLIT = "validation"
PROMPT_TOKENS = 100          # prompt = first 100 tokens of a C4 article
N_PROMPTS = 500              # total prompts for the full run
SMOKE_TEST_PROMPTS = 10      # prompts for a quick end to end check

# Lengths (tokens). Generate once at the longest length, then truncate.
LENGTHS = [25, 50, 100, 200, 400]
MAX_NEW_TOKENS = max(LENGTHS)

# Sampling
BATCH_SIZE = 16
TEMPERATURE = 0.7
TOP_K = 0                    # 0 disables top k, so this is plain multinomial sampling
TOP_P = 1.0
SEED = 1234

# Attacks. Strength means:
#   random_edit: fraction of tokens hit by a random insert, delete or substitute
#   char_edit:   fraction of words given one typo (swap, delete, insert or replace a letter)
#   synonym:     fraction of words replaced by a masked LM's top suggestion
#   dilution:    fraction of the final text that is human written, interleaved in chunks
#   paraphrase:  no strength; the whole text is rewritten by PARAPHRASE_MODEL_NAME
EDIT_FRACTIONS = [0.05, 0.1, 0.2, 0.3, 0.5]
DILUTION_RATIOS = [0.25, 0.5, 0.75]
ATTACKS = {
    "random_edit": EDIT_FRACTIONS,
    "char_edit": EDIT_FRACTIONS,
    "synonym": EDIT_FRACTIONS,
    "dilution": DILUTION_RATIOS,
    "paraphrase": [None],
}
DILUTION_CHUNK_TOKENS = 50   # interleave watermarked and human text in chunks of about this size
SYNONYM_ROUND_FRAC = 0.1     # mask at most this fraction of words per masked LM pass

# Scoring
MLM_BATCH_SIZE = 64
PARAPHRASE_BATCH_SIZE = 32
BERTSCORE_BATCH_SIZE = 64
PPL_BATCH_SIZE = 8
PPL_N_PROMPTS = 100          # perplexity is slow with the 8B model, so score only the first 100 prompts

# Paths. On Colab everything lives on Google Drive so a disconnect loses nothing.
# Both paths can be overridden with environment variables when running locally.
IN_COLAB = os.path.exists("/content")
_REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVE_DIR = os.environ.get(
    "NLP_DATA_DIR",
    "/content/drive/MyDrive/nlp-final-project" if IN_COLAB else os.path.join(_REPO_DIR, "results"),
)
WATERMARK_LIB_DIR = os.environ.get(
    "WATERMARK_LIB_DIR",
    "/content/lm-watermarking" if IN_COLAB else os.path.join(os.path.dirname(_REPO_DIR), "lm-watermarking"),
)
PROMPTS_PATH = os.path.join(DRIVE_DIR, "prompts.jsonl")          # prompt + human continuation
GENERATIONS_PATH = os.path.join(DRIVE_DIR, "generations.jsonl")  # model continuations
ATTACKS_DIR = os.path.join(DRIVE_DIR, "attacks")   # attacked texts, one file per attack
SCORES_DIR = os.path.join(DRIVE_DIR, "scores")     # BERTScore and perplexity, saved as they are computed
CALIBRATION_PATH = os.path.join(DRIVE_DIR, "calibration.csv")
RESULTS_PATH = os.path.join(DRIVE_DIR, "results.csv")

"""Builds the KGW watermark processor and detector with the settings in config.py.

Every notebook should get these objects from here so generation and detection
always use identical parameters.

Important: the green lists come from torch.randperm with a seeded generator, and
CUDA and CPU generators give different permutations for the same seed. Text
generated on a GPU must be detected on a GPU (and CPU on CPU), or the detector
will see random green lists and report z near 0.
"""

import sys

import torch

from . import config


def _import_lib():
    if config.WATERMARK_LIB_DIR not in sys.path:
        sys.path.insert(0, config.WATERMARK_LIB_DIR)
    import watermark_processor  # from github.com/jwkirchenbauer/lm-watermarking

    return watermark_processor


def _vocab(tokenizer):
    return list(tokenizer.get_vocab().values())


def make_processor(tokenizer, gamma, delta):
    lib = _import_lib()
    return lib.WatermarkLogitsProcessor(
        vocab=_vocab(tokenizer),
        gamma=gamma,
        delta=delta,
        seeding_scheme=config.SEEDING_SCHEME,
        hash_key=config.HASH_KEY,
    )


def make_detector(tokenizer, device, gamma):
    """Detection only depends on gamma; delta changes how many green tokens appear, not which ones are green."""
    lib = _import_lib()
    return lib.WatermarkDetector(
        vocab=_vocab(tokenizer),
        gamma=gamma,
        seeding_scheme=config.SEEDING_SCHEME,
        hash_key=config.HASH_KEY,
        device=device,
        tokenizer=tokenizer,
        z_threshold=config.Z_THRESHOLD,
        normalizers=[],
        ignore_repeated_bigrams=config.IGNORE_REPEATED_BIGRAMS,
    )


def detect_ids(detector, token_ids):
    """Score a list of token ids (no BOS). Returns the library's score dict."""
    ids = torch.tensor(token_ids, dtype=torch.long, device=detector.device)
    return detector.detect(tokenized_text=ids)


def z_by_length(detector, token_ids, lengths):
    """z score of each prefix token_ids[:L], computed from one pass over the full sequence.

    The first token has no previous token inside the sequence, so a prefix of
    L tokens scores L - 1 of them, same as the library.
    """
    ids = torch.tensor(token_ids, dtype=torch.long, device=detector.device)
    mask = detector.detect(tokenized_text=ids, return_green_token_mask=True)["green_token_mask"]
    out = {}
    for L in lengths:
        T = min(L, len(token_ids)) - 1
        out[L] = detector._compute_z_score(sum(mask[:T]), T)
    return out


def detect_text(detector, text):
    """Score raw text. Attacked text goes through here, since attacks work on strings."""
    return detector.detect(text=text)

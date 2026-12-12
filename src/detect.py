"""Batch watermark detection that gives the same z scores as the library's WatermarkDetector.

The library recomputes a 128k vocabulary shuffle for every scored token, which is far
too slow for hundreds of thousands of attacked texts. With the simple_1 scheme the green
list depends only on the previous token, so here every (previous, current) token pair of
every text is grouped by the previous token and each distinct previous token is shuffled
once. The shuffle calls are identical to the library's (same generator, seed and size),
which tests/test_detect.py checks.

As in the library, the device matters: CUDA and CPU shuffles differ, so detect on the
same kind of device the text was generated on.
"""

import numpy as np
import torch

from . import config


def green_ranks(id_lists, vocab_size, device):
    """Position of every scored token in the shuffle seeded by its previous token.

    Returns (ranks, text_index, T): one entry of ranks and text_index per scored token, and
    T[i] = number of scored tokens in text i (its length minus 1). A token is green for
    gamma when its rank < int(vocab_size * gamma), which is the library's green list.
    """
    T = np.array([max(len(ids) - 1, 0) for ids in id_lists], dtype=np.int64)
    if T.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), T
    prev = np.concatenate([np.asarray(ids[:-1], dtype=np.int64) for ids in id_lists if len(ids) > 1])
    cur = np.concatenate([np.asarray(ids[1:], dtype=np.int64) for ids in id_lists if len(ids) > 1])
    text_index = np.repeat(np.arange(len(id_lists)), T)

    order = np.argsort(prev, kind="stable")
    prev_sorted = prev[order]
    uniq, starts = np.unique(prev_sorted, return_index=True)
    ends = np.append(starts[1:], len(prev_sorted))

    cur_sorted = torch.as_tensor(cur[order], device=device)
    ranks_sorted = torch.empty_like(cur_sorted)
    gen = torch.Generator(device=device)
    arange = torch.arange(vocab_size, device=device)
    inverse = torch.empty(vocab_size, dtype=torch.long, device=device)
    for u, s, e in zip(uniq.tolist(), starts.tolist(), ends.tolist()):
        gen.manual_seed(config.HASH_KEY * u)
        perm = torch.randperm(vocab_size, device=device, generator=gen)
        inverse[perm] = arange
        ranks_sorted[s:e] = inverse[cur_sorted[s:e]]

    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = ranks_sorted.cpu().numpy()
    return ranks, text_index, T


def z_scores(id_lists, gammas, vocab_size, device):
    """{gamma: array of z scores, one per text}. Texts with fewer than 2 tokens get NaN."""
    ranks, text_index, T = green_ranks(id_lists, vocab_size, device)
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for g in gammas:
            green = np.bincount(text_index, weights=ranks < int(vocab_size * g), minlength=len(id_lists))
            z = (green - g * T) / np.sqrt(T * g * (1 - g))
            z[T < 1] = np.nan
            out[g] = z
    return out


def vocab_size_of(tokenizer):
    """The vocabulary size the library uses: len(tokenizer.get_vocab())."""
    return len(tokenizer.get_vocab())

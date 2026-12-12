"""Check that src.detect gives exactly the library's z scores.

Run from the repo root:  python -m pytest tests  (or python tests/test_detect.py)
Set TEST_TOKENIZER to use another tokenizer, e.g. an ungated copy of the Llama 3 tokenizer.
"""

import os
import random
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config  # noqa: E402
from src.detect import vocab_size_of, z_scores  # noqa: E402
from src.watermark import detect_ids, make_detector, make_processor  # noqa: E402


def test_matches_library():
    tok = AutoTokenizer.from_pretrained(os.environ.get("TEST_TOKENIZER", config.MODEL_NAME))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V = vocab_size_of(tok)
    rng = random.Random(0)
    texts = [[rng.randrange(V) for _ in range(n)] for n in (2, 5, 30, 120)]
    texts.append([rng.choice([10, 20, 30]) for _ in range(60)])  # many repeated pairs

    # also a watermarked looking sequence: always pick a green token for the previous one
    proc = make_processor(tok, 0.25, 2.0)
    proc.rng = torch.Generator(device=device)
    seq = [rng.randrange(V)]
    for _ in range(80):
        seq.append(int(proc._get_greenlist_ids(torch.tensor(seq, device=device))[0]))
    texts.append(seq)

    for gamma in (0.25, 0.5):
        det = make_detector(tok, device, gamma)
        ours = z_scores(texts, [gamma], V, device)[gamma]
        for ids, z in zip(texts, ours):
            lib = detect_ids(det, ids)["z_score"]
            assert abs(lib - z) < 1e-9, (gamma, len(ids), lib, z)
    assert ours[-1] > 8  # the all green sequence is detected (gamma 0.5 here)


if __name__ == "__main__":
    test_matches_library()
    print("ok")

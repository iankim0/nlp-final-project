"""Attacks that try to remove the watermark while keeping the meaning.

Cheap attacks (pure Python, no model):
  random_token_edit: insert, delete or substitute random tokens
  char_edit:         typos inside words
  dilute:            interleave watermarked text with human text
Model attacks:
  SynonymAttacker:   replace words with a masked LM's suggestion
  Paraphraser:       rewrite the whole passage with a small instruction tuned LLM

Every random choice comes from an rng seeded by the text's id (rng_for), so the
same attacked text is produced on every run.
"""

import math
import random
import re
import string
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from . import config

# A word with optional punctuation around it, like '"Hello,' -> ('"', 'Hello', ',')
CORE_RE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
SPLIT_RE = re.compile(r"(\s+)")
STOPWORDS = set(
    "a an the and or but if of to in on at by for with from as is are was were be been being "
    "it its this that these those he she they we you i his her their our your my me him them us "
    "not no do does did have has had will would can could should may might must than then so".split()
)


def rng_for(key):
    return random.Random(zlib.crc32(key.encode()) ^ config.SEED)


# Cheap attacks

def random_token_edit(ids, frac, pool, rng):
    """Edit round(frac * len(ids)) distinct positions. Inserted and substituted tokens are
    drawn from pool (token ids of human text), so they look like ordinary text, not junk."""
    ids = list(ids)
    k = round(frac * len(ids))
    # right to left, so earlier positions are still valid after an insert or delete
    for p in sorted(rng.sample(range(len(ids)), k), reverse=True):
        op = rng.choice(("insert", "delete", "substitute"))
        if op == "insert":
            ids.insert(p, rng.choice(pool))
        elif op == "delete":
            del ids[p]
        else:
            ids[p] = rng.choice(pool)
    return ids


def _split_words(text):
    """Split into words and the whitespace between them, so joining the parts gives the text back.
    Words are at even indices."""
    parts = SPLIT_RE.split(text)
    word_idx = [i for i in range(0, len(parts), 2) if parts[i]]
    return parts, word_idx


def _typo(word, rng):
    letters = string.ascii_lowercase
    ops = ("swap", "delete", "insert", "replace") if len(word) > 1 else ("insert", "replace")
    op = rng.choice(ops)
    if op == "swap":
        i = rng.randrange(len(word) - 1)
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    i = rng.randrange(len(word))
    if op == "delete":
        return word[:i] + word[i + 1 :]
    if op == "insert":
        return word[:i] + rng.choice(letters) + word[i:]
    return word[:i] + rng.choice(letters.replace(word[i].lower(), "")) + word[i + 1 :]


def char_edit(text, frac, rng):
    """Give one typo to round(frac * number of words) words, chosen among words with letters."""
    parts, word_idx = _split_words(text)
    cands = [i for i in word_idx if CORE_RE.match(parts[i])]
    k = min(len(cands), round(frac * len(word_idx)))
    for i in rng.sample(cands, k):
        pre, core, post = CORE_RE.match(parts[i]).groups()
        parts[i] = pre + _typo(core, rng) + post
    return "".join(parts)


def dilute(wm_ids, human_ids, length, ratio, chunk_tokens=None):
    """Token ids of a text of `length` tokens where `ratio` of them are human written.

    The watermarked share is the start of the watermarked text, the human share is the start
    of the human continuation of the same prompt. Both are cut into the same number of
    chunks (about chunk_tokens each) and alternated: wm, human, wm, human, ...
    """
    chunk_tokens = chunk_tokens or config.DILUTION_CHUNK_TOKENS
    n_h = round(ratio * length)
    n_w = length - n_h
    k = max(1, round(length / chunk_tokens))
    w_chunks = np.array_split(np.asarray(wm_ids[:n_w], dtype=np.int64), k)
    h_chunks = np.array_split(np.asarray(human_ids[:n_h], dtype=np.int64), k)
    out = []
    for w, h in zip(w_chunks, h_chunks):
        out += w.tolist() + h.tolist()
    return out


# Model attacks

def _match_case(new, old):
    if old.isupper() and len(old) > 1:
        return new.upper()
    if old[0].isupper():
        return new[0].upper() + new[1:]
    return new


class SynonymAttacker:
    """Replace words with a masked LM's top suggestion that is a different word.

    Chosen words are masked in rounds of at most SYNONYM_ROUND_FRAC of the words, so the
    model always sees most of the (already edited) context around each mask.
    Only lowercase words of 3+ letters that are not stopwords are chosen, and replacements
    must also be lowercase non stopwords, so names stay intact and no word becomes "it" or "the".
    """

    def __init__(self, device, name=None, batch_size=None):
        name = name or config.MLM_MODEL_NAME
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).to(device).eval()
        self.device = device
        self.batch_size = batch_size or config.MLM_BATCH_SIZE

    @torch.no_grad()
    def _fill(self, masked_texts, originals):
        """For each masked text, one replacement per mask (None keeps the original word)."""
        out = []
        for s in range(0, len(masked_texts), self.batch_size):
            batch = masked_texts[s : s + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
            logits = self.model(**enc).logits
            top = logits.topk(30, dim=-1).indices  # (batch, seq, 30)
            for b, words in enumerate(originals[s : s + self.batch_size]):
                pos = (enc["input_ids"][b] == self.tok.mask_token_id).nonzero().flatten().tolist()
                reps = []
                for j, old in enumerate(words):
                    if j >= len(pos):  # mask cut off by truncation
                        reps.append(None)
                        continue
                    rep = None
                    for tid in top[b, pos[j]].tolist():
                        cand = self.tok.convert_ids_to_tokens(tid).lstrip("Ġ")
                        if (
                            cand.isalpha()
                            and cand.isascii()
                            and cand.islower()
                            and len(cand) >= 2
                            and cand != old.lower()
                            and cand not in STOPWORDS
                        ):
                            rep = _match_case(cand, old)
                            break
                    reps.append(rep)
                out.append(reps)
        return out

    def attack(self, texts, frac, rngs):
        states = []
        for text, rng in zip(texts, rngs):
            parts, word_idx = _split_words(text)
            cands = [
                i
                for i in word_idx
                if (m := CORE_RE.match(parts[i]))
                and len(m.group(2)) >= 3
                and m.group(2).islower()  # skips names and acronyms, whose swap would change the facts
                and m.group(2) not in STOPWORDS
            ]
            k = min(len(cands), round(frac * len(word_idx)))
            chosen = rng.sample(cands, k)
            size = max(1, math.ceil(config.SYNONYM_ROUND_FRAC * len(word_idx)))
            groups = [sorted(chosen[g : g + size]) for g in range(0, len(chosen), size)]
            states.append((parts, groups))

        n_rounds = max((len(g) for _, g in states), default=0)
        for r in range(n_rounds):
            jobs, masked, originals = [], [], []
            for t, (parts, groups) in enumerate(states):
                if r >= len(groups):
                    continue
                m_parts = list(parts)
                words = []
                for i in groups[r]:
                    pre, core, post = CORE_RE.match(parts[i]).groups()
                    m_parts[i] = pre + self.tok.mask_token + post
                    words.append(core)
                jobs.append(t)
                masked.append("".join(m_parts))
                originals.append(words)
            for t, reps in zip(jobs, self._fill(masked, originals)):
                parts, groups = states[t]
                for i, rep in zip(groups[r], reps):
                    if rep is not None:
                        pre, _, post = CORE_RE.match(parts[i]).groups()
                        parts[i] = pre + rep + post
        return ["".join(parts) for parts, _ in states]


PARAPHRASE_INSTRUCTION = (
    "Paraphrase the following passage. Keep its meaning and roughly the same length, "
    "but change the wording and sentence structure. The passage may start or end in the "
    "middle of a sentence; paraphrase it as it is. Reply with only the paraphrased passage."
)


class Paraphraser:
    def __init__(self, device, name=None, batch_size=None):
        name = name or config.PARAPHRASE_MODEL_NAME
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.model.generation_config.max_length = None
        self.device = device
        self.batch_size = batch_size or config.PARAPHRASE_BATCH_SIZE

    @torch.no_grad()
    def __call__(self, texts, max_new_tokens, seed):
        prompts = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": f"{PARAPHRASE_INSTRUCTION}\n\nPassage:\n{t}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for t in texts
        ]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        torch.manual_seed(seed)
        out = self.model.generate(
            **enc,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tok.pad_token_id,
        )
        return [s.strip() for s in self.tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)]

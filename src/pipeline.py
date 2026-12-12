"""Glue for 02_attack_detect: builds every text to score, runs each stage with resume, and
assembles results.csv.

Every text is a record:
  id, prompt_id, source (wm / nowm / human), gamma, delta, length, attack, strength, text
Watermarked texts carry the (gamma, delta) they were generated with. Unwatermarked model
text and human text are the negatives used for calibration; they are never attacked and
have no gamma or delta (detection scores them under every gamma).
"""

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from . import config
from .attacks import char_edit, dilute, random_token_edit, rng_for
from .detect import vocab_size_of, z_scores
from .generate import append_jsonl, read_jsonl


def text_id(prompt_id, source, gamma, delta, length, attack, strength):
    return f"{prompt_id}|{source}|{gamma}|{delta}|{length}|{attack}|{strength}"


def _record(prompt_id, source, gamma, delta, length, attack, strength, text):
    return {
        "id": text_id(prompt_id, source, gamma, delta, length, attack, strength),
        "prompt_id": prompt_id,
        "source": source,
        "gamma": gamma,
        "delta": delta,
        "length": length,
        "attack": attack,
        "strength": strength,
        "text": text,
    }


class Corpus:
    """Prompts and generations from 01_generate, indexed for the attack stages."""

    def __init__(self, prompts_path, generations_path, tokenizer):
        self.tok = tokenizer
        self.prompts = {p["prompt_id"]: p for p in read_jsonl(prompts_path)}
        self.wm_ids, self.nowm_ids = {}, {}
        for g in read_jsonl(generations_path):
            if g["source"] == "wm":
                self.wm_ids[(g["prompt_id"], g["gamma"], g["delta"])] = g["ids"]
            else:
                self.nowm_ids[g["prompt_id"]] = g["ids"]
        # pool of ordinary tokens for the random edit attack: every human continuation token
        self.pool = [t for p in self.prompts.values() for t in p["human_ids"]]

    def base_records(self):
        """Unattacked texts at every length: watermarked ones and the negatives."""
        out = []
        for (pid, g, d), ids in sorted(self.wm_ids.items()):
            for L in config.LENGTHS:
                out.append(_record(pid, "wm", g, d, L, "none", None, self.tok.decode(ids[:L])))
        for pid in sorted(self.prompts):
            for L in config.LENGTHS:
                out.append(_record(pid, "human", None, None, L, "none", None, self.tok.decode(self.prompts[pid]["human_ids"][:L])))
                if pid in self.nowm_ids:
                    out.append(_record(pid, "nowm", None, None, L, "none", None, self.tok.decode(self.nowm_ids[pid][:L])))
        return out

    def cheap_attack_records(self, base):
        """random_edit, char_edit and dilution of every watermarked base text."""
        out = []
        for b in base:
            if b["source"] != "wm":
                continue
            pid, g, d, L = b["prompt_id"], b["gamma"], b["delta"], b["length"]
            wm = self.wm_ids[(pid, g, d)][:L]
            for s in config.ATTACKS["random_edit"]:
                rec = _record(pid, "wm", g, d, L, "random_edit", s, None)
                rec["text"] = self.tok.decode(random_token_edit(wm, s, self.pool, rng_for(rec["id"])))
                out.append(rec)
            for s in config.ATTACKS["char_edit"]:
                rec = _record(pid, "wm", g, d, L, "char_edit", s, None)
                rec["text"] = char_edit(b["text"], s, rng_for(rec["id"]))
                out.append(rec)
            for s in config.ATTACKS["dilution"]:
                ids = dilute(wm, self.prompts[pid]["human_ids"], L, s)
                out.append(_record(pid, "wm", g, d, L, "dilution", s, self.tok.decode(ids)))
        return out


def model_attack_todo(base, attack):
    """Records (text still empty) for a model based attack of every watermarked base text."""
    out = []
    for b in base:
        if b["source"] != "wm":
            continue
        for s in config.ATTACKS[attack]:
            rec = _record(b["prompt_id"], "wm", b["gamma"], b["delta"], b["length"], attack, s, None)
            rec["source_text"] = b["text"]
            out.append(rec)
    # batches then hold one strength and similar lengths
    return sorted(out, key=lambda r: (r["strength"] or 0, r["length"]))


def pending(todo, path):
    """The part of todo whose id is not yet in path."""
    done = {r["id"] for r in read_jsonl(path)}
    return [t for t in todo if t["id"] not in done]


def run_resumable(todo, fn, path, batch_size, label):
    """Apply fn to todo in batches, appending fn's output rows to path. Rows whose id is
    already in path are skipped, so an interrupted stage continues where it stopped."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = {r["id"] for r in read_jsonl(path)}
    todo = [t for t in todo if t["id"] not in done]
    print(f"{label}: {len(done)} done, {len(todo)} to go -> {path}")
    for s in tqdm(range(0, len(todo), batch_size), desc=label, disable=not todo):
        append_jsonl(path, fn(todo[s : s + batch_size]))


def synonym_fn(attacker):
    def fn(batch):
        out = []
        by_strength = defaultdict(list)
        for r in batch:
            by_strength[r["strength"]].append(r)
        for s, recs in by_strength.items():
            texts = attacker.attack([r["source_text"] for r in recs], s, [rng_for(r["id"]) for r in recs])
            for r, t in zip(recs, texts):
                out.append({k: v for k, v in r.items() if k != "source_text"} | {"text": t})
        return out

    return fn


def paraphrase_fn(paraphraser):
    def fn(batch):
        max_new = int(1.5 * max(r["length"] for r in batch)) + 32
        seed = rng_for(batch[0]["id"]).randrange(2**31)
        texts = paraphraser([r["source_text"] for r in batch], max_new, seed)
        return [{k: v for k, v in r.items() if k != "source_text"} | {"text": t} for r, t in zip(batch, texts)]

    return fn


def load_texts():
    """Every record from every attack file, as a DataFrame."""
    rows = []
    for name in sorted(os.listdir(config.ATTACKS_DIR)):
        if name.endswith(".jsonl"):
            rows += read_jsonl(os.path.join(config.ATTACKS_DIR, name))
    return pd.DataFrame(rows).drop_duplicates("id")


def detect_all(texts, tokenizer, device):
    """One row per (text, gamma it is scored under) with z score and token count.

    Watermarked texts are scored under their own gamma; negatives under every gamma.
    Texts are re-tokenized from their strings, exactly as an attacked text would be.
    """
    ids = tokenizer(texts["text"].tolist(), add_special_tokens=False)["input_ids"]
    z = z_scores(ids, config.GAMMAS, vocab_size_of(tokenizer), device)
    n_tokens = np.array([len(x) for x in ids])

    parts = []
    for g in config.GAMMAS:
        keep = (texts["source"] != "wm") | (texts["gamma"] == g)
        part = texts.loc[keep, ["id", "prompt_id", "source", "gamma", "delta", "length", "attack", "strength"]].copy()
        part["gamma"] = g
        part["num_tokens"] = n_tokens[keep.to_numpy()]
        part["z_score"] = z[g][keep.to_numpy()]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def calibrate(det):
    """Per (gamma, length) threshold: the (1 - TARGET_FPR) quantile of negative z scores,
    rounded up to an observed value, so at most TARGET_FPR of negatives score above it."""
    neg = det[det.source != "wm"]
    cal = (
        neg.groupby(["gamma", "length"])["z_score"]
        .quantile(1 - config.TARGET_FPR, interpolation="higher")
        .rename("threshold")
        .reset_index()
    )
    fpr = neg.merge(cal, on=["gamma", "length"]).assign(fp=lambda d: d.z_score > d.threshold)
    cal = cal.merge(fpr.groupby(["gamma", "length"])["fp"].mean().rename("empirical_fpr").reset_index())
    cal = cal.merge(neg.groupby(["gamma", "length"]).size().rename("n_negatives").reset_index())
    return cal


def bertscore_todo(texts):
    """Attacked watermarked texts with their unattacked reference."""
    base = texts[(texts.source == "wm") & (texts.attack == "none")].set_index(["prompt_id", "gamma", "delta", "length"])["text"]
    att = texts[(texts.source == "wm") & (texts.attack != "none")]
    refs = base.reindex(pd.MultiIndex.from_frame(att[["prompt_id", "gamma", "delta", "length"]])).tolist()
    return [{"id": i, "text": t, "ref": r} for i, t, r in zip(att["id"], att["text"], refs)]


def bertscore_fn(scorer):
    def fn(batch):
        f1 = scorer([r["text"] for r in batch], [r["ref"] for r in batch])
        return [{"id": r["id"], "bertscore": s} for r, s in zip(batch, f1)]

    return fn


def perplexity_todo(texts, prompts):
    sub = texts[texts.prompt_id < config.PPL_N_PROMPTS]
    # sort by length so each batch has similar lengths and little padding
    sub = sub.sort_values("length")
    return [{"id": i, "text": t, "prompt": prompts[p]["prompt_text"]} for i, t, p in zip(sub["id"], sub["text"], sub["prompt_id"])]


def perplexity_fn(scorer):
    def fn(batch):
        ppl = scorer([r["prompt"] for r in batch], [r["text"] for r in batch])
        return [{"id": r["id"], "perplexity": p} for r, p in zip(batch, ppl)]

    return fn


def assemble_results(det, cal):
    """results.csv: detection rows joined with thresholds and whatever scores exist so far."""
    res = det.merge(cal[["gamma", "length", "threshold"]], on=["gamma", "length"], how="left")
    res["detected"] = (res.z_score > res.threshold).astype(int)

    bs_path = os.path.join(config.SCORES_DIR, "bertscore.jsonl")
    bs = pd.DataFrame(read_jsonl(bs_path), columns=["id", "bertscore"]).drop_duplicates("id")
    res = res.merge(bs, on="id", how="left")
    res.loc[(res.source == "wm") & (res.attack == "none"), "bertscore"] = 1.0

    ppl_path = os.path.join(config.SCORES_DIR, "perplexity.jsonl")
    ppl = pd.DataFrame(read_jsonl(ppl_path), columns=["id", "perplexity"]).drop_duplicates("id")
    res = res.merge(ppl, on="id", how="left")

    cols = ["prompt_id", "source", "gamma", "delta", "length", "attack", "strength",
            "num_tokens", "z_score", "threshold", "detected", "bertscore", "perplexity", "id"]
    return res[cols].sort_values(["source", "gamma", "delta", "attack", "strength", "length", "prompt_id"], na_position="first")


def free_gpu():
    """Call after deleting a model, to hand its GPU memory back before loading the next one."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

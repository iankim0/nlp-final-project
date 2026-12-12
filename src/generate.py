"""Watermarked and unwatermarked generation from C4 prompts (pipeline step 1).

Each C4 article that is long enough gives one prompt, saved to PROMPTS_PATH:
  prompt_ids: its first PROMPT_TOKENS tokens
  human_ids:  the next MAX_NEW_TOKENS tokens (human baseline, also used for dilution)

Model continuations go to GENERATIONS_PATH, one line per (prompt, source, gamma, delta):
  source "nowm": no watermark (gamma and delta are null), generated once per prompt
  source "wm":   watermarked, once per (gamma, delta) in config.WATERMARK_SETTINGS
All ids are config.MODEL_NAME tokenizer ids without BOS. Lines are appended one batch at a time,
and anything already in the file is skipped on restart.
"""

import json
import os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from . import config
from .watermark import make_processor


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name=config.MODEL_NAME, device=None):
    device = device or get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
    # Llama ships max_length=131072 in its generation config, which makes every
    # generate call warn that max_new_tokens overrides it
    model.generation_config.max_length = None
    return model, tokenizer


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, records):
    with open(path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_prompts(tokenizer, n, path=config.PROMPTS_PATH):
    """First n C4 articles with at least PROMPT_TOKENS + MAX_NEW_TOKENS tokens, in file order.

    Cached in path, so later runs and later notebooks reuse exactly the same prompts.
    """
    prompts = read_jsonl(path)
    if len(prompts) >= n:
        return prompts[:n]

    need = config.PROMPT_TOKENS + config.MAX_NEW_TOKENS
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG, split=config.DATASET_SPLIT, streaming=True)
    new = []
    seen = 0
    for doc in ds:
        # 4 characters per token is typical; cutting long articles keeps tokenizing fast
        ids = tokenizer(doc["text"][: need * 8], add_special_tokens=False)["input_ids"]
        if len(ids) < need:
            continue
        seen += 1
        if seen <= len(prompts):
            continue  # already cached
        p_ids, h_ids = ids[: config.PROMPT_TOKENS], ids[config.PROMPT_TOKENS : need]
        new.append(
            {
                "prompt_id": len(prompts) + len(new),
                "prompt_text": tokenizer.decode(p_ids),
                "human_text": tokenizer.decode(h_ids),
                "prompt_ids": p_ids,
                "human_ids": h_ids,
            }
        )
        if len(prompts) + len(new) == n:
            break
    os.makedirs(os.path.dirname(path), exist_ok=True)
    append_jsonl(path, new)
    return prompts + new


@torch.no_grad()
def generate_batch(model, tokenizer, prompt_ids_batch, processor=None):
    """Continue each prompt for exactly MAX_NEW_TOKENS tokens. All prompts have equal length, so no padding."""
    bos = tokenizer.bos_token_id
    input_ids = torch.tensor([[bos] + p for p in prompt_ids_batch], device=model.device)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        logits_processor=LogitsProcessorList([processor]) if processor else None,
        do_sample=True,
        temperature=config.TEMPERATURE,
        top_k=config.TOP_K,
        top_p=config.TOP_P,
        max_new_tokens=config.MAX_NEW_TOKENS,
        min_new_tokens=config.MAX_NEW_TOKENS,
        # Llama has no pad token; nothing is padded here, this only silences a warning
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    )
    return out[:, input_ids.shape[1] :].tolist()


def _key(r):
    return (r["prompt_id"], r["source"], r["gamma"], r["delta"])


def run_generation(
    model,
    tokenizer,
    n_prompts,
    prompts_path=config.PROMPTS_PATH,
    path=config.GENERATIONS_PATH,
    settings=config.WATERMARK_SETTINGS,
    batch_size=config.BATCH_SIZE,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prompts = load_prompts(tokenizer, n_prompts, prompts_path)
    done = {_key(r) for r in read_jsonl(path)}

    # index 0 is the unwatermarked run; 1.. are the watermark settings
    runs = [("nowm", None, None)] + [("wm", g, d) for g, d in settings]
    for run_idx, (source, gamma, delta) in enumerate(runs):
        todo = [p for p in prompts if (p["prompt_id"], source, gamma, delta) not in done]
        label = source if source == "nowm" else f"wm gamma={gamma} delta={delta}"
        print(f"{label}: {len(prompts) - len(todo)} done, {len(todo)} to generate")
        processor = make_processor(tokenizer, gamma, delta) if source == "wm" else None

        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            # seed from the run and the first prompt id so a resumed run reproduces the same batches
            torch.manual_seed(config.SEED + 100_003 * run_idx + batch[0]["prompt_id"])
            outs = generate_batch(model, tokenizer, [p["prompt_ids"] for p in batch], processor)
            append_jsonl(
                path,
                [
                    {
                        "prompt_id": p["prompt_id"],
                        "source": source,
                        "gamma": gamma,
                        "delta": delta,
                        "model": config.MODEL_NAME,
                        "text": tokenizer.decode(ids),
                        "ids": ids,
                    }
                    for p, ids in zip(batch, outs)
                ],
            )
            print(f"  wrote prompts {batch[0]['prompt_id']} to {batch[-1]['prompt_id']}")

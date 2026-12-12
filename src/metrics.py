"""Text quality metrics.

BERTScore: meaning similarity between an attacked text and the unattacked watermarked
  text it came from. Rescaled with bert_score's baseline, so unrelated text is near 0 and
  identical text is 1.
Perplexity: how natural the text is to a larger LM (ORACLE_MODEL_NAME), measured on the
  text's tokens given the original prompt, as in the KGW paper. Lower is more fluent.
"""

import math

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from . import config


class BertScorer:
    def __init__(self, device, model_type=None, batch_size=None):
        from bert_score import BERTScorer

        self.scorer = BERTScorer(
            model_type=model_type or config.BERTSCORE_MODEL,
            lang="en",
            rescale_with_baseline=True,
            device=str(device),
        )
        self.batch_size = batch_size or config.BERTSCORE_BATCH_SIZE

    def __call__(self, candidates, references):
        _, _, f1 = self.scorer.score(candidates, references, batch_size=self.batch_size)
        return f1.tolist()


class PerplexityScorer:
    def __init__(self, device, name=None, load_in_4bit=None, batch_size=None):
        name = name or config.ORACLE_MODEL_NAME
        load_in_4bit = config.ORACLE_LOAD_IN_4BIT if load_in_4bit is None else load_in_4bit
        self.tok = AutoTokenizer.from_pretrained(name)
        if device.type == "cuda" and load_in_4bit:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant, device_map={"": 0})
        else:
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
        self.model.eval()
        self.device = device
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.batch_size = batch_size or config.PPL_BATCH_SIZE

    @torch.no_grad()
    def __call__(self, prompts, texts):
        """Perplexity of each text given its prompt. NaN for an empty text."""
        items = []
        for p, t in zip(prompts, texts):
            p_ids = self.tok(p, add_special_tokens=True)["input_ids"]
            t_ids = self.tok(t, add_special_tokens=False)["input_ids"]
            items.append((p_ids, t_ids))

        out = [math.nan] * len(items)
        # sort by length so batches have little padding
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1]))
        for s in range(0, len(order), self.batch_size):
            idx = [i for i in order[s : s + self.batch_size] if items[i][1]]
            if not idx:
                continue
            seqs = [items[i][0] + items[i][1] for i in idx]
            width = max(len(x) for x in seqs)
            input_ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for b, x in enumerate(seqs):
                input_ids[b, : len(x)] = torch.tensor(x)
                mask[b, : len(x)] = 1
            logits = self.model(input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device)).logits
            for b, i in enumerate(idx):
                n_p, n_t = len(items[i][0]), len(items[i][1])
                # logits at position j predict token j + 1; score only the text's tokens
                pred = logits[b, n_p - 1 : n_p + n_t - 1].float()
                target = input_ids[b, n_p : n_p + n_t].to(self.device)
                out[i] = math.exp(F.cross_entropy(pred, target).item())
        return out

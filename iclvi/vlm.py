"""Multi-image vision-language models that load natively in Hugging Face transformers.

Families: idefics2 (IDEFICS2, Mantis-Idefics2), qwen2_vl (Qwen2-VL, Qwen2.5-VL), llava_onevision.
Every prompt is one user turn: the task instruction, then each demonstration's images followed by
"question\\nAnswer: answer", then the query's images and "question\\nAnswer:" (VL-ICL's layout),
wrapped in the model's own chat template with the assistant turn opened.
A batch that runs out of GPU memory is run again one prompt at a time (generate, batched).
"""
import gc
import inspect

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


STYLES = ("plain", "instruct", "indexed")
INSTRUCT = ("Each example below is followed by its correct answer. Work out the rule that links the examples "
            "to their answers, and apply it to the last one.")


class ContextTooLong(Exception):
    pass


class VLM:
    def __init__(self, name, family, device, dtype="bfloat16", max_pixels=None, max_context=32768):
        kw = {}
        if family == "idefics2":
            kw["do_image_splitting"] = False
        if family == "qwen2_vl" and max_pixels:
            kw.update(min_pixels=min(max_pixels, 64 * 28 * 28), max_pixels=max_pixels)
        self.processor = AutoProcessor.from_pretrained(name, **kw)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, torch_dtype=getattr(torch, dtype)).to(device).eval()
        self.family, self.device, self.max_context = family, device, max_context
        params = inspect.signature(self.model.forward).parameters
        self.last_only = ({"logits_to_keep": 1} if "logits_to_keep" in params else
                          {"num_logits_to_keep": 1} if "num_logits_to_keep" in params else {})
        self.answer_prefix = " " if family == "idefics2" else ""

    def prompt(self, instruction, demos, query, style="plain"):
        """demos and query carry PIL images under "pil"."""
        if style not in STYLES:
            raise ValueError(f"unknown prompt style {style!r}")
        head = instruction + "\n" if instruction else ""
        if demos and style == "instruct":
            head += INSTRUCT + "\n"
        content = [{"type": "text", "text": head}] if head else []
        for i, it in enumerate(demos):
            if style == "indexed":
                content.append({"type": "text", "text": f"Example {i + 1}:\n"})
            content += [{"type": "image"} for _ in it["pil"]]
            content.append({"type": "text", "text": f"{it['question']}\nAnswer: {it['answer']}\n"})
        if demos and style == "indexed":
            content.append({"type": "text", "text": "Now answer the new one:\n"})
        content += [{"type": "image"} for _ in query["pil"]]
        content.append({"type": "text", "text": f"{query['question']}\nAnswer:"})
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        return text, [im for it in demos for im in it["pil"]] + list(query["pil"])

    def _encode(self, specs):
        texts = [t for t, _ in specs]
        imgs = [ims for _, ims in specs]
        if all(len(x) == 0 for x in imgs):
            images = None
        elif self.family == "idefics2":
            images = imgs
        else:
            images = [im for x in imgs for im in x]
        enc = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        if enc["input_ids"].shape[1] > self.max_context:
            raise ContextTooLong(f"{enc['input_ids'].shape[1]} tokens")
        return {k: (v.to(self.device, self.model.dtype) if v.is_floating_point() else v.to(self.device))
                for k, v in enc.items()}

    def first_token(self, answer):
        return self.tok(self.answer_prefix + str(answer), add_special_tokens=False).input_ids[0]

    def answer_tokens(self, vocab):
        """First tokens of each answer, with and without a leading space."""
        ids = set()
        for a in vocab:
            for text in (str(a), " " + str(a)):
                toks = self.tok(text, add_special_tokens=False).input_ids
                if toks:
                    ids.add(toks[0])
        return sorted(ids)

    @torch.no_grad()
    def readout(self, specs, token_sets=None, topk=0, gold_ids=None, hidden="none", top1=False):
        """Next-token statistics after each prompt."""
        enc = self._encode(specs)
        out = self.model(**enc, output_hidden_states=hidden != "none", **self.last_only)
        lsm = out.logits[:, -1].float().log_softmax(-1)
        res = {}
        if token_sets is not None:
            cells = []
            for b, ids in enumerate(token_sets):
                sel = lsm[b, torch.as_tensor(ids, device=lsm.device)]
                rest = torch.log1p(-sel.exp().sum().clamp(max=1 - 1e-6))
                cells.append(torch.cat([sel, rest[None]]).double().cpu().numpy())
            res["cells"] = cells
        if topk:
            res["topk"] = lsm.topk(topk, -1).indices.cpu().numpy()
        if top1:
            best = lsm.max(-1)
            res["top1_id"] = best.indices.cpu().numpy()
            res["top1_logp"] = best.values.double().cpu().numpy()
        if gold_ids is not None:
            g = torch.as_tensor(gold_ids, device=lsm.device)
            rows = torch.arange(len(specs), device=lsm.device)
            res["gold_logp"] = lsm[rows, g].double().cpu().numpy()
            res["gold_top1"] = (lsm.argmax(-1) == g).cpu().numpy()
        if hidden == "last":
            res["hidden"] = out.hidden_states[-1][:, -1].float().cpu().numpy()
        elif hidden == "all":
            res["hidden"] = torch.stack([h[:, -1] for h in out.hidden_states[1:]], 1).float().cpu().numpy()
        return res

    @torch.no_grad()
    def generate(self, specs, max_new_tokens=15):
        """Greedy answers. A batch that runs out of GPU memory is run again one prompt at a time."""
        try:
            return self._generate(specs, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            if len(specs) == 1:
                raise
        free_memory()
        return [a for s in specs for a in self._generate([s], max_new_tokens)]

    def _generate(self, specs, max_new_tokens):
        enc = self._encode(specs)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


PER_PROMPT = ("token_sets", "gold_ids")


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def merge(parts):
    """Readout results of consecutive batches, concatenated."""
    if not parts:
        return {}
    return {key: (sum((p[key] for p in parts), []) if isinstance(parts[0][key], list)
                  else np.concatenate([p[key] for p in parts])) for key in parts[0]}


def safe_readout(vlm, specs, **kw):
    """vlm.readout; a batch that runs out of GPU memory is run again one prompt at a time."""
    try:
        return vlm.readout(specs, **kw)
    except torch.cuda.OutOfMemoryError:
        if len(specs) == 1:
            raise
    free_memory()
    return merge([vlm.readout([s], **{k: (v[i: i + 1] if k in PER_PROMPT else v) for k, v in kw.items()})
                  for i, s in enumerate(specs)])


def batched(vlm, specs, batch_size, **kw):
    """vlm.readout over specs in batches; per-prompt arguments (token_sets, gold_ids) are split alongside."""
    parts = []
    for b in range(0, len(specs), batch_size):
        part = {key: (val[b: b + batch_size] if key in PER_PROMPT else val) for key, val in kw.items()}
        parts.append(safe_readout(vlm, specs[b: b + batch_size], **part))
    return merge(parts)


def n_params(model):
    return sum(p.numel() for p in model.parameters())

"""E2 behavioural ground truth: accuracy with correct pairing, with broken pairing, and without images.

Labels are used only here, to score. Demonstrations follow VL-ICL's protocol (drawn afresh for every
query); the shuffled version applies one derangement to the same demonstrations, and the text version
removes their images. Greedy answers, VL-ICL scoring. --style uses another prompt layout, as in run_pairing.
A model entry can set its own gen_batch. A batch that runs out of GPU memory is run again one prompt at a
time; a shot count that still does not fit is recorded as missing (reason "out of memory").
Writes <out_dir>/validation/<model>/<task>.json (validation_<style> for other styles), the unit of resume.
"""
import argparse
import gc
import random
import time
from pathlib import Path

import numpy as np
import torch

from iclvi import vlicl
from iclvi.run_pairing import ns_for, style_dir
from iclvi.utils import get_device, load_config, log, save_json, set_seed, slug
from iclvi.variants import flat, versions
from iclvi.vlm import STYLES, VLM, ContextTooLong


def generate(vlm, specs, bs, max_new):
    """Greedy answers in batches of bs; a batch that runs out of GPU memory is run again one prompt at a time."""
    preds = []
    for b in range(0, len(specs), bs):
        chunk, oom = specs[b: b + bs], False
        try:
            preds += vlm.generate(chunk, max_new)
        except torch.cuda.OutOfMemoryError:
            if len(chunk) == 1:
                raise
            oom = True
        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            for s in chunk:
                preds += vlm.generate([s], max_new)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--style", default="plain", choices=STYLES, help="prompt style, as in run_pairing")
    args = ap.parse_args()
    cfg, style = load_config(args.config), args.style
    vc, seed = cfg["validation"], cfg["seed"]
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    images = vlicl.Images(cfg["data_dir"], cfg["image_size"])
    root = Path(cfg["out_dir"]) / style_dir("validation", style)

    for spec in cfg["models"]:
        name = spec["name"]
        gb = spec.get("gen_batch", vc["gen_batch"])
        todo = [t for t in cfg["tasks"] if not (root / slug(name) / f"{t}.json").exists()]
        if not todo:
            log(f"{name}: done, skipping")
            continue
        log(f"model {name}")
        vlm = VLM(name, spec["family"], device, cfg.get("dtype", "bfloat16"), spec.get("max_pixels"),
                  spec.get("max_context", cfg["max_context"]))
        for task in todo:
            t0 = time.time()
            queries, support = vlicl.load(cfg["data_dir"], task)
            qs = vlicl.query_subset(queries, vc["query_max"], seed)
            instr = vlicl.TASKS[task]["instruction"]
            has_images = vlicl.TASKS[task]["images"]
            names = ["full", "shuf_a"] + (["text"] if has_images else [])

            def pil(it):
                return dict(it, pil=[images.get(p) for p in it["images"]])

            result = {"model": name, "task": task, "n": {}}
            for n in ns_for(cfg["pairing"], task):
                accs, missing, oom = {v: [] for v in names}, False, False
                for d in range(vc["draws"]):
                    specs = {v: [] for v in names}
                    for q in qs:
                        shots = vlicl.sample_shots(task, q, support, n, d, seed)
                        pl = vlicl.pool(task, q, support, f"{seed}-{d}")
                        reserve = flat([s for s in pl if s not in shots])
                        if vlicl.TASKS[task]["kind"] == "episode":
                            reserve += vlicl.episode_reserve(task, q, {it["answer"] for it in flat(pl)})
                        rng = random.Random(f"{seed}-val-{q['id']}-{n}-{d}")
                        x = dict(vlicl.query_item(q), pil=[images.get(p) for p in q.get("image", [])])
                        for v, its in versions(flat(shots), reserve, rng, rng, has_images, names).items():
                            specs[v].append(vlm.prompt(instr, [pil(it) for it in its], x, style))
                    try:
                        for v in names:
                            preds = generate(vlm, specs[v], gb, vc["max_new_tokens"])
                            accs[v].append(float(np.mean([vlicl.score(task, p, q["answer"]) for p, q in zip(preds, qs)])))
                    except ContextTooLong as e:
                        log(f"  {task} n={n}: prompt too long ({e}), recorded as missing")
                        missing = True
                    except torch.cuda.OutOfMemoryError:
                        missing = oom = True
                    if oom:
                        gc.collect()
                        torch.cuda.empty_cache()
                        log(f"  {task} n={n}: out of GPU memory, recorded as missing")
                    if missing:
                        break
                result["n"][str(n)] = {"missing": missing, **({} if missing else accs)}
                if oom:
                    result["n"][str(n)]["reason"] = "out of memory"
                if not missing:
                    log(f"  {task} n={n}: " + ", ".join(f"{v} {np.mean(a):.3f}" for v, a in accs.items()))
            save_json(result, root / slug(name) / f"{task}.json")
            log(f"  {task}: done ({time.time() - t0:.0f}s)")
        del vlm


if __name__ == "__main__":
    main()

"""Inputs to E0, E1, E3 and E4: the pairing test on unlabelled queries.

For every model, task and basket size n: K disjoint baskets per query, each run in up to five versions
(variants.py). Two readouts are recorded on the probe queries: the change in the Fisher-whitened answer
distribution ("cells"), and the change in the query's last-token hidden state ("hidden"). The hidden
state is taken at every layer for full and the two shuffles, and at the last layer for blank and text.

Components, each a vector per basket:
  P        = full - (shuf_a + shuf_b) / 2    correspondence: the pairing signal
  P0       = shuf_a - shuf_b                 null, mean zero by construction
  presence = blank - text                    visual tokens
  content  = (shuf_a + shuf_b) / 2 - blank   image content without correspondence
For each component: moments over the K baskets, the jackknife error of S_off and z = S_off / error.
The visual share is rho_vis = S_off(P) / S_off(full).

--style runs the same test with another prompt layout for the basket prompts (vlm.STYLES: "instruct" tells
the model to learn the rule from the examples, "indexed" numbers the examples); the zero-shot prompt is the
same for every style. The .npz also holds the Grams stacked over every version and basket, with and without
Fisher whitening and on half of the queries, from which summarize computes its ablations.

A model entry can set its own query_batch. A cell that runs out of GPU memory is tried once more with batch
size 1, and recorded as missing (reason "out of memory") if it still does not fit.

Writes <out_dir>/pairing/<model>/<task>/n<n>.json and .npz (pairing_<style> for other styles); each
(model, task, n) is a unit of resume.
"""
import argparse
import gc
import random
import time
from pathlib import Path

import numpy as np
import torch

from iclvi import stats, vlicl
from iclvi.utils import get_device, load_config, log, save_json, save_npz, set_seed, slug
from iclvi.variants import flat, versions
from iclvi.vlm import STYLES, VLM, ContextTooLong, batched

LAYERED = ("full", "shuf_a", "shuf_b")
OOM = object()


def style_dir(step, style):
    """Output folder of a step: "pairing" for the plain prompt, "pairing_<style>" for the other styles."""
    return step if style == "plain" else f"{step}_{style}"


def ns_for(cfg, task):
    return (cfg.get("n_grid_by_task") or {}).get(task, cfg["n_grid"])


def components(vec):
    out = dict(vec)
    out["P"] = [f - 0.5 * (a + b) for f, a, b in zip(vec["full"], vec["shuf_a"], vec["shuf_b"])]
    out["P0"] = [a - b for a, b in zip(vec["shuf_a"], vec["shuf_b"])]
    if "blank" in vec:
        out["presence"] = [bl - t for bl, t in zip(vec["blank"], vec["text"])]
        out["content"] = [0.5 * (a + b) - bl for a, b, bl in zip(vec["shuf_a"], vec["shuf_b"], vec["blank"])]
    return out


def summary(G, n, m):
    mom = stats.moments(G, n)
    se = stats.jackknife_se(G, lambda g: stats.moments(g, n)["s_off"])
    return {**mom, "s_off_per_query": mom["s_off"] / m, "se": se,
            "z": mom["s_off"] / se if se > 0 else float("nan"), "erank": stats.effective_rank(G)}


def run_cell(vlm, cfg, task, Q, qi, pools, sets, zs_cells, p_zs, zs_hidden, n, images, style="plain"):
    K = min(cfg["K"], min(len(pl) for pl in pools) // n)
    if K < 2:
        return None
    has_images = vlicl.TASKS[task]["images"]
    names = ["full", "shuf_a", "shuf_b"] + (["blank", "text"] if has_images else [])
    instr, bs, seed = vlicl.TASKS[task]["instruction"], cfg["query_batch"], cfg["seed"]

    def pil(it):
        get = images.blank if it.get("blank") else images.get
        return dict(it, pil=[get(p) for p in it["images"]])

    cells = {v: [] for v in names}
    raw = {v: [] for v in names}
    last = {v: [] for v in names}
    layers = {v: [] for v in LAYERED}
    for i in range(K):
        specs = {v: [] for v in names}
        for q, pl, x in zip(Q, pools, qi):
            items = flat(pl[i * n: (i + 1) * n])
            reserve = flat(pl[K * n:])
            if vlicl.TASKS[task]["kind"] == "episode":
                reserve += vlicl.episode_reserve(task, q, {it["answer"] for it in flat(pl)})
            rng_a = random.Random(f"{seed}-a-{q['id']}-{n}-{i}")
            rng_b = random.Random(f"{seed}-b-{q['id']}-{n}-{i}")
            for v, its in versions(items, reserve, rng_a, rng_b, has_images, names).items():
                specs[v].append(vlm.prompt(instr, [pil(it) for it in its], x, style))
        for v in names:
            r = batched(vlm, specs[v], bs, token_sets=sets, hidden="all" if v in LAYERED else "last")
            cells[v].append(np.concatenate([stats.fisher_whiten((c - z)[None], p[None])
                                            for c, z, p in zip(r["cells"], zs_cells, p_zs)]))
            raw[v].append(np.concatenate([c - z for c, z in zip(r["cells"], zs_cells)]))
            if v in LAYERED:
                dh = r["hidden"] - zs_hidden
                layers[v].append(dh.transpose(1, 0, 2).reshape(dh.shape[1], -1))
                last[v].append(dh[:, -1].reshape(-1))
            else:
                last[v].append((r["hidden"] - zs_hidden[:, -1]).reshape(-1))

    m = len(Q)
    result, arrays = {"K": K, "m": m, "n": n, "missing": False, "style": style, "versions": names, "readouts": {}}, {}

    def stacked(vec, cols=slice(None)):
        A = np.stack([np.asarray(x, dtype=np.float64)[cols] for v in names for x in vec[v]])
        return A @ A.T

    half = sum(len(z) for z in zs_cells[: m // 2])
    arrays.update(cells_all=stacked(cells), cells_all_half=stacked(cells, slice(0, half)),
                  cells_all_raw=stacked(raw), hidden_all=stacked(last))
    for readout, vec in (("cells", cells), ("hidden", last)):
        comps = components(vec)
        out = {}
        for c, vs in comps.items():
            G = stats.gram(vs)
            arrays[f"{readout}_{c}"] = G
            out[c] = summary(G, n, m)
        out["rho_vis"] = out["P"]["s_off"] / out["full"]["s_off"] if out["full"]["s_off"] > 0 else float("nan")
        result["readouts"][readout] = out

    comps = components(layers)
    profile = {}
    for c in ("full", "P", "P0"):
        X = np.stack(comps[c]).astype(np.float64)
        G = np.einsum("ild,jld->lij", X, X)
        arrays[f"layers_{c}"] = G
        profile[c] = [summary(G[layer], n, m) for layer in range(G.shape[0])]
    result["layers"] = {
        "rho_vis": [p["s_off"] / f["s_off"] if f["s_off"] > 0 else float("nan")
                    for p, f in zip(profile["P"], profile["full"])],
        "z": [p["z"] for p in profile["P"]],
        "z_null": [p["z"] for p in profile["P0"]],
    }
    return result, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--style", default="plain", choices=STYLES, help="prompt style of the basket prompts")
    args = ap.parse_args()
    cfg, style = load_config(args.config), args.style
    pc, seed = cfg["pairing"], cfg["seed"]
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    images = vlicl.Images(cfg["data_dir"], cfg["image_size"])
    root = Path(cfg["out_dir"]) / style_dir("pairing", style)

    for spec in cfg["models"]:
        name = spec["name"]
        bs = spec.get("query_batch", cfg["query_batch"])
        cell_cfg = dict(pc, seed=seed, query_batch=bs)
        todo = {t: [n for n in ns_for(pc, t) if not (root / slug(name) / t / f"n{n}.json").exists()]
                for t in cfg["tasks"]}
        if not any(todo.values()):
            log(f"{name}: done, skipping")
            continue
        log(f"model {name}")
        vlm = VLM(name, spec["family"], device, cfg.get("dtype", "bfloat16"), spec.get("max_pixels"),
                  spec.get("max_context", cfg["max_context"]))
        for task in cfg["tasks"]:
            if not todo[task]:
                continue
            queries, support = vlicl.load(cfg["data_dir"], task)
            Q = vlicl.query_subset(queries, pc["m"], seed + 1)
            instr = vlicl.TASKS[task]["instruction"]
            ans_ids = vlm.answer_tokens(vlicl.answer_vocab(task, queries, support))
            qi = [dict(vlicl.query_item(q), pil=[images.get(p) for p in q.get("image", [])]) for q in Q]
            zs_specs = [vlm.prompt(instr, [], x) for x in qi]
            top = batched(vlm, zs_specs, bs, topk=pc["top_tokens"])["topk"]
            sets = [sorted(set(t.tolist()) | set(ans_ids)) for t in top]
            zs = batched(vlm, zs_specs, bs, token_sets=sets, hidden="all")
            p_zs = [np.exp(c) for c in zs["cells"]]
            pools = [vlicl.pool(task, q, support, f"{seed}-pairing") for q in Q]
            for n in todo[task]:
                t0 = time.time()
                out = root / slug(name) / task / f"n{n}"
                res = OOM
                try:
                    for b in dict.fromkeys([bs, 1]):
                        oom = False
                        try:
                            res = run_cell(vlm, dict(cell_cfg, query_batch=b), task, Q, qi, pools, sets, zs["cells"],
                                           p_zs, zs["hidden"], n, images, style)
                        except torch.cuda.OutOfMemoryError:
                            oom = True
                        if not oom:
                            break
                        gc.collect()
                        torch.cuda.empty_cache()
                        log(f"  {task} n={n}: out of GPU memory at batch size {b}")
                except ContextTooLong as e:
                    log(f"  {task} n={n}: prompt too long ({e}), recorded as missing")
                    save_json({"model": name, "task": task, "n": n, "missing": True}, out.with_suffix(".json"))
                    continue
                if res is OOM:
                    log(f"  {task} n={n}: recorded as missing (out of GPU memory)")
                    save_json({"model": name, "task": task, "n": n, "missing": True, "reason": "out of memory"},
                              out.with_suffix(".json"))
                    continue
                if res is None:
                    log(f"  {task} n={n}: fewer than 2 disjoint baskets, recorded as missing")
                    save_json({"model": name, "task": task, "n": n, "missing": True}, out.with_suffix(".json"))
                    continue
                result, arrays = res
                result.update(model=name, task=task, seconds=time.time() - t0)
                save_npz(out.with_suffix(".npz"), **arrays)
                save_json(result, out.with_suffix(".json"))
                c = result["readouts"]["cells"]
                log(f"  {task} n={n}: rho_vis {c['rho_vis']:.3f}, z(P) {c['P']['z']:.2f}, "
                    f"z(null) {c['P0']['z']:.2f} ({time.time() - t0:.0f}s)")
        del vlm


if __name__ == "__main__":
    main()

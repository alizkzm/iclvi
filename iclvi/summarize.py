"""E0-E5, the numbers of the paper's tables and figures, and the prompt-style comparison, written to
<out_dir>/summary/.

E0  calibration: the share of cells whose null component P0 is significant (z > 1.645, one-sided 5%),
    and the share of text-version cells whose pairing signal P is significant (positive control).
E1  the visual-share map: rho_vis, z(P) and the decomposition shares per model, task and n.
E2  Spearman correlation between rho_vis and the behavioural gap A_full - A_shuffled (and A_full - A_text).
E3  learning law: slope of log V(P) on log n per model and task.
E4  layer profiles of rho_vis and z(P).
E5  power: the share of cells whose pairing signal is significant when the test is rerun on random subsets of
    k of the K baskets (sub-Grams of the stored Gram of P), by the size of rho_vis at the full K.

Numbers for the paper (the end of report.md, and paper_numbers.json): calibration and coverage per model, the
visual-share map, each statistic against the behavioural gap, the decomposition and the layer profile per
model, the visual share by basket size, the ablations of the test (from the stacked Grams of run_pairing) and
run times.
Prompt styles: when run_pairing --style <s> has written pairing_<s>, the test and the behavioural gap are
compared with the plain prompt on the cells that both have.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import kendalltau, rankdata, spearmanr  # noqa: E402

from iclvi import vlicl  # noqa: E402
from iclvi.stats import jackknife_se, loglog_fit, moments  # noqa: E402
from iclvi.utils import load_config, load_json, log, save_json, slug  # noqa: E402

Z = 1.645
POWER_KS = (4, 6, 8, 10)
POWER_DRAWS = 50
POWER_BINS = ((0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, np.inf))
N_STAR = 4
GAP_MIN = 0.02
DEPTHS = 13
COMP = {"P": {"full": 1.0, "shuf_a": -0.5, "shuf_b": -0.5}, "P0": {"shuf_a": 1.0, "shuf_b": -1.0},
        "P1": {"full": 1.0, "shuf_a": -1.0}, "full": {"full": 1.0}}


def z_of(G, n, key="s_off"):
    """A moment of the Gram and its ratio to the jackknife error (NaN when the error is undefined)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        val = moments(G, n)[key]
        se = jackknife_se(G, lambda g: moments(g, n)[key])
    return val, (val / se if se > 0 else float("nan"))


def z_stat(G, n):
    return z_of(G, n)[1]


def comp_gram(G_all, versions, K, coef):
    """Gram over the K baskets of sum_v coef[v] * change of version v, from the stacked Gram."""
    at = {v: i * K for i, v in enumerate(versions)}
    G = np.zeros((K, K))
    for v, a in coef.items():
        for w, b in coef.items():
            G += a * b * G_all[at[v]: at[v] + K, at[w]: at[w] + K]
    return G


def auroc(pos, score):
    pos, score = np.asarray(pos, dtype=bool), np.asarray(score, dtype=float)
    if pos.all() or not pos.any():
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def write_csv(rows, path):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(rows)


def table(rows, cols):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    return ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"] + \
           ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]


def load_rows(root, sub):
    """The finished cells of one pairing folder, and one row per cell and readout."""
    results = [r for r in (load_json(p) for p in sorted((root / sub).glob("*/*/n*.json"))) if not r["missing"]]
    rows = []
    for r in results:
        for readout, o in r["readouts"].items():
            full = o["full"]["s_off"]
            row = {"model": r["model"], "task": r["task"], "n": r["n"], "readout": readout, "K": r["K"], "m": r["m"],
                   "rho_vis": o["rho_vis"], "z_P": o["P"]["z"], "z_null": o["P0"]["z"],
                   "s_off_P": o["P"]["s_off_per_query"], "s_off_full": o["full"]["s_off_per_query"],
                   "V_P": o["P"]["V"] / r["m"], "erank_P": o["P"]["erank"], "seconds": r.get("seconds", float("nan"))}
            for c in ("presence", "content", "text"):
                if c in o:
                    row[f"{c}_share"] = o[c]["s_off"] / full if full > 0 else float("nan")
            rows.append(row)
    return results, rows


def validation(root, sub, model, task, n):
    """Mean accuracy per version at basket size n, or None when it has not been measured."""
    p = root / sub / slug(model) / f"{task}.json"
    if not p.exists():
        return None
    v = load_json(p)["n"].get(str(n))
    if not v or v["missing"]:
        return None
    return {k: float(np.mean(a)) for k, a in v.items() if k != "missing"}


def is_image(task):
    return vlicl.TASKS[task]["images"]


def primary(cells):
    """Per model and task, the cell at n = N_STAR, or at the largest smaller n where the task has none."""
    out = {}
    for (model, task), grp in _groups(cells).items():
        ns = sorted(r["n"] for r in grp)
        n = N_STAR if N_STAR in ns else max([x for x in ns if x < N_STAR], default=ns[0])
        out[(model, task)] = next(r for r in grp if r["n"] == n)
    return out


def nanmean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def share_sig(zs):
    zs = [z for z in zs if np.isfinite(z)]
    return sum(z > Z for z in zs), len(zs)


def ablations(root, cells, res_by, hid):
    """Per variant of the test: the null false-positive rate, the significant image cells and the agreement of the
    visual share with the behavioural gap."""
    var = defaultdict(list)
    for r in cells:
        key = (r["model"], r["task"], r["n"])
        var["default"].append((r, r["rho_vis"], r["z_P"], r["z_null"]))
        if key in hid:
            var["hidden state, last layer"].append((r, hid[key]["rho_vis"], hid[key]["z_P"], hid[key]["z_null"]))
        path = root / "pairing" / slug(r["model"]) / r["task"] / f"n{r['n']}.npz"
        if not path.exists():
            continue
        z, n, K = np.load(path), r["n"], r["K"]

        def add(name, GP, G0, GF, key_="s_off"):
            sP, zP = z_of(GP, n, key_)
            z0 = z_of(G0, n, key_)[1] if G0 is not None else float("nan")
            sF = moments(GF, n)[key_]
            var[name].append((r, sP / sF if sF > 0 else float("nan"), zP, z0))

        add("diagonal mean, not S_off", z["cells_P"], z["cells_P0"], z["cells_full"], "s_diag")
        if K > 5:
            sub = np.ix_(range(5), range(5))
            add("K = 5 baskets", z["cells_P"][sub], z["cells_P0"][sub], z["cells_full"][sub])
        if "cells_all" in z.files:
            vers = res_by[key]["versions"]
            g = lambda arr, c: comp_gram(z[arr], vers, K, COMP[c])
            add("one shuffle, no null", g("cells_all", "P1"), None, g("cells_all", "full"))
            add("no Fisher whitening", g("cells_all_raw", "P"), g("cells_all_raw", "P0"), g("cells_all_raw", "full"))
            add("m / 2 queries", g("cells_all_half", "P"), g("cells_all_half", "P0"), g("cells_all_half", "full"))
    rows = []
    for name, items in var.items():
        k0, n0 = share_sig([z0 for _, _, _, z0 in items])
        k1, n1 = share_sig([zP for r, _, zP, _ in items if is_image(r["task"])])
        pairs = []
        for r, rho, _, _ in items:
            v = validation(root, "validation", r["model"], r["task"], r["n"]) if is_image(r["task"]) else None
            if v is not None and np.isfinite(rho):
                pairs.append((rho, v["full"] - v["shuf_a"]))
        rows.append({"variant": name, "cells": len(items), "null_fpr": k0 / n0 if n0 else float("nan"),
                     "image_significant": f"{k1}/{n1}",
                     "spearman_gap": float(spearmanr(*zip(*pairs))[0]) if len(pairs) >= 3 else float("nan")})
    return rows


def paper_numbers(root, results, rows):
    cells = [r for r in rows if r["readout"] == "cells"]
    hid = {(r["model"], r["task"], r["n"]): r for r in rows if r["readout"] == "hidden"}
    res_by = {(r["model"], r["task"], r["n"]): r for r in results}
    models = list(dict.fromkeys(r["model"] for r in cells))
    prim = primary(cells)
    nums = {}

    def calib(name, sel):
        k0, n0 = share_sig([r["z_null"] for r in sel])
        kt, nt = share_sig([r["z_P"] for r in sel if not is_image(r["task"])])
        ki, ni = share_sig([r["z_P"] for r in sel if is_image(r["task"])])
        rho = [r["rho_vis"] for r in sel if is_image(r["task"]) and np.isfinite(r["rho_vis"])]
        return {"model": name, "null_fpr": k0 / n0 if n0 else float("nan"), "null_cells": n0,
                "text_controls": f"{kt}/{nt}", "image_cells": f"{ki}/{ni}",
                "median_rho_vis": float(np.median(rho)) if rho else float("nan")}

    nums["calibration"] = [calib(m.split("/")[-1], [r for r in cells if r["model"] == m]) for m in models] + \
                          [calib("All", cells)]
    nums["map"] = [{"model": r["model"].split("/")[-1], "task": r["task"], "n": r["n"], "rho_vis": r["rho_vis"],
                    "significant": bool(r["z_P"] > Z)} for r in cells]

    points = []
    for (model, task), r in prim.items():
        v = validation(root, "validation", model, task, r["n"]) if is_image(task) else None
        if v is None:
            continue
        h = hid.get((model, task, r["n"]), {})
        points.append({"model": model.split("/")[-1], "task": task, "n": r["n"], "gap": v["full"] - v["shuf_a"],
                       "accuracy_drop": v["full"] - v["text"] if "text" in v else float("nan"),
                       "removal_share": 1 - r["text_share"] if "text_share" in r else float("nan"),
                       "content_share": r.get("content_share", float("nan")),
                       "rho_vis_hidden": h.get("rho_vis", float("nan")), "rho_vis": r["rho_vis"]})
    stats = []
    for name, labels in (("accuracy_drop", True), ("removal_share", False), ("content_share", False),
                         ("rho_vis_hidden", False), ("rho_vis", False)):
        ok = [(p[name], p["gap"]) for p in points if np.isfinite(p[name])]
        if len(ok) >= 3:
            s, g = map(np.array, zip(*ok))
            stats.append({"statistic": name, "needs_labels": labels, "pairs": len(ok),
                          "spearman": float(spearmanr(s, g)[0]), "kendall": float(kendalltau(s, g)[0]),
                          "auroc": auroc(g > GAP_MIN, s)})
    nums["validation_points"], nums["validation"] = points, stats

    nums["decomposition"] = []
    for m in models:
        sel = [r for (mm, t), r in prim.items() if mm == m and is_image(t)]
        nums["decomposition"].append({"model": m.split("/")[-1], "tasks": len(sel),
                                      "text_alone": nanmean([r.get("text_share") for r in sel]),
                                      "presence": nanmean([r.get("presence_share") for r in sel]),
                                      "content": nanmean([r.get("content_share") for r in sel]),
                                      "pairing": nanmean([r["rho_vis"] for r in sel])})

    nums["layers"] = []
    grid = np.linspace(0, 1, DEPTHS)
    for m in models:
        profs = []
        for (mm, t), r in prim.items():
            if mm == m and is_image(t) and t != "textocr":
                p = np.array(res_by[(mm, t, r["n"])]["layers"]["rho_vis"], dtype=float)
                if len(p) > 1 and np.isfinite(p).all():
                    profs.append(np.interp(grid, np.linspace(0, 1, len(p)), p))
        if profs:
            mean = np.mean(profs, 0)
            nums["layers"].append({"model": m.split("/")[-1], "tasks": len(profs), "peak_depth": float(grid[mean.argmax()]),
                                   "peak": float(mean.max()), "last_layer": float(mean[-1]),
                                   "profile": [float(x) for x in mean]})

    nums["slopes"] = []
    for (model, task), grp in sorted(_groups(cells).items()):
        if sum(r["z_P"] > Z for r in grp) >= 2:
            grp = sorted(grp, key=lambda r: r["n"])
            nums["slopes"].append({"model": model.split("/")[-1], "task": task,
                                   "slope_logV_P": loglog_fit([r["n"] for r in grp], [r["V_P"] for r in grp])[1]})

    nums["shots"] = []
    for n in sorted({r["n"] for r in cells}):
        at = [r for r in cells if r["n"] == n]
        img = [r for r in at if is_image(r["task"]) and r["task"] != "textocr"]
        nums["shots"].append({"n": n, "text_versions": nanmean([r["rho_vis"] for r in at if not is_image(r["task"])]),
                              "images_qwen": nanmean([r["rho_vis"] for r in img if "qwen" in r["model"].lower()
                                                      and "llava" not in r["model"].lower()]),
                              "images_others": nanmean([r["rho_vis"] for r in img if "qwen" not in r["model"].lower()
                                                        or "llava" in r["model"].lower()])})

    nums["ablations"] = ablations(root, cells, res_by, hid)
    nums["minutes_per_cell"] = [{"model": m.split("/")[-1],
                                 "minutes": nanmean([r["seconds"] for r in cells if r["model"] == m]) / 60} for m in models]

    report = ["# Numbers for the paper", "", "Calibration and coverage", ""]
    report += table(nums["calibration"], ["model", "null_fpr", "null_cells", "text_controls", "image_cells", "median_rho_vis"])
    report += ["", f"Statistics against the behavioural gap ({len(points)} model-task pairs)", ""]
    report += table(stats, ["statistic", "needs_labels", "pairs", "spearman", "kendall", "auroc"]) if stats else \
        ["(needs three or more model-task pairs with run_validation results)"]
    report += ["", "Decomposition: shares of S_off(full), image tasks", ""]
    report += table(nums["decomposition"], ["model", "tasks", "text_alone", "presence", "content", "pairing"])
    report += ["", "Layer profile of the visual share", ""]
    report += table(nums["layers"], ["model", "tasks", "peak_depth", "peak", "last_layer"])
    report += ["", "Learning-law slopes (pairing significant at two or more basket sizes)", ""]
    report += table(nums["slopes"], ["model", "task", "slope_logV_P"]) if nums["slopes"] else ["(none)"]
    report += ["", "Mean visual share by basket size", ""]
    report += table(nums["shots"], ["n", "text_versions", "images_qwen", "images_others"])
    report += ["", "Ablations of the test", ""]
    report += table(nums["ablations"], ["variant", "cells", "null_fpr", "image_significant", "spearman_gap"])
    report += ["", "Minutes per cell", ""] + table(nums["minutes_per_cell"], ["model", "minutes"]) + [""]
    return report, nums


def style_comparison(root, cells):
    """Other prompt styles against the plain prompt, on the cells that both have."""
    plain = {(r["model"], r["task"], r["n"]): r for r in cells}
    out = []
    for d in sorted(p for p in root.glob("pairing_*") if p.is_dir()):
        style = d.name[len("pairing_"):]
        other = {(r["model"], r["task"], r["n"]): r for r in load_rows(root, d.name)[1] if r["readout"] == "cells"}
        common = sorted(set(plain) & set(other))
        if not common:
            continue
        row = {"style": style, "cells": len(common)}
        for name, tab in (("plain", plain), (style, other)):
            k, n = share_sig([tab[c]["z_P"] for c in common])
            row.update({f"median_rho_vis_{name}": float(np.nanmedian([tab[c]["rho_vis"] for c in common])),
                        f"significant_{name}": f"{k}/{n}", f"s_off_P_{name}": nanmean([tab[c]["s_off_P"] for c in common])})
        vals = [(validation(root, "validation", *c), validation(root, f"validation_{style}", *c)) for c in common]
        vals = [(a, b) for a, b in vals if a is not None and b is not None]
        row["validation_cells"] = len(vals)
        if vals:
            row.update({"accuracy_full_plain": nanmean([a["full"] for a, _ in vals]),
                        f"accuracy_full_{style}": nanmean([b["full"] for _, b in vals]),
                        "gap_plain": nanmean([a["full"] - a["shuf_a"] for a, _ in vals]),
                        f"gap_{style}": nanmean([b["full"] - b["shuf_a"] for _, b in vals])})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    root = Path(cfg["out_dir"])
    out = root / "summary"
    (out / "figs").mkdir(parents=True, exist_ok=True)

    results, rows = load_rows(root, "pairing")
    if not rows:
        log("no finished pairing cells yet")
        return
    write_csv(rows, out / "pairing.csv")
    cells = [r for r in rows if r["readout"] == "cells"]
    checks, report = {}, ["# Pairing test: results", ""]

    k0, n0 = share_sig([r["z_null"] for r in cells])
    kt, nt = share_sig([r["z_P"] for r in cells if not is_image(r["task"])])
    checks["E0"] = {"null_false_positive_rate": k0 / n0 if n0 else float("nan"), "n_cells": n0,
                    "text_versions_significant": kt / nt if nt else float("nan")}
    checks["E0"]["pass"] = bool(checks["E0"]["null_false_positive_rate"] <= 0.05)
    report += ["## E0 calibration", "", "```", str(checks["E0"]), "```", ""]

    report += ["## E1 visual share (cells readout)", "", "| model | task | n | rho_vis | z(P) | z(null) |",
               "| --- | --- | --- | --- | --- | --- |"]
    report += [f"| {r['model']} | {r['task']} | {r['n']} | {r['rho_vis']:.3f} | {r['z_P']:.2f} | {r['z_null']:.2f} |"
               for r in cells]
    report.append("")

    pairs, pairs_text = [], []
    for r in cells:
        v = validation(root, "validation", r["model"], r["task"], r["n"])
        if v is None:
            continue
        pairs.append((r["rho_vis"], v["full"] - v["shuf_a"]))
        if "text" in v:
            pairs_text.append((r["rho_vis"], v["full"] - v["text"]))
    e2 = {"n_pairs": len(pairs)}
    for key, ps in (("spearman_vs_shuffled_gap", pairs), ("spearman_vs_text_gap", pairs_text)):
        ok = [(a, b) for a, b in ps if np.isfinite(a)]
        e2[key] = float(spearmanr(*zip(*ok))[0]) if len(ok) >= 3 else float("nan")
    e2["pass"] = bool(e2["spearman_vs_shuffled_gap"] >= 0.7)
    e2["falsified"] = bool(e2["spearman_vs_shuffled_gap"] < 0.3)
    checks["E2"] = e2
    report += ["## E2 validation", "", "```", str(e2), "```", ""]

    laws = []
    for (model, task), grp in sorted(_groups(cells).items()):
        grp = sorted(grp, key=lambda r: r["n"])
        _, slope = loglog_fit([r["n"] for r in grp], [r["V_P"] for r in grp])
        laws.append({"model": model, "task": task, "slope_logV_P": slope, "ns": [r["n"] for r in grp]})
    write_csv(laws, out / "learning_law.csv")
    checks["E3"] = laws
    report += ["## E3 learning law: slope of log V(P) on log n", "", "| model | task | slope |", "| --- | --- | --- |"]
    report += [f"| {r['model']} | {r['task']} | {r['slope_logV_P']:.2f} |" for r in laws]
    report.append("")

    for model in sorted({r["model"] for r in results}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for r in (x for x in results if x["model"] == model):
            label = f"{r['task']} n={r['n']}"
            axes[0].plot(r["layers"]["rho_vis"], label=label)
            axes[1].plot(r["layers"]["z"], label=label)
        axes[0].set_title(f"{model}: rho_vis by layer", fontsize=9)
        axes[1].set_title(f"{model}: z(P) by layer", fontsize=9)
        axes[1].axhline(Z, color="k", lw=0.8, ls="--")
        for ax in axes:
            ax.set_xlabel("layer")
            ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "figs" / f"layers_{slug(model)}.png", dpi=150)
        plt.close(fig)
    report += ["## E4 layer profiles", "", "See figs/layers_<model>.png.", ""]

    rng = np.random.default_rng(cfg["seed"])
    hits = {}
    for r in cells:
        b = next((i for i, (lo, hi) in enumerate(POWER_BINS) if lo <= r["rho_vis"] < hi), None)
        if b is None:
            continue
        G = np.load(root / "pairing" / slug(r["model"]) / r["task"] / f"n{r['n']}.npz")["cells_P"]
        for k in (k for k in POWER_KS if k <= r["K"]):
            subsets = [np.arange(k)] if k == r["K"] else [rng.choice(r["K"], k, replace=False) for _ in range(POWER_DRAWS)]
            z = np.array([z_stat(G[np.ix_(s, s)], r["n"]) for s in subsets])
            hits.setdefault((b, k), []).append(float(np.mean(z > Z)))
    power = [{"rho_vis_bin": f"{POWER_BINS[b][0]}-{POWER_BINS[b][1]}", "K": k, "n_cells": len(v),
              "detection_rate": float(np.mean(v))} for (b, k), v in sorted(hits.items())]
    write_csv(power, out / "power.csv")
    checks["E5"] = power
    report += ["## E5 power: detection rate on random subsets of k baskets", "",
               "| rho_vis bin | k | cells | detection rate |", "| --- | --- | --- | --- |"]
    report += [f"| {p['rho_vis_bin']} | {p['K']} | {p['n_cells']} | {p['detection_rate']:.2f} |" for p in power]
    report.append("")
    fig, ax = plt.subplots(figsize=(5, 4))
    for label in dict.fromkeys(p["rho_vis_bin"] for p in power):
        grp = [p for p in power if p["rho_vis_bin"] == label]
        ax.plot([p["K"] for p in grp], [p["detection_rate"] for p in grp], marker="o", label=f"rho_vis {label}")
    ax.set_xlabel("baskets k")
    ax.set_ylabel("detection rate")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figs" / "power.png", dpi=150)
    plt.close(fig)

    paper, nums = paper_numbers(root, results, rows)
    report += paper
    for name in ("calibration", "validation", "validation_points", "decomposition", "shots", "ablations"):
        write_csv(nums[name], out / f"{name}.csv")
    styles = style_comparison(root, cells)
    nums["styles"] = styles
    if styles:
        write_csv(styles, out / "styles.csv")
        report += ["# Prompt styles against the plain prompt (cells that both have)", ""]
        for s in styles:
            report += [f"- {s['style']}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                      for k, v in s.items() if k != "style")]
        report.append("")

    save_json(nums, out / "paper_numbers.json")
    save_json(checks, out / "checks.json")
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))


def _groups(rows):
    out = {}
    for r in rows:
        out.setdefault((r["model"], r["task"]), []).append(r)
    return out


if __name__ == "__main__":
    main()

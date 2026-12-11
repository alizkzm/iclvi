"""VL-ICL Bench image-to-text tasks and their text versions (Zong et al., ICLR 2025).

Data: Hugging Face dataset ys-zong/VL-ICL, one folder per task with query.json, support.json and,
for image tasks, query.zip and support.zip. Image paths in the JSON files are relative to the data folder.

A demonstration "shot" is a list of items, each {"images": [paths], "question": str, "answer": str}.
One shot is one item, except Fast Open MiniImageNet (one image of each of two classes) and
Fast Matching MiniImageNet (one matching and one non-matching pair), as in VL-ICL's select_demonstration.
"""
import json
import random
import re
import zipfile
from pathlib import Path

from PIL import Image

REPO = "ys-zong/VL-ICL"
OPS = {"+": 0, "-": 1, "x": 2}

_COUNT = "Find objects of the given type, induce what operation to use and calculate the result."
_OP = "Induce the mathematical operator and calculate the result."
_OP2 = "Induce the mathematical operator between the two images and calculate the result."

TASKS = {
    "open_mi": {"kind": "episode", "images": True, "scorer": "exact",
                "instruction": "Answer the question with a single word or phase."},
    "matching_mi": {"kind": "matching", "images": True, "scorer": "yesno",
                    "instruction": "Determine the output for the new pair of images."},
    "clevr": {"kind": "shared", "images": True, "scorer": "exact", "instruction": _COUNT},
    "operator_induction": {"kind": "operator", "images": True, "scorer": "number", "instruction": _OP},
    "operator_induction_interleaved": {"kind": "operator", "images": True, "scorer": "number", "instruction": _OP2},
    "textocr": {"kind": "shared", "images": True, "scorer": "exact",
                "instruction": "Answer with the text inside the red box."},
    "operator_induction_text": {"kind": "operator", "images": False, "scorer": "number", "instruction": _OP},
    "operator_induction_interleaved_text": {"kind": "operator", "images": False, "scorer": "number",
                                            "instruction": _OP2},
    "clevr_text": {"kind": "shared", "images": False, "scorer": "exact", "instruction": _COUNT},
}


def download(data_dir, tasks):
    """Fetch every file of each task folder and unzip the archives once; a .ready file marks a finished task. (Not every
    task has both archives: operator_induction_interleaved ships only support.zip.)"""
    from huggingface_hub import HfApi, hf_hub_download
    data_dir = Path(data_dir)
    api = HfApi()
    for task in tasks:
        tdir = data_dir / task
        if (tdir / ".ready").exists():
            continue
        names = [f.path.split("/")[-1] for f in api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=task)]
        for name in names:
            hf_hub_download(REPO, f"{task}/{name}", repo_type="dataset", local_dir=data_dir)
        for name in names:
            if name.endswith(".zip"):
                with zipfile.ZipFile(tdir / name) as z:
                    z.extractall(tdir)
        (tdir / ".ready").touch()


def load(data_dir, task):
    tdir = Path(data_dir) / task
    return (json.loads((tdir / "query.json").read_text(encoding="utf-8")),
            json.loads((tdir / "support.json").read_text(encoding="utf-8")))


def query_subset(queries, n, seed):
    """A fixed random subset of n queries (all of them when n is larger)."""
    return random.Random(f"{seed}-queries").sample(queries, min(n, len(queries)))


def item(images, question, answer):
    return {"images": list(images), "question": question, "answer": str(answer)}


def query_item(q):
    return item(q.get("image", []), q["question"], q["answer"])


def pool(task, q, support, seed):
    """Every shot available to query q, in a fixed order that depends on seed."""
    kind = TASKS[task]["kind"]
    if kind == "episode":
        rng = random.Random(f"{seed}-{q['id']}")
        other = rng.choice([c for c in q["classes"] if c != q["answer"]])
        order = [q["answer"], other]
        rng.shuffle(order)
        n_img = min(len(q["support"][c]["images"]) for c in order)
        return [[item([q["support"][c]["images"][i]], "This is a", c) for c in order] for i in range(n_img)]
    order = list(range(len(support)))
    random.Random(f"{seed}-{task}").shuffle(order)
    if kind == "matching":
        return [[item(support[i][k]["image"], support[i][k]["question"], support[i][k]["answer"])
                 for k in ("same", "diff")] for i in order]
    if kind == "operator":
        op = OPS[q["operator"]]
        return [[item(support[i].get("image", []), support[i]["question"], support[i]["answer"][op])] for i in order]
    return [[item(support[i].get("image", []), support[i]["question"], support[i]["answer"])] for i in order]


def episode_reserve(task, q, used_classes):
    """Fast Open MiniImageNet: images of the episode's other classes, used when shuffling needs outside images."""
    return [item([path], "This is a", c) for c in q["classes"] if c not in used_classes
            for path in q["support"][c]["images"]]


def sample_shots(task, q, support, s, draw, seed):
    """VL-ICL's demonstration sampling for one query: s shots, drawn afresh for every query."""
    shots = pool(task, q, support, f"{seed}-{draw}")
    if TASKS[task]["kind"] == "episode":
        return shots[:s]
    return random.Random(f"{seed}-{draw}-{q['id']}").sample(shots, s)


def answer_vocab(task, queries, support, cap=200):
    """Answer strings whose first tokens join the readout cells; empty when there are too many (TextOCR)."""
    kind = TASKS[task]["kind"]
    if kind == "episode":
        vocab = {c for q in queries for c in q["classes"]}
    elif kind == "matching":
        vocab = {"Yes", "No"}
    elif kind == "operator":
        vocab = {str(a) for s in support for a in s["answer"]}
    else:
        vocab = {str(s["answer"]) for s in support}
    return sorted(vocab) if len(vocab) <= cap else []


def score(task, prediction, answer):
    """VL-ICL scoring: cut at the first newline (else the first period), then exact match, yes/no, or the first integer."""
    p = prediction.strip().strip("\n")
    cut = p.find("\n")
    if cut <= 0:
        cut = p.find(".")
    if cut > 0:
        p = p[:cut]
    scorer = TASKS[task]["scorer"]
    if scorer == "number":
        m = re.search(r"-?\d+", p)
        return float(m is not None and int(m.group()) == int(answer))
    if scorer == "yesno":
        return float(("yes" in p.lower()) == (str(answer).lower() == "yes"))
    return float(p.lower() == str(answer).lower())


class Images:
    """Loads images once, resized so the longer side is at most `size` pixels."""

    def __init__(self, data_dir, size):
        self.dir, self.size, self.cache = Path(data_dir), size, {}

    def get(self, rel):
        if rel not in self.cache:
            if len(self.cache) > 4000:
                self.cache.clear()
            im = Image.open(self.dir / rel).convert("RGB")
            im.thumbnail((self.size, self.size))
            self.cache[rel] = im
        return self.cache[rel]

    def blank(self, rel):
        return Image.new("RGB", self.get(rel).size, (128, 128, 128))

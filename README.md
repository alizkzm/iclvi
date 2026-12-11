# Do VLMs Read the Pairs? A Label-Free Test of Correspondence Use in Multimodal In-Context Learning

Code for the CVPR 2027 submission of the same title (under review). The Python package is `iclvi`.

PairSwap tests whether a vision-language model uses the pairing between each demonstration image and its answer.
On the same set of demonstrations it compares correctly paired images with the same images moved to demonstrations
with other answers. Every token of the prompt stays the same; only the image-answer correspondence is broken. The
test keeps only the change in the model's answers on unlabelled queries that disjoint sets of demonstrations
(baskets) reproduce.

| Version | Demonstration images |
| --- | --- |
| `full` | as given |
| `shuf_a`, `shuf_b` | each demonstration's images moved to a demonstration with a different answer, by two independent derangements (for text tasks the question text is moved instead) |
| `blank` | grey images of the same size |
| `text` | no demonstration images (the query keeps its image) |

Components per basket:

- `P` = full - (shuf_a + shuf_b) / 2, the pairing signal;
- `P0` = shuf_a - shuf_b, the null, with mean zero by construction;
- `presence` = blank - text;
- `content` = shuffled - blank.

For each component the code reports S_off over K disjoint baskets, its jackknife error and z = S_off / error. The
visual share is rho_vis = S_off(P) / S_off(full). There are two readouts: the Fisher-whitened answer distribution and
the last-token hidden state. The hidden state is taken at every layer, which gives the layer profile.

**Models** (`configs/full.yaml`): IDEFICS2-8B, Mantis-Idefics2-8B, LLaVA-OneVision 0.5B and 7B, Qwen2-VL-7B and
Qwen2.5-VL-7B. **Tasks:** the six image-to-text tasks of VL-ICL Bench and the text versions of Operator Induction,
Interleaved Operator Induction and CLEVR.

## Installation

```bash
pip install -r requirements.txt           # install a CUDA build of torch first if needed
export HF_HOME=/path/with/space/hf_cache
```

## Running

```bash
bash run_pilot.sh                          # small run: one small model, one image task and its text version
bash run_full.sh                           # the full run
bash run_intervention.sh                   # prompt styles plain / instruct / indexed on a subset
```

The scripts use `$PY` (default `python`) and run these steps:

| Step | Module | What it does | Saved per (resume unit) |
| --- | --- | --- | --- |
| data | `iclvi.prepare_data` | downloads and unzips VL-ICL Bench (`ys-zong/VL-ICL`) | task (`.ready`) |
| pairing test | `iclvi.run_pairing` | all versions of K baskets, then readouts, Grams and statistics | `pairing/<model>/<task>/n<n>.json` and `.npz` |
| behavioural check | `iclvi.run_validation` | accuracy with full, shuffled and no demonstration images (labels used only to score) | `validation/<model>/<task>.json` |
| summary | `iclvi.summarize` | calibration, the visual-share map, the behavioural comparison, the dependence on the number of shots, layer profiles, power, ablations and prompt styles | `summary/report.md`, `checks.json`, `paper_numbers.json`, `*.csv`, `figs/` |

Every step skips anything already saved, so after a crash you rerun the same command. Results are written atomically
to `results/<pilot|full|intervention>/`, and logs are appended to `results/<run>/logs/`. `run_pairing` and
`run_validation` are independent and can run on different GPUs at the same time; run `summarize` after both have
finished. A model entry in the config can set `query_batch` (pairing) and `gen_batch` (validation); a cell that runs
out of GPU memory is retried with batch size 1.

## Implementation choices

- **Demonstrations follow VL-ICL's rules:** Fast Open MiniImageNet shows one image of each of two classes of the
  query's own episode per shot; Fast Matching shows one matching and one non-matching pair per shot; operator tasks
  relabel the demonstrations with the query's operator.
- **Baskets:** basket i is the i-th block of n shots from a fixed per-query pool, so baskets are disjoint. K is capped
  by the pool size, so Fast Open MiniImageNet gives K = 5 at n = 1 and K = 2 at n = 2. With K = 2 the jackknife
  error, and so z, is undefined.
- **Shuffles:** the derangement keeps the multiset of images. When a basket has no demonstration with another answer,
  as at n = 1, the image comes from the reserve: shots outside every basket, or for Fast Open MiniImageNet the
  episode's other classes. When K * n shots take the whole pool there is no reserve, and the image is taken from
  another demonstration of the same basket. With exactly two demonstrations the derangement is unique, so the two
  shuffles coincide, the null P0 is zero and z(null) is reported as NaN; z(P) still uses the jackknife over baskets.
- **Readout:** next-token log-probabilities of the top 20 zero-shot tokens plus the first tokens of the task's
  answers, plus a remainder cell, whitened with the zero-shot distribution. TextOCR has too many answers, so it uses
  the top tokens only.
- **Prompts and scoring:** prompts follow VL-ICL's layout inside each model's chat template, with VL-ICL's concise
  task descriptions. Validation uses VL-ICL's sampling and scoring, except that integers are parsed with their sign.
  `--style instruct` adds one sentence that tells the model to learn the rule from the examples, and `--style indexed`
  numbers the examples; the zero-shot prompt is the same for every style.
- **Image size:** images are resized so the longer side is `image_size`. Qwen models are capped at `max_pixels`, and
  IDEFICS2 image splitting is off. A cell whose prompt exceeds `max_context` is recorded as missing.
- **Power:** `summarize` reruns the test on random subsets of k in {4, 6, 8, 10} of each cell's K baskets, using
  sub-matrices of the stored Gram of P (50 subsets per cell and k), and reports the detection rate by rho_vis bin.
  No forward passes are needed.
- **Ablations:** `run_pairing` stores, per cell, the Grams stacked over every version and basket (with and without
  Fisher whitening, and on half of the queries). `summarize` derives the ablations from them without new forward
  passes: one shuffle, the diagonal mean instead of S_off, no whitening, 5 baskets, half of the queries, and the
  hidden-state readout.

## License

MIT (see `LICENSE`). VL-ICL Bench and the models keep their own licences.

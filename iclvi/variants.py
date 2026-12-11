"""Demonstration versions for the pairing test.

full      the demonstrations as given
shuf_a/b  each demonstration's pairing unit (its images; its question text for text tasks) moved to a
          demonstration with a different answer, by two independent derangements. The same tokens are
          shown, but the correspondence is broken. When the basket has no demonstration with another
          answer (for example one demonstration), the unit is taken from the reserve: shots outside every
          basket, or for Fast Open MiniImageNet the episode's other classes.
blank     every demonstration image replaced by a grey image of the same size
text      demonstration images removed (the query keeps its image)
"""


def flat(shots):
    return [it for shot in shots for it in shot]


def derange(items, reserve, rng, unit):
    n = len(items)
    best, best_ok = list(range(n)), -1
    for _ in range(200):
        perm = list(range(n))
        rng.shuffle(perm)
        ok = sum(items[perm[j]]["answer"] != items[j]["answer"] for j in range(n))
        if ok > best_ok:
            best, best_ok = perm, ok
        if ok == n:
            break
    out = []
    for j, it in enumerate(items):
        src = items[best[j]]
        if src["answer"] == it["answer"]:
            other = [r for r in reserve if r["answer"] != it["answer"]] or \
                    [r for r in items if r["answer"] != it["answer"]]
            src = rng.choice(other) if other else it
        out.append(dict(it, **{unit: src[unit]}))
    return out


def versions(items, reserve, rng_a, rng_b, has_images, names):
    unit = "images" if has_images else "question"
    v = {"full": items,
         "shuf_a": derange(items, reserve, rng_a, unit),
         "shuf_b": derange(items, reserve, rng_b, unit)}
    if has_images:
        v["blank"] = [dict(it, blank=True) for it in items]
        v["text"] = [dict(it, images=[]) for it in items]
    return {k: v[k] for k in names if k in v}

"""Best design for each chip family, found by a local search that keeps the family fixed.

The open loops let families compete, so a family that starts badly is dropped early. This script gives
every family the same budget: random restarts plus hill climbing, then reports the best of each.
It answers "is the shape important?" fairly. Run: python families.py
"""
import argparse, json, math, os, random, sys

sys.path.insert(0, os.path.dirname(__file__))
import sim  # noqa: E402
import loop  # noqa: E402


def score(g, params):
    try:
        r = sim.evaluate(g, params)
    except ValueError:
        return math.inf, None
    return (r["score"] if r["feasible"] else math.inf), r


def fix(g, family):
    g = dict(g, family=family)
    if family == "flat":
        g["layers"], g["block"] = 1, 1
    elif g["layers"] < 2:
        g["layers"] = 2
    g["block"] = min(g["block"], g["layers"])
    return g


def search(family, budget, seed, params):
    rng = random.Random(seed)
    best, best_s, best_r = None, math.inf, None
    starts = [fix(s, family) for s in loop.SEEDS]
    for restart in range(8):
        g = starts[restart % len(starts)]
        for _ in range(3 * restart):
            g = fix(loop.mutate(g, rng), family)
        s, r = score(g, params)
        for _ in range(budget // 8):
            c = fix(loop.mutate(g, rng), family)
            cs, cr = score(c, params)
            if cs <= s:
                g, s, r = c, cs, cr
        if s < best_s:
            best, best_s, best_r = g, s, r
    return best, best_r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default="{}", help="JSON overrides of sim.PARAMS")
    args = ap.parse_args()
    params = json.loads(args.params)
    for fam in sim.RANGES["family"]:
        g, r = search(fam, args.budget, args.seed, params)
        print(json.dumps(dict(family=fam, params=params, genome=g, result=r)))

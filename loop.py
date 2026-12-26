"""Generations of chip architecture, scored by sim.py.

Two arms, each with its own archive:
- llm: Claude proposes a child genome from a parent, the archive's best designs and their
  score breakdowns. The served model is read from the CLI's usage log.
- random: the same parent choice, but the child is a random mutation of one to three fields.
  It is the baseline that the llm arm must beat at the same number of designs.

Parents are chosen by archive sampling: better rank, fewer children.
The search is open: family, layers, links, memory, coolant and voltage are all in the genome.

Run: python loop.py --arm llm --iterations 40 (needs the Claude Code CLI, signed in)
"""
import argparse, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim  # noqa: E402

# four starting families from the literature, plus a sphere and a folded sheet with tracts
SEEDS = [
    sim.WAFER,                                                                     # A: flat tiled wafer
    dict(sim.WAFER, family="stack", layers=2, block=2, memory="stacked"),          # B: bonded wafer pair
    dict(sim.WAFER, family="stack", layers=8, block=2, gap_mm=0.1, memory="stacked"),  # C: cooled sandwiches
    dict(sim.WAFER, cim_frac=0.5),                                                 # D: analog live core
    sim.SPHERE,                                                                    # the sphere as drawn
    dict(sim.WAFER, family="folded", layers=26, block=1, gap_mm=0.1, express_frac=0.3),
]

KEYS = ("score", "energy_kusd", "silicon_kusd", "energy_pj_per_op", "compute_pj_per_op", "wire_pj_per_op", "mem_pj_per_op", "leak_pj_per_op",
        "power_kw", "logic_area_cm2", "total_area_cm2", "mean_wire_mm", "p99_wire_mm", "junction_rise_k", "film_rise_k",
        "stack_yield", "volume_l", "layer_shapes", "dbpb", "feasible", "why")

SYSTEM = "You design computer chip architectures for a simulator. Reply with text only, no tools."


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def pick_parent(archive, rng):
    ok = [a for a in archive if a["result"]["feasible"]] or archive
    ranked = sorted(ok, key=lambda a: a["result"]["score"])
    kids = {}
    for a in archive:
        if a.get("parent") is not None:
            kids[a["parent"]] = kids.get(a["parent"], 0) + 1
    w = [1 / (1 + math.exp((i - 3) / 2)) / (1 + kids.get(a["id"], 0)) for i, a in enumerate(ranked)]
    return rng.choices(ranked, weights=w)[0]


def mutate(g, rng):
    c = dict(g)
    for k in rng.sample(list(sim.RANGES), rng.randint(1, 3)):
        r = sim.RANGES[k]
        if isinstance(r[0], (str, bool)):
            c[k] = rng.choice(r)
        elif k in ("layers", "block"):
            c[k] = int(min(r[1], max(r[0], round(c[k] * math.exp(rng.gauss(0, 0.7))))))
        else:
            span = r[1] - r[0]
            c[k] = round(min(r[1], max(r[0], c[k] + rng.gauss(0, 0.25) * span)), 4)
    if c["family"] == "flat":
        c["layers"] = 1
    elif c["layers"] == 1:
        c["layers"] = 2
    c["block"] = int(min(c["block"], c["layers"]))
    if 0 < c["gap_mm"] < 0.1:
        c["gap_mm"] = 0.0 if c["gap_mm"] < 0.05 else 0.1
    return c


def brief(a):
    r = a["result"]
    return {"id": a["id"], "genome": a["genome"], **{k: r[k] for k in KEYS}}


def prompt_for(parent, archive):
    top = sorted([a for a in archive if a["result"]["feasible"]], key=lambda a: a["result"]["score"])[:8]
    bad = [a for a in archive[-12:] if not a["result"]["feasible"]][-4:]
    return f"""You are evolving a compute chip's whole architecture. A simulator scores each design.
Lower score is better: three years' cost of ownership in thousands of dollars for a fixed workload (energy, plus silicon, bonding, gaps and memory divided by the stack yield), plus 0.5% per distinct layer shape.
A design must be feasible: junction rise <= 55 K, quality loss <= 0.01 bits per byte, volume <= 20 L, an open torus hole.

The simulator's model, in its own words:
{sim.__doc__}

Genome fields and their allowed values (exactly these fields, no others):
{json.dumps(sim.RANGES)}

Constants the simulator uses:
{json.dumps({k: v for k, v in sim.PARAMS.items()}, default=str)}

The best feasible designs so far:
{json.dumps([brief(a) for a in top], indent=0)}

Recent infeasible designs and why:
{json.dumps([{"genome": a["genome"], "why": a["result"]["why"]} for a in bad], indent=0)}

The parent you start from:
{json.dumps(brief(parent), indent=0)}

Propose ONE new design that you expect to beat the best score. Do not limit yourself to the parent's family: any family, layer count, link pitch, express links, memory placement, coolant and voltage is allowed. Think about which term dominates the energy and attack it, while staying feasible.

Reply with one line starting "Rationale:" (at most 40 words), then the genome as a single JSON object in a ```json block."""


def parse(text):
    import re
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S) or re.findall(r"(\{[^{}]*\"family\"[^{}]*\})", text, re.S)
    if not m:
        raise ValueError("no JSON genome in the reply")
    g = json.loads(m[-1])
    why = re.search(r"Rationale:\s*(.*)", text)
    return g, (why.group(1).strip()[:300] if why else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["llm", "random"], required=True)
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--dir", default=None)
    p.add_argument("--llm", default="claude-opus-5-6")
    p.add_argument("--effort", default="high")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    d = args.dir or os.path.join(HERE, "runs", args.arm)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "archive.jsonl")
    archive = load(path)
    rng = random.Random(args.seed + len(archive))

    def add(entry):
        archive.append(entry)
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    if not archive:
        for i, g in enumerate(SEEDS):
            add(dict(id=i, parent=None, arm="seed", genome=g, result=sim.evaluate(g), t=time.time()))

    from propose import propose_cli
    for _ in range(args.iterations):
        parent = pick_parent(archive, rng)
        entry = dict(id=len(archive), parent=parent["id"], arm=args.arm, t=time.time())
        try:
            if args.arm == "random":
                g, why, model = mutate(parent["genome"], rng), "random mutation", "none"
            else:
                text, stop, model = propose_cli(prompt_for(parent, archive), args, system=SYSTEM)
                g, why = parse(text)
            entry.update(genome=g, rationale=why, model=model, result=sim.evaluate(g))
        except Exception as e:  # a bad proposal is logged and counted, never silently skipped
            entry.update(genome=locals().get("g"), rationale=str(e)[:300], model=locals().get("model", ""),
                         result=dict(feasible=False, why=f"invalid: {e}"[:300], score=float("inf")))
        add(entry)
        best = min((a for a in archive if a["result"].get("feasible")), key=lambda a: a["result"]["score"])
        r = entry["result"]
        print(f"[{args.arm} {entry['id']}] score {r.get('score')} feasible {r.get('feasible')} "
              f"{r.get('why','')[:60]} | best {best['result']['score']} (#{best['id']} {best['genome']['family']})",
              flush=True)


if __name__ == "__main__":
    main()

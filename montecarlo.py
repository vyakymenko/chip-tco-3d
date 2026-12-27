"""Monte Carlo over the simulator's rough constants.

The paper's ranking rests on many rough constants. This script draws each of them from a stated range (CONSTANTS),
re-scores the paper's designs under each draw (DESIGNS), and for the first draws also re-optimises the best flat
and the best stack design with the search of families.py, since a fixed design understates whichever side the new
constants favour. It reports the stack's lead over the best flat design and over the wafer, the chance that the
stack wins, the cross-chip traffic share at which the two break even, and which constants move the lead most.

Each draw has its own seed, (seed, draw), so a rerun gives the same rows with any number of workers. Rows go to a
JSONL file as they finish: a stopped run keeps them, and a rerun with the same settings adds only the missing ones.

Run: python montecarlo.py --plan      # the plan and its expected time, then stop
     python montecarlo.py             # fills about 8 hours on 14 workers
     python montecarlo.py --summary   # summarise the rows written so far
     python montecarlo.py --table     # the constants and their ranges as a Markdown table
"""
import argparse, collections, copy, hashlib, json, math, multiprocessing, os, random, re, signal, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim  # noqa: E402
import loop  # noqa: E402
from families import fix as family_fix, score as family_score, search as family_search  # noqa: E402


# --- the constants and their ranges -------------------------------------------------------------------------
# Rules. A constant marked rough or est. is log-uniform from 0.5 to 2 times the paper's value, as the review
# asked. A constant with a published range ([review: a-b] in sim.py) is triangular in log space over that range,
# with its mode at the paper's value. A constant taken from one published figure is log-uniform within 1.5 times
# it either way. Exceptions say why. "App. A" is the paper's table of constants.

def rough(name, at, base, why, lo=0.5, hi=2.0, loss=False):
    """Log-uniform from lo to hi times the paper's value."""
    return dict(name=name, at=at if isinstance(at, list) else [at], base=base, lo=base * lo, hi=base * hi,
                dist="log", why=why, loss=loss)


def spread(name, at, base, lo, hi, dist, why):
    """A stated range: dist is "logtri" or "tri" (mode at the paper's value) or "uniform"."""
    return dict(name=name, at=at if isinstance(at, list) else [at], base=base, lo=lo, hi=hi, dist=dist, why=why,
                loss=False)


CITED = dict(lo=1 / 1.5, hi=1.5)
FLUID = ["coolant.dielectric", "coolant.two_phase"]   # the same dielectric fluid, boiling or not

CONSTANTS = [
    # the job and its silicon
    rough("ops", "ops", 3.0e16, "job size, est. (App. A 'Workload')"),
    rough("density0", "density0_ops_cm2", 6.5e13, "logic throughput per cm2, est. (App. A: fills about one wafer)"),
    rough("mem_bytes", "mem_bytes", 1.0e9, "store size, est. (App. A 'Workload, 1 GB')"),
    spread("vt", "vt", 0.30, 0.25, 0.35, "tri", "alpha-power fit (Sakurai and Newton); the threshold depends on "
           "the process, +-0.05 V assumed"),
    spread("alpha", "alpha", 1.3, 1.1, 1.5, "tri", "alpha-power fit (Sakurai and Newton); +-0.2 assumed"),
    rough("leak", "leak_w_cm2", 0.4, "leakage at 0.8 V, rough (sim.py)"),
    rough("spare_area", "spare_area", 0.05, "spare cores of a single die; not marked in sim.py, but it is the "
          "flat side of the yield model"),
    # energy per operation
    spread("e_mac", "e_mac_pj", 0.36, 0.36, 0.50, "logtri", "digital 8-bit operation, sim.py [review: 0.36-0.5]; "
           "the paper sits at the low end"),
    spread("e_mac_analog", "e_mac_analog_pj", 0.25, 0.10, 0.40, "logtri", "analog operation, sim.py "
           "[review: 0.10-0.40]"),
    rough("e_analog_write", "e_analog_write_pj", 0.05, "amortized analog writes, rough (sim.py)"),
    spread("live_share", "live_share", 0.6, 0.3, 0.9, "uniform", "share of operations in the live set, est.; "
           "0.5 to 1.5 times, since a share must stay below 1"),
    rough("analog_density", "analog_w_mm2", 29000.0, "analog weights per mm2, est. from Le Gallo 2022 (App. A)"),
    # wires and links
    rough("g", "global_frac", 0.001, "cross-chip traffic share, est. (App. A); the paper's Table 2 sweeps it "
          "wider, and each row also gives the break-even g"),
    rough("link_rate", "link_rate_bps", 4e9, "one vertical signal's rate, rough; it also stands in for the "
          "hard-coded bond pitch rule, which sets the cap that the same demand meets"),
    spread("e_lat", "e_lat_pj_bit_mm", 0.16, 0.10, 0.25, "logtri", "lateral wire, sim.py [review: 0.10-0.25], "
           "Dalorex"),
    spread("e_bond", "e_cross_bond_pj_bit", 0.05, 0.01, 0.25, "logtri", "bonded crossing, sim.py "
           "[review: 0.01-0.25], UCIe"),
    rough("e_gap", "e_cross_gap_pj_bit", 0.25, "crossing a gap's pins, rough (sim.py)"),
    rough("e_express", "e_express_pj_bit_mm", 0.05, "express link per mm, rough (sim.py)"),
    rough("e_express_end", "e_express_end_pj_bit", 0.3, "express link ends, rough (App. A)"),
    rough("express_volume", "express_volume", 0.8, "volume of express tracts, rough (sim.py)"),
    rough("gap_pins", "pin_signals_mm2", 100.0, "signals through a gap's pins, one figure from Brunschwiler 2009",
          **CITED),
    # memory
    rough("mem_bytes_per_op", "mem_bytes_per_op", 0.03, "weights fetched per operation, rough (sim.py)"),
    rough("e_sram", "e_mem_pj_byte.near", 0.8, "SRAM access, one figure (App. A: d-Matrix, Li 2026)", **CITED),
    rough("e_dram", "e_mem_pj_byte.stacked", 5.6, "bonded DRAM access, one figure (App. A)", **CITED),
    rough("e_hbm", "e_mem_pj_byte.offchip", 19.2, "HBM access, one figure (App. A)", **CITED),
    rough("sram_density", "mem_density_mb_mm2.near", 0.5, "SRAM per mm2 of a whole chip, est. (App. A)"),
    rough("dram_density", "mem_density_mb_mm2.stacked", 20.0, "bonded DRAM per mm2, one figure (App. A: d-Matrix)",
          **CITED),
    # heat
    spread("k_si", "k_si", 150.0, 110.0, 150.0, "uniform", "silicon conducts about 150 W/m/K at room "
           "temperature and about 110 near 100 C"),
    rough("k_stack", "k_stack", 30.0, "a bonded stack's conductivity; not marked in sim.py, but wiring and bond "
          "layers conduct far worse than bulk silicon"),
    rough("bond_t", "bond_t_mm", 0.005, "bond layer thickness; not marked in sim.py; hybrid bonds are thinner, "
          "microbumps thicker"),
    spread("fluid_k", [f + ".k" for f in FLUID], 0.065, 0.055, 0.075, "uniform", "dielectric fluid "
           "conductivity; spread between fluorinated fluids (assumed)"),
    rough("fluid_mu", [f + ".mu" for f in FLUID], 0.0007, "dielectric fluid viscosity; it differs most between "
          "fluids (assumed)"),
    rough("boil_gain", "coolant.two_phase.boost", 5.0, "two-phase gain over single phase, rough (App. A)"),
    rough("boil_h", "coolant.two_phase.h", 2.0e4, "two-phase film coefficient, rough (sim.py)"),
    rough("boil_cap", "coolant.two_phase.max_w_cm2", 100.0, "two-phase cap in W/cm2, rough (App. A); the paper "
          "also tests 50"),
    rough("kappa", "kappa_100um", 1.1e-10, "pin-fin permeability, one figure from Brunschwiler 2009; the paper's "
          "pessimistic setting halves it", lo=0.5, hi=1.5),
    spread("cold_plate", "cold_plate_w_cm2", 50.0, 30.0, 50.0, "tri", "cold plate limit, sim.py [review: <= 50]; "
           "the paper's pessimistic setting uses 30"),
    rough("cold_plate_h", "cold_plate_h", 2.0e4, "cold plate film, rough (sim.py)"),
    # yield, drawn as the loss (1 - yield)
    rough("bond_loss", "bond_yield.0", 0.005, "loss per bonded face at coarse pitch, 1 - 0.995 (App. A: "
          "SemiAnalysis, range guessed)", loss=True),
    rough("bond_pitch_term", "bond_yield.1", 0.03, "extra loss times pitch in um, range guessed (App. A)"),
    rough("gap_loss", "gap_yield", 0.005, "loss per coolant gap, 1 - 0.995, rough (App. A)", loss=True),
    # prices
    rough("usd_kwh", "usd_kwh", 0.10, "energy price, assumed (App. A); the paper's dear-power setting doubles it"),
    rough("usd_si", "usd_cm2_si", 25.0, "processed die per cm2, rough (App. A); the paper also halves it"),
    rough("usd_bond", "usd_cm2_bond", 3.0, "bonded face per cm2, rough (App. A)"),
    rough("usd_gap", "usd_cm2_gap", 5.0, "coolant gap and face plate per cm2, rough (App. A)"),
    rough("usd_hbm", "usd_gb_hbm", 15.0, "off-chip memory per GB, rough (App. A)"),
    rough("usd_express", "usd_cm2_express", 8.0, "express tracts per cm2, rough (App. A)"),
]

# Held at the paper's value. Constants written into sim.evaluate itself (the bond pitch rule 0.5e6/p^2, laminar
# Nu = 8.23, pump efficiency 0.5, the untapered sphere's 1.4, the 3 K two-phase rise, 0.5% per die shape and the
# analog store's 0.3) are not in PARAMS and are also held.
FIXED = {
    "v0": "the reference voltage of the other constants, a definition",
    "years": "the length of the cost window defines the score",
    "live_weights": "the size of the live set is part of the workload's definition",
    "store_share": "matters only for an analog store, which always fails the quality limit",
    "dbpb_live_cim": "measured by a noise test (sim.py docstring), not estimated",
    "dbpb_store_analog": "measured by a noise test (sim.py docstring), not estimated",
    "dbpb_max": "a limit, not a constant of nature",
    "junction_rise_max_k": "a limit, not a constant of nature",
    "volume_max_l": "a limit, not a constant of nature",
    "gap_dp_pa": "an operating point the designer picks (App. A: assumed)",
    "gap_dt_k": "an operating point the designer picks (App. A: assumed)",
    "mem_density_mb_mm2.offchip": "off-chip memory takes no die area, by definition",
    **{f"coolant.water.{k}": "textbook property of water" for k in ("k", "rho", "cp", "mu")},
    **{f"{f}.{k}": "the fluid's spread is drawn through its conductivity and viscosity" for f in FLUID
       for k in ("rho", "cp")},
}

NAMES = [c["name"] for c in CONSTANTS]
G_INDEX = NAMES.index("g")


def get_path(d, path):
    for k in path.split("."):
        d = d[int(k)] if k.isdigit() else d[k]
    return d


def set_path(d, path, v):
    *head, last = path.split(".")
    for k in head:
        d = d[int(k)] if k.isdigit() else d[k]
    d[int(last) if last.isdigit() else last] = v


def base_x():
    return [c["base"] for c in CONSTANTS]


def params_for(x):
    """A full copy of sim.PARAMS with each drawn constant set."""
    p = copy.deepcopy(sim.PARAMS)
    p["bond_yield"] = list(p["bond_yield"])
    for c, v in zip(CONSTANTS, x):
        for path in c["at"]:
            set_path(p, path, round(1 - v, 12) if c["loss"] else v)
    p["bond_yield"] = tuple(p["bond_yield"])
    return p


def _tri(u, a, m, b):
    """Inverse CDF of a triangular law on [a, b] with mode m."""
    if u < (m - a) / (b - a):
        return a + math.sqrt(u * (b - a) * (m - a))
    return b - math.sqrt((1 - u) * (b - a) * (b - m))


def quantile(c, u):
    lo, hi, m = c["lo"], c["hi"], c["base"]
    if c["dist"] == "log":
        return lo * (hi / lo) ** u
    if c["dist"] == "logtri":
        return math.exp(_tri(u, math.log(lo), math.log(m), math.log(hi)))
    if c["dist"] == "tri":
        return _tri(u, lo, m, hi)
    return lo + u * (hi - lo)


def draw(seed, i):
    """The constants of draw i: one uniform number per constant from the stream (seed, i), 6 significant digits."""
    u = np.random.default_rng([seed, i]).random(len(CONSTANTS))
    return [float(f"{quantile(c, ui):.6g}") for c, ui in zip(CONSTANTS, u)]


# --- the paper's designs ------------------------------------------------------------------------------------
DESIGNS = dict(
    # the winner: data/llm_archive.jsonl id 27, 19 round dies in blocks of 7, 7 and 5 (paper Table 1, 44.79)
    winner=dict(family="cylinder", layers=19, block=7, t_si_mm=0.03, gap_mm=0.247, taper=False, coolant="two_phase",
                v_pitch_um=50.0, express_frac=0.0, memory="near", cim_frac=0.0, store="digital", voltage=0.6183),
    # the WSE-3-like flat wafer, sim.WAFER (paper Table 1, 58.84)
    wafer=dict(sim.WAFER),
    # the best of each family, data/families/default_seed0.jsonl (paper Table 2, base seed 0)
    best_flat=dict(family="flat", layers=1, block=1, t_si_mm=0.2667, gap_mm=0.2081, taper=True, coolant="two_phase",
                   v_pitch_um=45.2179, express_frac=0.5, memory="near", cim_frac=0.0, store="digital",
                   voltage=0.6345),
    square_stack=dict(family="stack", layers=19, block=7, t_si_mm=0.3761, gap_mm=1.3683, taper=False,
                      coolant="two_phase", v_pitch_um=50.0, express_frac=0.0, memory="near", cim_frac=0.0,
                      store="digital", voltage=0.6251),
    disc_stack=dict(family="cylinder", layers=16, block=7, t_si_mm=0.3738, gap_mm=1.3683, taper=False,
                    coolant="two_phase", v_pitch_um=50.0, express_frac=0.0, memory="near", cim_frac=0.0,
                    store="digital", voltage=0.6251),
    sphere=dict(family="sphere", layers=19, block=7, t_si_mm=0.03, gap_mm=0.7956, taper=True, coolant="two_phase",
                v_pitch_um=50.0, express_frac=0.0, memory="near", cim_frac=0.0, store="digital", voltage=0.593),
)
FLATS = ("wafer", "best_flat")
STACKS = ("winner", "square_stack", "disc_stack", "sphere")
START = dict(flat="best_flat", cylinder="winner", stack="square_stack", sphere="sphere")  # where re-optimising starts


def score_pair(g, params):
    """Score at the drawn constants (s), and at no cross-chip traffic (s0), to place the break-even g."""
    r = sim.evaluate(g, params)
    out = dict(s=r["score"], s0=sim.evaluate(g, dict(params, global_frac=0.0))["score"], f=r["feasible"])
    if not r["feasible"]:
        out["why"] = r["why"][:80]
    return out


def break_even_g(flat, stack, g):
    """The traffic share at which a fixed stack and a fixed flat design cost the same, feasibility aside.
    A score is affine in g (wire energy and pump power scale with it, silicon does not), so the scores at g and
    at 0 fix its line. 0 means the stack is cheaper even with no traffic; None means more traffic never helps it."""
    if g <= 0:
        return None
    d = ((flat["s"] - flat["s0"]) - (stack["s"] - stack["s0"])) / g
    if d <= 0:
        return None
    return max(0.0, (stack["s0"] - flat["s0"]) / d)


# --- re-optimising ------------------------------------------------------------------------------------------
def climb(g, family, steps, rng, params):
    """The hill climb of families.search, from a given design."""
    s, r = family_score(g, params)
    for _ in range(steps):
        c = family_fix(loop.mutate(g, rng), family)
        cs, cr = family_score(c, params)
        if cs <= s:
            g, s, r = c, cs, cr
    return g, s, r


def reoptimise(family, budget, seed, params):
    """families.search from its usual seeds, and a climb of budget / 4 steps from the paper's design for this
    family. The better one is kept, so the result is never worse than the paper's design."""
    g1, r1 = family_search(family, budget, seed, params)
    s1 = r1["score"] if r1 is not None and r1["feasible"] else math.inf
    start = family_fix(dict(DESIGNS[START[family]]), family)
    g2, s2, r2 = climb(start, family, budget // 4, random.Random(f"climb {seed}"), params)
    if g1 is None or s2 < s1:
        return g2, r2, "paper"
    return g1, r1, "search"


def reopt_scores(x, budget, seed, families):
    p = params_for(x)
    out = {}
    for k, fam in enumerate(families):
        t = time.perf_counter()
        g, r, src = reoptimise(fam, budget, seed * 16 + k, p)
        out[fam] = dict(s=r["score"], s0=sim.evaluate(g, dict(p, global_frac=0.0))["score"], f=r["feasible"],
                        energy=r["energy_kusd"], silicon=r["silicon_kusd"], src=src, g=g,
                        sec=round(time.perf_counter() - t, 2))
    return out


# --- one task, in a worker ----------------------------------------------------------------------------------
CFG = {}


def init_worker(cfg):
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # the main process handles Ctrl-C
    CFG.update(cfg)


def run_task(task):
    kind, i = task
    if time.time() >= CFG["deadline"]:
        return None
    t = time.perf_counter()
    x = draw(CFG["seed"], i)
    row = dict(kind=kind, draw=i, x=x)
    try:
        if kind == "fixed":
            p = params_for(x)
            row["d"] = {name: score_pair(g, p) for name, g in DESIGNS.items()}
        else:
            row["budget"] = CFG["budget"]
            row["fam"] = reopt_scores(x, CFG["budget"], CFG["seed"] * 1_000_003 + i, CFG["families"])
    except Exception as e:  # logged, never silently skipped
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    row["sec"] = round(time.perf_counter() - t, 3)
    return row


# --- summary ------------------------------------------------------------------------------------------------
def lead(flat, stack):
    """The stack's lead in percent of the flat design's cost, and whether the stack wins. An infeasible side
    loses: +inf if only the flat design fails, -inf if only the stack fails, nan if both fail."""
    if flat["f"] and stack["f"]:
        v = 100 * (flat["s"] - stack["s"]) / flat["s"]
        return v, v > 0
    if stack["f"]:
        return math.inf, True
    if flat["f"]:
        return -math.inf, False
    return math.nan, False


def ranks(a):
    """Ranks from 0, ties averaged."""
    a = np.asarray(a, float)
    r = np.empty(len(a))
    r[np.argsort(a, kind="mergesort")] = np.arange(len(a))
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / counts)[inv]


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def drivers(xs, ys, names, bins=20):
    """Per constant: Spearman's rho with the lead, and eta2, the share of the lead's variance explained by the
    constant alone (variance of the lead's mean over equal-count bins of the constant). Largest |rho| first."""
    y = np.asarray(ys, float)
    keep = np.isfinite(y)
    X, y = np.asarray(xs, float)[keep], y[keep]
    n = len(y)
    nb = max(2, min(bins, n // 10))
    total = ((y - y.mean()) ** 2).sum()
    out = []
    for j, name in enumerate(names):
        b = np.minimum((ranks(X[:, j]) * nb / n).astype(int), nb - 1)
        means, counts = np.bincount(b, weights=y, minlength=nb), np.bincount(b, minlength=nb)
        ok = counts > 0
        eta2 = float((counts[ok] * (means[ok] / counts[ok] - y.mean()) ** 2).sum() / total) if total > 0 else 0.0
        out.append(dict(name=name, rho=spearman(X[:, j], y), eta2=eta2))
    return sorted(out, key=lambda e: -abs(e["rho"]) if math.isfinite(e["rho"]) else 0.0)


def best(d, names):
    ok = [d[k] for k in names if d[k]["f"]]
    return min(ok, key=lambda r: r["s"]) if ok else dict(min((d[k] for k in names), key=lambda r: r["s"]), f=False)


def reasons(results):
    """The commonest first reasons for failing, numbers blanked, as shares of all draws."""
    c = collections.Counter(re.sub(r"[0-9.]+", "#", r["why"].split(";")[0]) for r in results if not r["f"])
    return {k: n / len(results) for k, n in c.most_common(3)}


def compare(pairs, xs):
    vals, wins = zip(*(lead(f, s) for f, s in pairs))
    v, w = np.array(vals, float), np.array(wins, float)
    fin = np.isfinite(v)
    p = float(w.mean())
    out = dict(n=len(v), p_stack_wins=p, se=math.sqrt(p * (1 - p) / len(v)),
               both_feasible=float(fin.mean()), only_stack_feasible=float((v == math.inf).mean()),
               only_flat_feasible=float((v == -math.inf).mean()), neither=float(np.isnan(v).mean()))
    if fin.sum() >= 2:
        out["lead_pct"] = {f"p{q}": float(np.percentile(v[fin], q)) for q in (5, 25, 50, 75, 95)}
        out["lead_pct"]["mean"] = float(v[fin].mean())
    if fin.sum() >= 20:
        rho_win = {n: spearman([x[j] for x in xs], w) for j, n in enumerate(NAMES)}
        out["drivers"] = [dict(e, rho_win=rho_win[e["name"]]) for e in drivers(xs, v, NAMES)]
    return out


def g_stats(gs, drawn):
    known = np.array([g for g in gs if g is not None], float)
    out = dict(n=len(gs), never=sum(g is None for g in gs) / len(gs))
    if len(known):
        out.update(always=float((known == 0).mean() * len(known) / len(gs)),
                   quantiles={f"p{q}": float(np.percentile(known, q)) for q in (5, 25, 50, 75, 95)},
                   below_drawn_g=float(sum(g is not None and g < d for g, d in zip(gs, drawn)) / len(gs)),
                   **{f"below_{t:g}": float((known < t).sum() / len(gs)) for t in (1e-4, 3e-4, 1e-3)})
    return out


def summarize(rows):
    errors = [r for r in rows if "error" in r]
    fixed = sorted((r for r in rows if r["kind"] == "fixed" and "error" not in r), key=lambda r: r["draw"])
    reopt = sorted((r for r in rows if r["kind"] == "reopt" and "error" not in r), key=lambda r: r["draw"])
    s = dict(rows=len(rows), errors=len(errors), constants=NAMES)
    if fixed:
        xs = [r["x"] for r in fixed]
        d = [r["d"] for r in fixed]
        s["fixed"] = dict(
            draws=len(fixed), sec_mean=float(np.mean([r["sec"] for r in fixed])),
            feasible={k: float(np.mean([e[k]["f"] for e in d])) for k in DESIGNS},
            why_infeasible={k: reasons([e[k] for e in d]) for k in DESIGNS},
            winner_vs_best_flat=compare([(e["best_flat"], e["winner"]) for e in d], xs),
            winner_vs_wafer=compare([(e["wafer"], e["winner"]) for e in d], xs),
            best_stack_vs_best_flat=compare([(best(e, FLATS), best(e, STACKS)) for e in d], xs),
            break_even_g=g_stats([break_even_g(e["best_flat"], e["winner"], x[G_INDEX]) for e, x in zip(d, xs)],
                                 [x[G_INDEX] for x in xs]))
    if reopt:
        fams = list(reopt[0]["fam"])
        stacks = [f for f in fams if f != "flat"]
        xs = [r["x"] for r in reopt]
        pairs = [(r["fam"]["flat"], best(r["fam"], stacks)) for r in reopt] if "flat" in fams and stacks else []
        by_draw = {r["draw"]: r["d"] for r in fixed}
        gain = {}
        for f in fams:
            ds = [100 * (by_draw[r["draw"]][START[f]]["s"] - r["fam"][f]["s"]) / by_draw[r["draw"]][START[f]]["s"]
                  for r in reopt if r["draw"] in by_draw and r["fam"][f]["f"] and by_draw[r["draw"]][START[f]]["f"]]
            gain[f] = dict(n=len(ds), median_pct=float(np.median(ds)) if ds else None,
                           p95_pct=float(np.percentile(ds, 95)) if ds else None)
        s["reopt"] = dict(
            draws=len(reopt), families=fams, budget=reopt[0].get("budget"),
            sec_mean=float(np.mean([r["sec"] for r in reopt])),
            sec_per_family={f: float(np.mean([r["fam"][f]["sec"] for r in reopt])) for f in fams},
            feasible={f: float(np.mean([r["fam"][f]["f"] for r in reopt])) for f in fams},
            from_paper_design={f: float(np.mean([r["fam"][f]["src"] == "paper" for r in reopt])) for f in fams},
            gain_over_paper_design=gain)
        if pairs:
            s["reopt"]["stack_vs_flat"] = compare(pairs, xs)
            s["reopt"]["break_even_g"] = g_stats([break_even_g(f, st, x[G_INDEX]) for (f, st), x in zip(pairs, xs)],
                                                 [x[G_INDEX] for x in xs])
    return s


def _fmt_compare(title, c, lines):
    lines.append(f"{title}: P(stack wins) = {100 * c['p_stack_wins']:.1f}% +- {100 * c['se']:.1f} over {c['n']} draws"
                 f" (both feasible {100 * c['both_feasible']:.1f}%, only stack {100 * c['only_stack_feasible']:.1f}%,"
                 f" only flat {100 * c['only_flat_feasible']:.1f}%, neither {100 * c['neither']:.1f}%)")
    if "lead_pct" in c:
        q = c["lead_pct"]
        lines.append(f"  lead when both are feasible, % of the flat cost: p5 {q['p5']:.1f}, p25 {q['p25']:.1f}, "
                     f"median {q['p50']:.1f}, p75 {q['p75']:.1f}, p95 {q['p95']:.1f}, mean {q['mean']:.1f}")
    if "drivers" in c:
        lines.append("  drivers (rho with the lead, eta2 = share of its variance alone, rho with a win):")
        for e in c["drivers"][:12]:
            lines.append(f"    {e['name']:<18} rho {e['rho']:+.2f}  eta2 {e['eta2']:.2f}  rho_win {e['rho_win']:+.2f}")


def _fmt_g(title, g, lines):
    if "quantiles" not in g:
        return
    q = g["quantiles"]
    lines.append(f"{title}: p5 {q['p5']:.2g}, p25 {q['p25']:.2g}, median {q['p50']:.2g}, p75 {q['p75']:.2g}, "
                 f"p95 {q['p95']:.2g}; below 1e-4 in {100 * g['below_0.0001']:.1f}% of draws, below 3e-4 in "
                 f"{100 * g['below_0.0003']:.1f}%, below 1e-3 in {100 * g['below_0.001']:.1f}%; the stack is "
                 f"cheaper at g = 0 in {100 * g.get('always', 0):.1f}%, never in {100 * g['never']:.1f}%")


def report(s):
    lines = [f"{s['rows']} rows, {s['errors']} errors"]
    f = s.get("fixed")
    if f:
        lines.append(f"\nFIXED DESIGNS, {f['draws']} draws ({f['sec_mean']:.2f} s each in a worker)")
        lines.append("feasible: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in f["feasible"].items()))
        for k in ("winner", "wafer"):
            lines.append(f"{k} fails by: " + "; ".join(f"{why} ({100 * v:.0f}%)" for why, v in
                                                     f["why_infeasible"][k].items()))
        _fmt_compare("winner vs best flat", f["winner_vs_best_flat"], lines)
        _fmt_compare("winner vs wafer", f["winner_vs_wafer"], lines)
        _fmt_compare("best of 4 stacks vs best of 2 flats", f["best_stack_vs_best_flat"], lines)
        _fmt_g("break-even g, winner vs best flat", f["break_even_g"], lines)
    r = s.get("reopt")
    if r:
        lines.append(f"\nRE-OPTIMISED ({', '.join(r['families'])}, budget {r['budget']} per family), {r['draws']} draws "
                     f"({r['sec_mean']:.0f} s each in a worker: " +
                     ", ".join(f"{k} {v:.0f} s" for k, v in r["sec_per_family"].items()) + ")")
        lines.append("feasible: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in r["feasible"].items()) +
                     "; best found from the paper's design: " +
                     ", ".join(f"{k} {100 * v:.0f}%" for k, v in r["from_paper_design"].items()))
        lines.append("gain over the paper's design at the same draw (median, p95 %): " + ", ".join(
            f"{k} {v['median_pct']:.2f}, {v['p95_pct']:.2f}" for k, v in r["gain_over_paper_design"].items()
            if v["n"]))
        if "stack_vs_flat" in r:
            _fmt_compare("re-optimised stack vs re-optimised flat", r["stack_vs_flat"], lines)
            _fmt_g("break-even g, re-optimised designs held fixed", r["break_even_g"], lines)
    return "\n".join(lines)


def table():
    out = ["| Constant | sim.PARAMS | Paper | Range | Shape | Why |", "|---|---|---|---|---|---|"]
    shape = dict(log="log-uniform", logtri="triangular in log", tri="triangular", uniform="uniform")
    for c in CONSTANTS:
        loss = " (loss)" if c["loss"] else ""
        out.append(f"| {c['name']}{loss} | {', '.join(c['at'])} | {c['base']:.3g} | {c['lo']:.3g} to {c['hi']:.3g} "
                   f"| {shape[c['dist']]} | {c['why']} |")
    return "\n".join(out)


# --- the run ------------------------------------------------------------------------------------------------
# Measured in the smoke test (280 fixed and 14 re-optimised draws) on a laptop with 18 cores, 14 workers busy
# and other jobs on about 5 more cores: worker-seconds per fixed draw, and per 1000 evaluations of a search.
# stack and sphere were not measured; they are set near cylinder.
SEC_FIXED = 0.36
SEC_PER_1000_EVALS = dict(flat=12.9, cylinder=30.5, stack=30.5, sphere=35.0)


def sec_reopt(budget, families):
    evals = budget + 8 + budget // 4
    return sum(SEC_PER_1000_EVALS.get(f, 40.0) for f in families) * evals / 1000


def load(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:   # a line cut by a hard stop
                pass
    return rows


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def code_hash():
    h = hashlib.sha256()
    for name in ("sim.py", "loop.py", "families.py"):
        with open(os.path.join(HERE, name), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--draws", type=int, default=10000, help="draws; each re-scores the paper's designs")
    ap.add_argument("--reopt", type=int, default=None,
                    help="how many of the first draws also re-optimise (default: as many as fit in --hours less 30 min)")
    ap.add_argument("--budget", type=int, default=4000, help="search budget per family, as in families.py")
    ap.add_argument("--families", default="flat,cylinder", help="families to re-optimise")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--hours", type=float, default=8.0, help="start no new draw after this many hours")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="JSONL file (default data/montecarlo/mc_seed<seed>.jsonl)")
    ap.add_argument("--plan", action="store_true", help="print the plan and its expected time, then stop")
    ap.add_argument("--summary", action="store_true", help="summarise the rows in --out, then stop")
    ap.add_argument("--table", action="store_true", help="print the constants as a Markdown table, then stop")
    return ap.parse_args(argv)


def log(msg):
    print(msg, flush=True)


def _stop(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    a = parse(argv)
    if a.table:
        print(table())
        return
    out = a.out or os.path.join(HERE, "data", "montecarlo", f"mc_seed{a.seed}.jsonl")
    if a.summary:
        print(report(summarize(load(out))))
        return
    families = [f for f in a.families.split(",") if f]
    for f in families:
        if f not in START:
            sys.exit(f"cannot re-optimise {f!r}; choose from {sorted(START)}")
    meta = dict(version=1, seed=a.seed, budget=a.budget, climb=a.budget // 4, families=families, code=code_hash(),
                numpy=np.__version__, designs=DESIGNS,
                constants=[[c["name"], c["at"], c["dist"], c["lo"], c["base"], c["hi"], c["loss"]] for c in CONSTANTS])
    meta = json.loads(json.dumps(meta))
    meta_path = out + ".meta.json"
    if os.path.exists(meta_path) and read_json(meta_path) != meta:
        sys.exit(f"{out} was written with other settings or code (see {meta_path}); use a new --out or the same "
                 f"settings")

    rows = load(out)
    done = {(r["kind"], r["draw"]) for r in rows}
    t_reopt = sec_reopt(a.budget, families)
    if a.reopt is None:
        spare = (a.hours - 0.5) * 3600 * a.workers - a.draws * SEC_FIXED
        a.reopt = max(0, int(spare / t_reopt)) if families else 0
    reopt = min(a.reopt, a.draws)
    tasks = [("fixed", i) for i in range(a.draws) if ("fixed", i) not in done]
    tasks += [("reopt", i) for i in range(reopt) if ("reopt", i) not in done]
    n_fixed = sum(k == "fixed" for k, _ in tasks)
    n_reopt = len(tasks) - n_fixed
    exp_fixed = n_fixed * SEC_FIXED / a.workers / 3600
    exp_reopt = n_reopt * t_reopt / a.workers / 3600
    log(f"Plan: {a.draws} draws of {len(CONSTANTS)} constants (seed {a.seed}); each re-scores {len(DESIGNS)} "
        f"designs. The first {reopt} also re-optimise {', '.join(families) or 'nothing'} (budget {a.budget} plus "
        f"a climb of {a.budget // 4} from the paper's design, per family).")
    log(f"Output: {out} ({len(rows)} rows there already are kept; {n_fixed} fixed and {n_reopt} re-optimising "
        f"draws to go).")
    log(f"Expected on {a.workers} workers: {exp_fixed:.2f} h fixed + {exp_reopt:.2f} h re-optimising = "
        f"{exp_fixed + exp_reopt:.2f} h ({SEC_FIXED} and {t_reopt:.0f} worker-seconds per draw, from the smoke "
        f"test). No new draw starts after {a.hours:g} h.")
    if a.plan:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=1)

    cfg = dict(seed=a.seed, budget=a.budget, families=families, deadline=time.time() + a.hours * 3600)
    t0, last, counts = time.time(), time.time(), dict(fixed=0, reopt=0)
    old = signal.signal(signal.SIGTERM, _stop)
    try:
        with open(out, "a") as fh:
            def keep(row):
                nonlocal last
                if row is None:
                    return
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                counts[row["kind"]] += 1
                if time.time() - last > 60:
                    last = time.time()
                    h = (last - t0) / 3600
                    eta = (h / counts["reopt"] * (n_reopt - counts["reopt"])) if counts["reopt"] else math.nan
                    log(f"{h:.2f} h: fixed {counts['fixed']}/{n_fixed}, re-optimised {counts['reopt']}/{n_reopt}, "
                        f"about {eta:.1f} h to go")
            if a.workers <= 1 or len(tasks) <= 1:
                CFG.update(cfg)
                for t in tasks:
                    keep(run_task(t))
            else:
                ctx = multiprocessing.get_context("spawn")
                with ctx.Pool(a.workers, initializer=init_worker, initargs=(cfg,)) as pool:
                    for row in pool.imap_unordered(run_task, tasks, chunksize=1):
                        keep(row)
    except KeyboardInterrupt:
        log(f"Stopped. {counts['fixed']} fixed and {counts['reopt']} re-optimised rows from this run are kept in {out}.")
        sys.exit(130)
    finally:
        signal.signal(signal.SIGTERM, old)
    log(f"Done in {(time.time() - t0) / 3600:.2f} h: {counts['fixed']} fixed and {counts['reopt']} re-optimised rows "
        f"written.")
    s = summarize(load(out))
    with open(out + ".summary.json", "w") as fh:
        json.dump(s, fh, indent=1)
    log(report(s))


if __name__ == "__main__":
    main()

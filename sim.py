"""Chip architecture simulator v3: score a whole architecture, not just its shape.

A genome is a small dict (see RANGES). evaluate(genome) returns energy per operation, its parts,
heat, links, yield, volume, a feasibility verdict and one score (lower is better).
Constants marked [review] come from published figures collected for this study; the rest are marked rough.

The job is the same for every design: OPS operations per second of a continual-learning
workload with about 1 GB of 8-bit weights. A small live set of weights keeps learning; the rest, the store,
is read in place. Logic area follows from the job and the clock:
a lower voltage runs slower, so it needs more silicon. Memory and analog arrays add their own area.

Energy per operation:
- compute: one 8-bit MAC at 0.36 pJ * (V / 0.8)^2; analog in-memory MACs for the live network at 0.25 pJ.
- memory: bytes of weights per operation, at the cost of where they sit: SRAM beside the MACs,
  DRAM bonded over them, or HBM beside the package.
- wires: the workload's traffic is mostly local, so only a
  small share of operations send 8 bits across the chip. They are routed along x, y and z and pay per layer
  crossing: cheap through a bonded face, dearer through a coolant gap's pins. Express links
  ("white matter") carry a share of that traffic in a straight line, for a fixed cost at each end.
- leakage, and the pump.

Structure: `layers` thin dies, grouped into blocks of `block` bonded layers. Gaps of coolant sit between blocks
(none if gap_mm is 0). A bonded face carries up to 0.5e6 / pitch^2 signals per mm^2; a coolant gap's pins
carry at most 100 per mm^2. Memory traffic must stay on bonded faces.

Heat: without gaps, the stack has one cold plate, at most 50 W/cm^2. With gaps, each gap is a pin-fin cavity
that removes q = rho * cp * dT * kappa * h * dp / (mu * L^2) per unit area at 1 bar, with kappa growing as the
gap squared (1.1e-10 m^2 at 100 um), and L the flow length across the layer. So cooled stacks must be narrow.
Then the film between die and coolant (laminar, Nu = 8.23) and conduction through the block add to the rise.

Quality: a noise test says the live set tolerates analog cells (+0.0005 bits per byte for all of it)
and the store does not (+0.12). The limit is +0.01.

Yield: 0.99 per bonded interface at a 6 um pitch, a little worse when finer; 0.995 per coolant gap; a single
die keeps spare cores (5% more area) instead.

Score: three years' cost of ownership in thousands of dollars, the energy plus the silicon, bonding, gaps and
memory divided by the yield, plus 0.5% per distinct layer shape. Energy alone would push the voltage to its floor
and the silicon area up without limit; the silicon's price stops that.
"""
import math
import numpy as np

PARAMS = dict(
    ops=3.0e16,                 # the job, operations per second (rough; sets the scale only)
    density0_ops_cm2=6.5e13,    # logic throughput per cm^2 at 0.8 V: the job fills ~460 cm^2, one big wafer
    v0=0.8, vt=0.3, alpha=1.3,  # alpha-power law for the clock
    e_mac_pj=0.36,              # digital 8-bit operation [review: 0.36-0.5]
    e_mac_analog_pj=0.25,       # analog operation [review: 0.10-0.40]
    live_share=0.6,             # share of operations in the live set (rough)
    live_weights=664e3,         # live set size; analog arrays hold 29,000 weights per mm^2 [review]
    analog_w_mm2=29000.0,
    global_frac=0.001,          # share of operations sending 8 bits across the chip (est.)
    link_rate_bps=4e9,          # one vertical signal's rate (rough)
    e_lat_pj_bit_mm=0.16,       # [review: 0.10-0.25]
    e_cross_bond_pj_bit=0.05,   # [review: 0.01-0.25]
    e_cross_gap_pj_bit=0.25,    # through a gap's pins (rough, like a chiplet link)
    e_express_pj_bit_mm=0.05,   # low-swing express link (rough)
    e_express_end_pj_bit=0.3,
    express_volume=0.8,         # extra volume per unit of express_frac (white matter, rough)
    mem_bytes_per_op=0.03,      # weights fetched per operation, batch 32 reuse (rough)
    e_mem_pj_byte=dict(near=0.8, stacked=5.6, offchip=19.2),  # SRAM 0.1, bonded DRAM 0.7, HBM4 2.4 pJ/bit
    mem_bytes=1.0e9,            # the store, about 1 GB
    mem_density_mb_mm2=dict(near=0.5, stacked=20.0, offchip=0.0),  # SRAM 4 Mb/mm^2 whole chip; DRAM 20 MB/mm^2
    store_share=0.3,
    dbpb_live_cim=0.0005, dbpb_store_analog=0.12, dbpb_max=0.01,
    leak_w_cm2=0.4,             # leakage at 0.8 V, scales with V (rough)
    bond_t_mm=0.005,
    k_si=150.0, k_stack=30.0,
    coolant=dict(
        water=dict(k=0.6, rho=1000.0, cp=4180.0, mu=0.0009),
        dielectric=dict(k=0.065, rho=1700.0, cp=1100.0, mu=0.0007),
        two_phase=dict(k=0.065, rho=1700.0, cp=1100.0, mu=0.0007, boost=5.0, h=2.0e4, max_w_cm2=100.0),
    ),
    gap_dp_pa=1.0e5, gap_dt_k=20.0, kappa_100um=1.1e-10, pin_signals_mm2=100.0,
    cold_plate_w_cm2=50.0,      # [review: <= 50]
    cold_plate_h=2.0e4,         # film of a good cold plate (rough)
    junction_rise_max_k=55.0,
    bond_yield=(0.995, 0.03),   # per bonded interface: a - b / pitch_um -> 0.99 at 6 um [review]
    gap_yield=0.995, spare_area=0.05,
    volume_max_l=20.0,
    e_analog_write_pj=0.05,     # amortized writes from a digital master copy (rough)
    usd_kwh=0.10, years=3.0,    # energy cost over three years of full use (rough)
    usd_cm2_si=25.0,            # processed silicon per layer (rough, 5 nm wafer ~ $17k / 707 cm^2)
    usd_cm2_bond=3.0,           # per bonded interface (rough)
    usd_cm2_gap=5.0,            # per coolant gap with pins and manifold (rough)
    usd_gb_hbm=15.0,            # off-package memory (rough)
    usd_cm2_express=8.0,        # express tracts per unit of express_frac: extra metal or interposer (rough)
)

RANGES = dict(
    family=("flat", "stack", "cylinder", "sphere", "torus", "folded"),
    layers=(1, 512),
    block=(1, 16),
    t_si_mm=(0.03, 0.775),      # no die is thicker than a 300 mm wafer
    gap_mm=(0.0, 2.0),
    taper=(False, True),
    coolant=("water", "dielectric", "two_phase"),
    v_pitch_um=(3.0, 50.0),
    express_frac=(0.0, 0.5),
    memory=("near", "stacked", "offchip"),
    cim_frac=(0.0, 1.0),
    store=("digital", "analog"),
    voltage=(0.45, 1.0),
)

# a large flat wafer like WSE-3: one die, SRAM beside the MACs, one cold plate
WAFER = dict(family="flat", layers=1, block=1, t_si_mm=0.05, gap_mm=0.0, taper=False, coolant="water",
             v_pitch_um=6.0, express_frac=0.0, memory="near", cim_frac=0.0, store="digital", voltage=0.8)
REFERENCE = WAFER
# a sphere as first drawn: 26 layers with 1.5 mm water gaps. The drawing's 5 mm slabs are die plus
# carrier; the simulator counts silicon only, so a full-thickness wafer stands in for each slab. So scaled, it
# overheats (about 99 K): the job needs only ~480 cm2 of silicon, while the CAD sphere carries 5587 cm2.
SPHERE = dict(family="sphere", layers=26, block=1, t_si_mm=0.775, gap_mm=1.5, taper=False, coolant="water",
              v_pitch_um=6.0, express_frac=0.0, memory="near", cim_frac=0.0, store="digital", voltage=0.8)


def check(g):
    if set(g) != set(RANGES):
        raise ValueError(f"genome fields must be exactly {sorted(RANGES)}; got {sorted(g)}")
    for k, r in RANGES.items():
        v = g[k]
        if isinstance(r[0], (str, bool)):
            if v not in r:
                raise ValueError(f"{k}={v!r} not in {r}")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not (r[0] <= v <= r[1]):
            raise ValueError(f"{k}={v!r} outside {r}")
    for k in ("layers", "block"):
        if int(g[k]) != g[k]:
            raise ValueError(f"{k} must be a whole number")
    if g["family"] == "flat" and g["layers"] != 1:
        raise ValueError("flat has one layer")
    if g["block"] > g["layers"]:
        raise ValueError("block cannot exceed layers")
    if 0 < g["gap_mm"] < 0.1:
        raise ValueError("a coolant gap is 0 or at least 0.1 mm")


def freq(v, p):
    return (v - p["vt"]) ** p["alpha"] / v


def structure(g, p):
    """z of each layer (mm), and the kind of interface below each layer after the first."""
    n, b = int(g["layers"]), int(g["block"])
    z, zs, kinds = 0.0, [], []
    for i in range(n):
        if i:
            gap = i % b == 0 and g["gap_mm"] > 0
            kinds.append("gap" if gap else "bond")
            z += g["t_si_mm"] + p["bond_t_mm"] + (g["gap_mm"] if gap else 0.0)
        zs.append(z)
    zs = np.array(zs) - (zs[-1] / 2 if zs else 0.0)
    return zs, kinds


def layout(g, area_mm2, zs):
    n = len(zs)
    fam = g["family"]
    if fam == "flat":
        return [("square", 0.0, math.sqrt(area_mm2))]
    if fam in ("stack", "folded"):
        s = math.sqrt(area_mm2 / n)
        return [("square", z, s) for z in zs]
    if fam == "cylinder":
        r = math.sqrt(area_mm2 / n / math.pi)
        return [("disc", z, r) for z in zs]
    if fam == "sphere":
        r2 = (area_mm2 / math.pi + float((zs ** 2).sum())) / n
        return [("disc", z, math.sqrt(max(r2 - z * z, 1e-6))) for z in zs]
    a = (zs.max() - zs.min()) / 2 + 1e-6
    w = np.sqrt(np.clip(a * a - zs ** 2, 0, None)) + 1e-6
    rm = area_mm2 / (4 * math.pi * float(w.sum()))
    return [("ring", z, rm - wi, rm + wi) for z, wi in zip(zs, w)]


def area_of(l):
    if l[0] == "square":
        return l[2] ** 2
    if l[0] == "disc":
        return math.pi * l[2] ** 2
    return math.pi * (l[3] ** 2 - l[2] ** 2)


def width_of(l):
    """Flow length across a layer: side, diameter, or ring width (radial flow from the hole)."""
    if l[0] == "square":
        return l[2]
    if l[0] == "disc":
        return 2 * l[2]
    return l[3] - l[2]


def sample(layers, m, rng):
    ar = np.array([area_of(l) for l in layers])
    k = rng.choice(len(layers), m, p=ar / ar.sum())
    pts = np.zeros((m, 3))
    idx_layer = k
    for i, l in enumerate(layers):
        idx = np.where(k == i)[0]
        c = len(idx)
        if not c:
            continue
        if l[0] == "square":
            xy = (rng.random((c, 2)) - 0.5) * l[2]
        else:
            r0, r1 = (0.0, l[2]) if l[0] == "disc" else (l[2], l[3])
            r = np.sqrt(r0 ** 2 + (r1 ** 2 - r0 ** 2) * rng.random(c))
            t = 2 * np.pi * rng.random(c)
            xy = np.c_[r * np.cos(t), r * np.sin(t)]
        pts[idx, :2] = xy
        pts[idx, 2] = l[1]
    return pts, idx_layer


def wires(g, layers, kinds, m=60_000, seed=0):
    """Mean lateral mm, mean bonded and gap crossings, mean straight mm, 99th pct routed mm,
    and for each interface the share of routes that cross it."""
    rng = np.random.default_rng(seed)
    if g["family"] == "folded":
        side = math.sqrt(sum(area_of(l) for l in layers))
        flat = [("square", 0.0, side)]
        (a, _), (b, _) = sample(flat, m, rng), sample(flat, m, rng)
        lat = np.abs(a - b)[:, :2].sum(1)
        (a3, _), (b3, _) = sample(layers, m, rng), sample(layers, m, rng)
        straight = np.linalg.norm(a3 - b3, axis=1)
        return float(lat.mean()), 0.0, 0.0, float(straight.mean()), float(np.percentile(lat, 99)), np.zeros(len(kinds))
    (a, la), (b, lb) = sample(layers, m, rng), sample(layers, m, rng)
    lat = np.abs(a - b)[:, :2].sum(1)
    lo, hi = np.minimum(la, lb), np.maximum(la, lb)
    gap_idx = np.array([1.0 if k == "gap" else 0.0 for k in kinds])
    cum_gap = np.concatenate([[0.0], np.cumsum(gap_idx)])
    gaps_crossed = cum_gap[hi] - cum_gap[lo]
    bonds_crossed = (hi - lo) - gaps_crossed
    share = np.array([((lo <= i) & (hi > i)).mean() for i in range(len(kinds))])
    routed = lat + np.abs(a[:, 2] - b[:, 2])
    straight = np.linalg.norm(a - b, axis=1)
    return (float(lat.mean()), float(bonds_crossed.mean()), float(gaps_crossed.mean()), float(straight.mean()),
            float(np.percentile(routed, 99)), share)


def gap_capacity(coolant, gap_mm, flow_len_m, params=None):
    """Heat a pin-fin coolant gap removes per unit area (W/m^2) at the set pressure drop and rise."""
    p = dict(PARAMS, **(params or {}))
    c = p["coolant"][coolant]
    h = gap_mm * 1e-3
    kappa = p["kappa_100um"] * (gap_mm / 0.1) ** 2
    q = c["rho"] * c["cp"] * p["gap_dt_k"] * kappa * h * p["gap_dp_pa"] / (c["mu"] * flow_len_m ** 2)
    if coolant == "two_phase":
        q = min(q * c["boost"], c["max_w_cm2"] * 1e4)
    return q


def evaluate(g, params=None):
    check(g)
    p = dict(PARAMS, **(params or {}))
    v, why = g["voltage"], []
    n, x = int(g["layers"]), g["express_frac"]

    # silicon for the job
    logic_mm2 = p["ops"] / (p["density0_ops_cm2"] * freq(v, p) / freq(p["v0"], p)) * 100
    mem_mm2 = p["mem_bytes"] / 1e6 / p["mem_density_mb_mm2"][g["memory"]] if g["memory"] != "offchip" else 0.0
    if g["memory"] == "stacked" and n < 2:
        why.append("stacked memory needs a second layer")
    if g["memory"] == "stacked":
        mem_mm2 = mem_mm2 if mem_mm2 * n > 0 else 0.0
    cim_mm2 = g["cim_frac"] * p["live_weights"] / p["analog_w_mm2"]
    area_mm2 = (logic_mm2 + mem_mm2 + cim_mm2) * (1 + (p["spare_area"] if n == 1 else 0.0))
    zs, kinds = structure(g, p)
    layers = layout(g, area_mm2, zs)
    if g["family"] == "torus" and min(l[2] for l in layers) <= 0:
        why.append("torus hole closed")
        layers = [("disc", l[1], l[3]) for l in layers]

    # energy per operation
    vs = (v / p["v0"]) ** 2
    cim = g["cim_frac"] * p["live_share"]
    compute = (1 - cim) * p["e_mac_pj"] * vs + cim * (p["e_mac_analog_pj"] + p["e_analog_write_pj"])
    lat, nb, ng, straight, p99, share = wires(g, layers, kinds)
    bits = 8 * p["global_frac"]
    routed_e = lat * p["e_lat_pj_bit_mm"] + nb * p["e_cross_bond_pj_bit"] + ng * p["e_cross_gap_pj_bit"]
    express_e = straight * p["e_express_pj_bit_mm"] + p["e_express_end_pj_bit"]
    wire = bits * ((1 - x) * routed_e + x * express_e)
    mem_bytes = p["mem_bytes_per_op"] * (1 - cim)
    mem_e = p["e_mem_pj_byte"][g["memory"]]
    if g["memory"] == "stacked":
        mem_e += 8 * p["e_cross_bond_pj_bit"]       # one bonded crossing to reach the DRAM die
    mem = mem_bytes * mem_e * ((1 - p["store_share"]) + p["store_share"] * (0.3 if g["store"] == "analog" else 1.0))
    leak = p["leak_w_cm2"] * (v / p["v0"]) * logic_mm2 / 100
    power = p["ops"] * (compute + wire + mem) * 1e-12 + leak

    # links: vertical demand per interface against its cap
    a_layer = np.array([area_of(l) for l in layers])
    for i, k in enumerate(kinds):
        demand = p["ops"] * bits * (1 - x) * share[i] / p["link_rate_bps"] / min(a_layer[i], a_layer[i + 1])
        cap = p["pin_signals_mm2"] if k == "gap" else 0.5e6 / g["v_pitch_um"] ** 2
        if demand > cap:
            why.append(f"links: {demand:.0f} signals/mm2 over a {k} capped at {cap:.0f}")
            break
    if g["memory"] == "stacked" and g["block"] < 2:
        why.append("stacked memory must be bonded to its logic (block >= 2)")

    # heat
    c = p["coolant"][g["coolant"]]
    t = g["t_si_mm"] * 1e-3
    n_gaps = kinds.count("gap")
    pump = 0.0
    if n_gaps == 0:
        foot = max(a_layer)
        flux = power / (foot * 1e-6)                      # W/m^2 into one cold plate
        stack_h = (zs.max() - zs.min() + g["t_si_mm"]) * 1e-3
        cond = flux * stack_h / (2 * (p["k_si"] if n == 1 else p["k_stack"]))
        film = flux / p["cold_plate_h"]
        cool = p["gap_dt_k"]
        if flux / 1e4 > p["cold_plate_w_cm2"]:
            why.append(f"too hot: {flux/1e4:.0f} W/cm2 on one cold plate")
    else:
        # blocks of bonded layers between gaps, sized as structure() makes them. Each block sends half its heat
        # up and half down: an interior gap takes half of each neighbour, and each end block sends half into
        # a face cold plate. Unequal blocks count as they are.
        sizes = [min(g["block"], n - i) for i in range(0, n, g["block"])]
        p_blk = [power * s / n for s in sizes]
        h = g["gap_mm"] * 1e-3
        foot = max(a_layer) * 1e-6
        need = max((p_blk[i] + p_blk[i + 1]) / 2 for i in range(len(sizes) - 1)) / foot
        face = max(p_blk[0], p_blk[-1]) / 2 / foot
        q_max = gap_capacity(g["coolant"], g["gap_mm"], max(width_of(l) for l in layers) * 1e-3, params)
        if g["family"] == "sphere" and not g["taper"]:
            need *= 1.4                                    # equal gaps starve the big middle discs
        if need > q_max:
            why.append(f"too hot: a gap must carry {need/1e4:.0f} W/cm2, it can carry {q_max/1e4:.0f}")
        if face / 1e4 > p["cold_plate_w_cm2"]:
            why.append(f"too hot: {face/1e4:.0f} W/cm2 on a face cold plate")
        film = max(need / 2 / (c["h"] if g["coolant"] == "two_phase" else 8.23 * c["k"] / (2 * h)),
                   face / p["cold_plate_h"])
        big = max(range(len(sizes)), key=lambda i: sizes[i])
        block_h = sizes[big] * (g["t_si_mm"] + p["bond_t_mm"]) * 1e-3
        cond = p_blk[big] / foot / 2 * block_h / (2 * (p["k_si"] if sizes[big] == 1 else p["k_stack"]))
        cool = 3.0 if g["coolant"] == "two_phase" else p["gap_dt_k"]
        flow = power / (c["rho"] * c["cp"] * p["gap_dt_k"])
        pump = p["gap_dp_pa"] * flow / 0.5
    rise = cond + film + cool
    if rise > p["junction_rise_max_k"]:
        why.append(f"too hot: junction rise {rise:.0f} K")
    power += pump

    # quality, yield, volume
    dbpb = g["cim_frac"] * p["dbpb_live_cim"] + (p["dbpb_store_analog"] if g["store"] == "analog" else 0.0)
    if dbpb > p["dbpb_max"]:
        why.append(f"quality: +{dbpb:.3f} bits per byte")
    ya, yb = p["bond_yield"]
    y = (ya - yb / g["v_pitch_um"]) ** kinds.count("bond") * p["gap_yield"] ** n_gaps
    height = (zs.max() - zs.min()) + g["t_si_mm"] + 2 * g["gap_mm"]
    foot_mm2 = math.pi * max(l[3] for l in layers) ** 2 if layers[0][0] == "ring" else max(a_layer)
    volume_l = foot_mm2 * height * 1e-6 * (1 + p["express_volume"] * x)
    if volume_l > p["volume_max_l"]:
        why.append(f"volume {volume_l:.0f} L")
    distinct = len({tuple(round(s, 1) for s in l[2:]) for l in layers})

    e_op = power / p["ops"] * 1e12
    energy_usd = power / 1e3 * p["years"] * 8760 * p["usd_kwh"]
    layer_mm2 = float(a_layer.sum())
    bonded_mm2 = sum(min(a_layer[i], a_layer[i + 1]) for i, k in enumerate(kinds) if k == "bond")
    gap_mm2 = sum(min(a_layer[i], a_layer[i + 1]) for i, k in enumerate(kinds) if k == "gap") + (
        2 * max(a_layer) if n_gaps else 0.0)
    build_usd = (layer_mm2 * p["usd_cm2_si"] + bonded_mm2 * p["usd_cm2_bond"] + gap_mm2 * p["usd_cm2_gap"]) / 100
    build_usd += p["usd_gb_hbm"] * p["mem_bytes"] / 1e9 if g["memory"] == "offchip" else 0.0
    build_usd += x * layer_mm2 * p["usd_cm2_express"] / 100
    silicon_usd = build_usd / max(y, 1e-9)
    score = (energy_usd + silicon_usd) / 1e3 * (1 + 0.005 * distinct)
    return dict(
        feasible=not why, why="; ".join(why), score=round(score, 3),
        energy_kusd=round(energy_usd / 1e3, 2), silicon_kusd=round(silicon_usd / 1e3, 2),
        energy_pj_per_op=round(e_op, 4), compute_pj_per_op=round(compute, 4), wire_pj_per_op=round(wire, 4),
        mem_pj_per_op=round(mem, 4), leak_pj_per_op=round(leak / p["ops"] * 1e12, 4),
        pump_pj_per_op=round(pump / p["ops"] * 1e12, 5), power_kw=round(power / 1e3, 2),
        logic_area_cm2=round(logic_mm2 / 100, 1), total_area_cm2=round(area_mm2 / 100, 1),
        mean_wire_mm=round(lat + (zs.max() - zs.min()) / 3, 1), p99_wire_mm=round(p99, 1),
        junction_rise_k=round(rise, 1), film_rise_k=round(film, 1), stack_yield=round(y, 4),
        volume_l=round(volume_l, 3), layer_shapes=distinct, dbpb=round(dbpb, 4), gaps=n_gaps,
    )


if __name__ == "__main__":
    import json
    for name, g in (("wafer", WAFER), ("sphere as drawn", SPHERE)):
        print(name, json.dumps(evaluate(g)))

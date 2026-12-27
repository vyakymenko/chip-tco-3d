"""Tests for the Monte Carlo over the simulator's rough constants (montecarlo.py).

Every constant in sim.PARAMS must be drawn from a stated range or held fixed for a stated reason. Draws must
reproduce, whatever the number of workers. The paper's designs must score as published at the paper's values.
A stopped run keeps its rows, and a rerun adds only the missing ones."""
import contextlib, io, json, math, os, random, sys, tempfile, unittest

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)
import sim  # noqa: E402
import montecarlo as mc  # noqa: E402


def leaves(d, pre=""):
    out = []
    for k, v in (d.items() if isinstance(d, dict) else enumerate(d)):
        if isinstance(v, (dict, tuple, list)):
            out += leaves(v, f"{pre}{k}.")
        else:
            out.append(f"{pre}{k}")
    return out


def rows_of(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def lines_of(path):
    with open(path) as fh:
        return fh.read().splitlines()


def run(*args):
    with contextlib.redirect_stdout(io.StringIO()):
        mc.main(list(args))


def strip_time(rows):
    return sorted((json.dumps({k: v for k, v in r.items() if k != "sec"}, sort_keys=True) for r in rows))


class TestConstants(unittest.TestCase):
    def test_every_constant_is_drawn_or_held_with_a_reason(self):
        drawn = [p for c in mc.CONSTANTS for p in c["at"]]
        self.assertEqual(len(drawn), len(set(drawn)), "a constant is drawn twice")
        self.assertFalse(set(drawn) & set(mc.FIXED), "a constant is both drawn and fixed")
        self.assertEqual(sorted(set(drawn) | set(mc.FIXED)), sorted(leaves(sim.PARAMS)))
        for c in mc.CONSTANTS:
            self.assertGreater(len(c["why"]), 5, c["name"])
        for k, why in mc.FIXED.items():
            self.assertGreater(len(why), 5, k)

    def test_the_paper_value_sits_inside_each_range(self):
        for c in mc.CONSTANTS:
            self.assertLess(c["lo"], c["hi"], c["name"])
            self.assertTrue(c["lo"] <= c["base"] <= c["hi"], c["name"])
            for path in c["at"]:
                v = mc.get_path(sim.PARAMS, path)
                self.assertAlmostEqual(1 - v if c.get("loss") else v, c["base"], places=12, msg=c["name"])

    def test_paper_values_rebuild_the_paper_constants(self):
        self.assertEqual(mc.params_for(mc.base_x()), sim.PARAMS)

    def test_draws_reproduce_and_cover_each_range(self):
        xs = [mc.draw(0, i) for i in range(500)]
        self.assertEqual(xs[7], mc.draw(0, 7))
        self.assertNotEqual(mc.draw(0, 7), mc.draw(1, 7))
        for j, c in enumerate(mc.CONSTANTS):
            col = sorted(x[j] for x in xs)
            self.assertTrue(c["lo"] * (1 - 1e-5) <= col[0] and col[-1] <= c["hi"] * (1 + 1e-5), c["name"])
            span = c["hi"] - c["lo"]
            self.assertLess(col[0], c["lo"] + 0.25 * span, c["name"])
            self.assertGreater(col[-1], c["hi"] - 0.25 * span, c["name"])
            if c["dist"] == "log" and math.isclose(c["lo"] * c["hi"], c["base"] ** 2, rel_tol=1e-6):
                self.assertAlmostEqual(col[len(col) // 2] / c["base"], 1.0, delta=0.1, msg=c["name"])


class TestDesigns(unittest.TestCase):
    def test_the_paper_designs_score_as_published(self):
        want = dict(winner=44.79, wafer=58.835, best_flat=50.851, square_stack=44.908, disc_stack=44.83, sphere=44.934)
        self.assertEqual(sorted(mc.DESIGNS), sorted(want))
        for name, s in want.items():
            r = sim.evaluate(mc.DESIGNS[name])
            self.assertTrue(r["feasible"], name)
            self.assertAlmostEqual(r["score"], s, places=3, msg=name)

    def test_the_designs_are_the_ones_in_the_data(self):
        llm = {r["id"]: r for r in rows_of(os.path.join(HERE, "data", "llm_archive.jsonl"))}
        self.assertEqual(mc.DESIGNS["winner"], llm[27]["genome"])
        self.assertEqual(mc.DESIGNS["wafer"], sim.WAFER)
        fam = {r["family"]: r["genome"] for r in rows_of(os.path.join(HERE, "data", "families", "default_seed0.jsonl"))}
        for name, family in (("best_flat", "flat"), ("square_stack", "stack"), ("disc_stack", "cylinder"),
                             ("sphere", "sphere")):
            self.assertEqual(mc.DESIGNS[name], fam[family], name)

    def test_break_even_g_is_where_the_scores_meet(self):
        p = mc.params_for(mc.base_x())
        w, f = mc.score_pair(mc.DESIGNS["winner"], p), mc.score_pair(mc.DESIGNS["best_flat"], p)
        g = mc.break_even_g(f, w, p["global_frac"])
        self.assertTrue(3e-5 < g < 3e-4, g)                 # the paper: stacks win above about 1e-4
        at = dict(p, global_frac=g)
        self.assertAlmostEqual(sim.evaluate(mc.DESIGNS["winner"], at)["score"],
                               sim.evaluate(mc.DESIGNS["best_flat"], at)["score"], delta=0.02)

    def test_break_even_g_edge_cases(self):
        def pair(s, s0):
            return dict(s=s, s0=s0, f=True)
        self.assertEqual(mc.break_even_g(pair(50, 40), pair(45, 39), 0.001), 0.0)   # stack cheaper even at g = 0
        self.assertIsNone(mc.break_even_g(pair(50, 45), pair(48, 40), 0.001))       # flat gains less with g
        self.assertAlmostEqual(mc.break_even_g(pair(50, 40), pair(45, 42), 0.001), 2 / 7000)  # -2 + 7000 g = 0

    def test_a_reoptimised_design_is_never_worse_than_the_paper_design(self):
        r = mc.reopt_scores(mc.base_x(), budget=16, seed=0, families=["flat", "cylinder"])
        self.assertTrue(r["flat"]["f"] and r["cylinder"]["f"])
        self.assertLessEqual(r["flat"]["s"], 50.851)
        self.assertLessEqual(r["cylinder"]["s"], 44.79)
        sim.check(r["cylinder"]["g"])
        self.assertEqual(r["cylinder"]["g"]["family"], "cylinder")

    def test_a_reoptimised_row_reproduces(self):
        def strip(r):
            return {f: {k: v for k, v in e.items() if k != "sec"} for f, e in r.items()}
        a = mc.reopt_scores(mc.draw(0, 3), budget=24, seed=3, families=["flat", "cylinder"])
        b = mc.reopt_scores(mc.draw(0, 3), budget=24, seed=3, families=["flat", "cylinder"])
        self.assertEqual(strip(a), strip(b))


class TestSummary(unittest.TestCase):
    def test_lead_counts_infeasible_sides(self):
        ok, bad = dict(s=50.0, f=True), dict(s=40.0, f=False)
        self.assertEqual(mc.lead(ok, dict(s=45.0, f=True)), (10.0, True))
        self.assertEqual(mc.lead(ok, dict(s=55.0, f=True)), (-10.0, False))
        self.assertEqual(mc.lead(bad, dict(s=45.0, f=True)), (math.inf, True))
        self.assertEqual(mc.lead(ok, bad), (-math.inf, False))
        val, win = mc.lead(bad, bad)
        self.assertTrue(math.isnan(val))
        self.assertFalse(win)

    def test_drivers_rank_the_constant_that_moves_the_lead(self):
        rng = random.Random(0)
        xs = [[rng.random(), rng.random(), rng.random()] for _ in range(3000)]
        ys = [10 * x[1] + 0.3 * x[2] + 0.1 * rng.random() for x in xs]
        d = mc.drivers(xs, ys, ["a", "b", "c"])
        self.assertEqual(d[0]["name"], "b")
        self.assertGreater(d[0]["rho"], 0.95)
        self.assertGreater(d[0]["eta2"], 0.9)
        self.assertLess(abs([e for e in d if e["name"] == "a"][0]["rho"]), 0.1)

    def test_rank_correlation_handles_ties(self):
        self.assertAlmostEqual(mc.spearman([1, 2, 2, 3], [1, 2, 2, 3]), 1.0)
        self.assertAlmostEqual(mc.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


class TestRun(unittest.TestCase):
    def test_rows_are_kept_and_a_rerun_adds_only_the_missing_ones(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "mc.jsonl")
            run("--draws", "3", "--reopt", "0", "--budget", "16", "--workers", "1", "--out", out)
            first = lines_of(out)
            self.assertEqual(len(first), 3)
            run("--draws", "5", "--reopt", "1", "--budget", "16", "--workers", "1", "--out", out)
            lines = lines_of(out)
            self.assertEqual(lines[:3], first)
            rows = [json.loads(l) for l in lines]
            self.assertEqual(sorted(r["draw"] for r in rows if r["kind"] == "fixed"), [0, 1, 2, 3, 4])
            self.assertEqual([r["draw"] for r in rows if r["kind"] == "reopt"], [0])
            self.assertTrue(os.path.exists(out + ".summary.json"))

    def test_the_worker_count_does_not_change_the_rows(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.jsonl"), os.path.join(d, "b.jsonl")
            run("--draws", "4", "--reopt", "0", "--workers", "1", "--out", a)
            run("--draws", "4", "--reopt", "0", "--workers", "2", "--out", b)
            self.assertEqual(strip_time(rows_of(a)), strip_time(rows_of(b)))

    def test_other_settings_do_not_mix_into_an_old_file(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "mc.jsonl")
            run("--draws", "1", "--reopt", "0", "--workers", "1", "--out", out)
            with self.assertRaises(SystemExit):
                run("--draws", "1", "--reopt", "0", "--workers", "1", "--out", out, "--seed", "1")
            with self.assertRaises(SystemExit):
                run("--draws", "1", "--reopt", "0", "--workers", "1", "--out", out, "--budget", "8")

    def test_the_hours_cap_stops_new_work(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "mc.jsonl")
            run("--draws", "3", "--reopt", "0", "--workers", "1", "--out", out, "--hours", "0")
            self.assertEqual(rows_of(out) if os.path.exists(out) else [], [])


if __name__ == "__main__":
    unittest.main()

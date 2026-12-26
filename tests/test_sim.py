"""Tests for the chip architecture simulator (sim.py).

Green tests reproduce known systems within 2x.
Red tests are designs that must fail: too many layers, zero-thickness dies, free links, an analog store."""
import math, os, random, sys, unittest

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)
import sim  # noqa: E402
import loop  # noqa: E402


def ev(**kw):
    return sim.evaluate(dict(sim.WAFER, **kw))


class TestKnownSystems(unittest.TestCase):
    def test_wafer_is_like_wse3(self):
        r = sim.evaluate(sim.WAFER)
        self.assertTrue(r["feasible"], r["why"])
        self.assertTrue(10 <= r["power_kw"] <= 46, r["power_kw"])          # WSE-3 about 20-23 kW
        flux = r["power_kw"] * 1e3 / r["total_area_cm2"]
        self.assertTrue(21 <= flux <= 86, flux)                             # about 43 W/cm^2

    def test_ibm_cooled_stack_gap(self):
        q = sim.gap_capacity("water", 0.1, 0.01) / 1e4                      # paper: up to ~180 W/cm^2 at 1 cm
        self.assertTrue(90 <= q <= 360, q)
        self.assertLess(sim.gap_capacity("water", 0.1, 0.10) / 1e4, 5)      # cooled stacks must be narrow

    def test_flat_wire_is_two_thirds_of_the_side(self):
        r = sim.evaluate(sim.WAFER)
        side = math.sqrt(r["total_area_cm2"] * 100)
        self.assertAlmostEqual(r["mean_wire_mm"], 2 / 3 * side, delta=0.03 * side)


class TestMustFail(unittest.TestCase):
    def test_a_thousand_layers_and_zero_thickness_are_rejected(self):
        for kw in (dict(family="stack", layers=1000), dict(t_si_mm=0.0), dict(v_pitch_um=0.5),
                   dict(express_frac=1.0), dict(t_si_mm=1.0), dict(family="plasma"), dict(voltage=0.1), dict(layers=0)):
            with self.assertRaises(ValueError, msg=str(kw)):
                ev(**kw)

    def test_rules_of_the_genome(self):
        for kw in (dict(free_energy=1.0), dict(family="stack", layers=4, block=8), dict(gap_mm=0.05)):
            with self.assertRaises(ValueError, msg=str(kw)):
                g = dict(sim.WAFER, **kw)
                sim.evaluate(g)

    def test_hundreds_of_bonded_layers_pay_for_yield(self):
        r = ev(family="stack", layers=512, block=16, t_si_mm=0.03, v_pitch_um=3.0)
        self.assertLess(r["stack_yield"], 0.01)
        self.assertGreater(r["score"], 10 * sim.evaluate(sim.WAFER)["score"])

    def test_analog_store_breaks_quality(self):
        r = ev(store="analog")
        self.assertFalse(r["feasible"])
        self.assertIn("quality", r["why"])

    def test_a_thick_stack_without_gaps_overheats(self):
        r = ev(family="stack", layers=26, block=16)
        self.assertFalse(r["feasible"])
        self.assertIn("hot", r["why"])

    def test_dielectric_in_the_sphere_as_drawn_overheats(self):
        r = sim.evaluate(dict(sim.SPHERE, coolant="dielectric"))
        self.assertFalse(r["feasible"])
        self.assertGreater(r["film_rise_k"], 100)

    def test_express_links_are_not_free(self):
        base = dict(family="stack", layers=8, block=2, gap_mm=0.2, coolant="two_phase")
        plain, linked = ev(**base), ev(**base, express_frac=0.5)
        self.assertGreater(linked["silicon_kusd"], plain["silicon_kusd"])

    def test_a_lone_layer_does_not_halve_a_big_block_s_heat(self):
        # found by both search arms on 2026-12-26: 14 bonded layers, one gap, one more layer.
        # The 14-layer block sends half its heat into a face cold plate, about 94 W/cm2 against 50.
        r = ev(family="cylinder", layers=15, block=14, t_si_mm=0.03, gap_mm=0.2693, coolant="two_phase",
               v_pitch_um=50.0, voltage=0.6114)
        self.assertFalse(r["feasible"])
        self.assertIn("face cold plate", r["why"])

    def test_memory_cannot_cross_a_coolant_gap(self):
        r = ev(family="stack", layers=8, block=1, gap_mm=0.1, memory="stacked")
        self.assertFalse(r["feasible"])


class TestBehaviour(unittest.TestCase):
    def test_analog_live_network_is_allowed_and_cheaper(self):
        r = ev(cim_frac=1.0)
        self.assertTrue(r["feasible"], r["why"])
        self.assertLess(r["energy_pj_per_op"], sim.evaluate(sim.WAFER)["energy_pj_per_op"])

    def test_lower_voltage_needs_more_silicon_but_less_energy_per_op(self):
        lo, hi = ev(voltage=0.6), sim.evaluate(sim.WAFER)
        self.assertGreater(lo["logic_area_cm2"], hi["logic_area_cm2"])
        self.assertLess(lo["compute_pj_per_op"], hi["compute_pj_per_op"])

    def test_low_voltage_pays_for_its_silicon(self):
        lo, hi = ev(voltage=0.45), sim.evaluate(sim.WAFER)
        self.assertLess(lo["energy_kusd"], hi["energy_kusd"])
        self.assertGreater(lo["silicon_kusd"], 2 * hi["silicon_kusd"])

    def test_folded_sheet_needs_express_links(self):
        base = dict(family="folded", layers=26, block=1, gap_mm=0.1)
        plain, linked = ev(**base), ev(**base, express_frac=0.5)
        self.assertLess(linked["wire_pj_per_op"], plain["wire_pj_per_op"])

    def test_a_closed_torus_is_infeasible_not_a_crash(self):
        for n in (3, 23, 38, 200):
            r = ev(family="torus", layers=n, block=1, gap_mm=0.1)
            self.assertIn("score", r)
            if "hole" in r["why"]:
                self.assertFalse(r["feasible"])

    def test_random_genomes_never_crash(self):
        rng = random.Random(0)
        for start in loop.SEEDS:
            g = dict(start)
            for _ in range(150):
                g = loop.mutate(g, rng)
                sim.evaluate(g)


if __name__ == "__main__":
    unittest.main()

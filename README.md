# chip-tco-3d

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25650580.svg)](https://doi.org/10.5281/zenodo.25650580)

A first-order simulator that scores a whole compute-chip architecture by its three-year cost of ownership, and two searches over it. In one search Claude proposes designs. The other uses random mutations.

It accompanies the paper *Whole-Architecture Search for a Continual-Learning Accelerator: Thin-Die Stacks with Two-Phase Coolant Gaps Minimize Three-Year Cost of Ownership* by Valentyn Yakymenko, December 2026. It is published on Zenodo, [doi:10.5281/zenodo.25650580](https://doi.org/10.5281/zenodo.25650580) (all versions; version 2 is [10.5281/zenodo.25653810](https://doi.org/10.5281/zenodo.25653810)), under CC BY 4.0. Copies are here: [PDF](paper/main.pdf), [LaTeX source](paper/main.tex).

## What it found

- The cheapest design is a stack of 19 dies, each 30 µm thick, bonded in blocks of 7, 7 and 5. Gaps of 0.25 mm with boiling dielectric coolant sit between the blocks. SRAM sits beside the logic, vertical links use a coarse 50 µm pitch, and the supply is 0.62 V. Its outline is a cylinder.
- It costs 44.8 k$ over three years for the fixed workload: 23.7 k$ of energy plus 20.9 k$ of silicon. The best flat design costs 50.9 k$, and a WSE-3-like flat wafer costs 58.8 k$.
- **The stack wins only when enough traffic crosses the chip.** These numbers assume that 0.1% of operations send data across the chip (g = 0.001, an estimate). The stack's lead comes from long-range wires. It is 4.4% at g = 0.0003 and 0.8% at g = 0.0001, and with no cross-chip traffic the best flat design is 0.8% cheaper. So stacks win when more than about one operation in 10,000 crosses the chip.
- **The conclusion is robust, the exact design is not.** A Monte Carlo drew all 47 rough constants at once. When both sides are designed again for each draw, a stack wins in 99.6% of 1,474 draws, by a median of 11.2%. The 19-die winner itself meets the heat limits in only 10.8% of 10,000 draws: its blocks are as large as a gap can cool. The stacks found under uncertainty use smaller blocks, a median of 15 dies in blocks of 3.
- The outline barely matters. The best stack, cylinder and sphere are within 2% of each other in eight of nine parameter settings, and 3.4% at ten times the long-range traffic. Thin dies, coolant gaps between blocks and low voltage matter much more.
- Claude reached 44.79 k$ in 40 proposals (4 were infeasible). 2,000 random mutations reached 46.50 k$.
- Along the way the searches found holes in earlier versions of the simulator. The paper describes them.

## Run it

Python 3.10 or later, with numpy.

```bash
pip install numpy
python sim.py                                  # scores two reference designs
python -m unittest discover -s tests           # known systems, and designs that must fail
python families.py --budget 4000 --seed 0      # best design for each outline, by local search
python loop.py --arm random --iterations 2000 --dir runs/random
python loop.py --arm llm --iterations 40 --dir runs/llm
python montecarlo.py --plan                    # Monte Carlo over the rough constants: the plan and its time
python montecarlo.py                           # about 4 hours on 12 workers; rows go to data/montecarlo/
python montecarlo.py --summary                 # summarise the rows written so far
```

The `llm` arm calls the [Claude Code](https://code.claude.com) CLI (`claude -p`) and uses its sign-in. `--llm` and `--effort` pick the model and the effort level. `families.py --params '{"usd_kwh": 0.2}'` overrides any constant in `sim.PARAMS`.

## Files

| File | What it is |
|---|---|
| `sim.py` | The simulator. `evaluate(genome, params)` returns energy per operation and its parts, power, area, heat, links, yield, volume, a feasibility verdict and the score. Its docstring states the model. |
| `loop.py` | The two searches. Each keeps an archive and picks parents by rank, with fewer children preferred. |
| `propose.py` | The call to the Claude Code CLI, and the check of which model actually answered. |
| `families.py` | A local search that keeps the outline fixed, to compare outlines fairly. |
| `tests/test_sim.py` | 18 tests: a WSE-3-like wafer and IBM's cooled stack must land within 2x of published figures, and impossible designs must fail. |
| `montecarlo.py` | A Monte Carlo over the rough constants. Each draw re-scores the paper's designs, and the first draws also re-optimise the best flat and disc-stack designs with the search of `families.py`. `--table` lists every constant, its range and the reason for it. |
| `tests/test_montecarlo.py` | 17 tests: every constant is drawn or held for a stated reason, draws reproduce with any number of workers, the paper's designs score as published, and a stopped run keeps its rows. |
| `data/llm_archive.jsonl` | The run in the paper: 6 seed designs and 40 designs proposed by Claude Opus 5.6 at high effort, each with its rationale and full result. |
| `data/montecarlo/mc_seed0.jsonl.summary.json` | The Monte Carlo in the paper (seed 0): 10,000 draws that re-score the paper's designs and 1,474 that design both sides again. `mc_seed0.jsonl.meta.json` holds the designs and settings. The 13 MB of rows are not in git; `python montecarlo.py --reopt 1474` rebuilds the same rows with any number of workers. |
| `data/random_archive.jsonl` | 2,000 random mutations from the same seeds. |
| `data/families/*.jsonl` | The best design for each outline in nine settings: default constants (seeds 0 and 1), cheaper silicon with dearer energy, pessimistic cooling, a 50 W/cm² boiling limit, and the long-range traffic at ten, 0.3 and 0.1 times its default or none. No flat design was feasible at ten times the traffic. |

Every score in `data/` reproduces exactly with this code. The docstrings were reworded for this release. The equations and constants did not change.

## Limits

This is a first-order analytical model, not a field solver or a validated design tool. Many constants are rough estimates and are marked so in `sim.py`. The heat model is one-dimensional. Treat a result as a direction to study, not as a design to build. A qualified engineer should check any design before anyone builds it.

## Cite

```bibtex
@misc{yakymenko2026chiptco3d,
  author    = {Yakymenko, Valentyn},
  title     = {Whole-Architecture Search for a Continual-Learning Accelerator: Thin-Die Stacks with Two-Phase Coolant Gaps Minimize Three-Year Cost of Ownership},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25650580},
  url       = {https://doi.org/10.5281/zenodo.25650580}
}
```

## License

The code and data are under the Apache License 2.0. See [LICENSE](LICENSE). The paper in `paper/` is also published under CC BY 4.0.

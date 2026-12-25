# What Does an Unobserved Factor Death Cost? A Closed-Form Valuation of Information

Replication package. Return premia die and nobody announces the date. The paper derives what this ignorance costs an investor who has to infer the death from returns, estimates how U.S. factors die after publication, and compares trading rules in real time.

If a premium dies at hazard λ and loses Δ of its Sharpe ratio, the price of not observing the date is

    Π = [ln ρ + ψ(1 + 1/ρ)] / γ,    ρ = Δ² / (2λ),

where γ is risk aversion and ψ is the digamma function (`C` in `code/theory.py`).

## Contents

| Path | Content |
|---|---|
| `code/` | All experiments (Python, with two likelihoods in C) |
| `results/` | Numerical output behind every table and figure |
| `results/paper_numbers.json` | Every generated value in the paper, grouped by table, figure and text |
| `protocols/` | Protocols and the log of every experiment with its outcome |
| `download_data.sh` | Fetches the public source data |

## Setup

Python 3.12 or later and a C compiler. Results were produced with Python 3.15 on macOS (arm64) and the versions in `requirements.txt`.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./code/build_c.sh
./download_data.sh --no-signals      # about 0.4 GB; without the flag, a further 1.9 GB
cd code && export OMP_NUM_THREADS=1  # the scripts run in parallel over factors and draws
```

Run every script from `code/`. Seeds are fixed inside the scripts.

## Data

The source data are not redistributed here.

- **United States:** [Open Source Asset Pricing](https://www.openassetpricing.com), release 2026.10 (Chen and Zimmermann).
- **International:** [jkpfactors.com](https://jkpfactors.com), monthly capped value-weighted factors (Jensen, Kelly and Pedersen).

`signals_wide.parquet` (1.9 GB) is needed only to rebuild trading costs with `r4_costs.py`. Its output, `results/r4_costs.parquet`, is included. The provider may update the international files, in which case results for those samples can differ slightly.

## Tables and figures

`panel` is one of `op` (all U.S. stocks), `nyse20` (without microcaps), `p5` (price above $5), `nyse`, `vw` (value-weighted), `net0.5`, `net` (net of half or all of the spread), or `jkp:world_ex_us`.

| Item | Commands | Output in `results/` |
|---|---|---|
| Figure 1, theory | `closed_form_check.py`, `theory_mc.py`, `theory_mc2.py` | exact formulas in `theory.py`; checks in `theory_mc*.csv` |
| Figure 2, CUSUM exit | `r8_cusum.py`, `r89_check.py` | exact formulas; checks in `r89_mc.csv` |
| Table 1, rival models | `e3_models.py op 36 499 t`; `r1_rivals.py op fit`; `r1_rivals.py op test "types + calendar decay" "partial death" 399` (other pairs: see the `r1_test_*.json` files); `r5_reboot.py op 200` | `e3_test_*`, `r1_*`, `r5_reboot_op.csv` |
| Table 2, mortality and price | `e7_rho.py op 36 300 partial`; `r7_models.py panel fit FD,SD,FDM,SDM 0`; `r7_models.py panel test FT FD 199` | `e7_partial_op_36.csv`, `r7_*` |
| Figure 3, beliefs | `e2b_realtime.py op 36 t`, then `illus.py` | `illus.json` |
| Figure 4, implanted deaths | `e4_implant.py`; `e4_implant.py jkp:world_ex_us` | `e4_implant*.csv` |
| Table 3, separate accounts | `rtx.py op 1`, then `r3_table.py op_1` | `r3_op_1.csv` |
| Figure 5 and Table 4, joint portfolio | `rtx.py panel 1`, then `r6_multi.py panel 1` for `op` and `jkp:world_ex_us` | `r6_*.csv` |
| Table 5, costs and size groups | `r4_costs.py` (optional), then `rtx.py panel 1`, `r3_table.py`, `r6_multi.py panel 1` for each U.S. panel | `r3_*.csv`, `r6_*.csv` |
| Figure 6, wrong hazard | `e2b_realtime.py panel 36 t`, then `x12_insure.py panel` for `op` and `jkp:world_ex_us` | `x12_*.csv` |
| Figure 7, calibration | `e2b_realtime.py panel 36 t` for `op` and `jkp:world_ex_us` | `e2b_calib_t_*_36.csv` |
| Order test | `x3_order.py op 199` | `x3_order_op.json` |
| Hazard shape and groups | `x4_hazard.py 200`, `r5_hazard_null.py 199` | `x4_hazard.csv`, `r5_hazard_null.csv` |
| Price with revival, common shocks | `r9_revival.py`, `hedge_mc.py` | printed; `r89_mc.csv` |

`rtx.py` and `e2b_realtime.py` store monthly forecasts together with the return panel in `results/rtx_*.pkl` and `results/e2b_*.pkl`. These files are not included, because they contain source data. Create them first when a later script asks for them. With the `rtx_*` files of all panels in place, `paper_numbers.py` rebuilds `results/paper_numbers.json` and reports any value that differs from the stored one.

## Reproducibility

`build_c.sh` uses the compiler flags of the stored results. On the original machine the package then returns the stored output of the real-time rules, up to floating-point rounding in the joint portfolio (1e-11). Another compiler or processor changes the likelihoods by about 1e-10. Some parameters lie where the likelihood is flat, so the optimiser can stop at a slightly different point. A build without `-ffast-math` shows the size of this effect. In Table 3 the gain of the schedule over never leaving becomes 133.0 instead of 137.7, and all other gaps change by less than 0.2. In Table 4 no Sharpe ratio changes by more than 0.03. No interval in either comparison gains or loses zero.

## Protocols

| File | Subject |
|---|---|
| `DESIGN.md` | Hypotheses written before returns after the original samples were examined, and a log of deviations |
| `DESIGN_2_holdout.md` | The test on international data, with hashes of the frozen code |
| `DESIGN_3_extensions.md` | Extensions of the theory and robustness |
| `DESIGN_4_review.md` | Rival models, revival, trading from publication, costs, joint portfolios |

The logs cover all experiments, including those that the paper does not report. In `DESIGN_4_review.md` the letter U marks an outcome used in the paper and N one that is not. Table and figure numbers in the logs refer to earlier drafts, and two internal notes that the logs mention are not part of the package. `code/superseded` and `results/superseded` hold first-pass versions that the paper does not use.

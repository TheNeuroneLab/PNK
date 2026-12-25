<div align="center">

# What Does an Unobserved Factor Death Cost?

### A Closed-Form Valuation of Information

*Replication package*

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![C likelihoods](https://img.shields.io/badge/C-likelihoods-555555?style=flat-square&logo=c&logoColor=white)](code/build_c.sh)
[![Data: public](https://img.shields.io/badge/Data-public-2E7D32?style=flat-square)](#data)
[![Seeds: fixed](https://img.shields.io/badge/Seeds-fixed-6A1B9A?style=flat-square)](#reproducibility)
[![Protocols: included](https://img.shields.io/badge/Protocols-included-C62828?style=flat-square)](#protocols)

[Overview](#overview) · [Quick start](#quick-start) · [Data](#data) · [Tables and figures](#tables-and-figures) · [Reproducibility](#reproducibility) · [Protocols](#protocols)

</div>

---

## Overview

Return premia die, and nobody announces the date. The paper derives what this ignorance costs an investor who must infer the death from returns, estimates how U.S. factors die after publication, and compares trading rules in real time.

If a premium dies at hazard $\lambda$ and loses $\Delta$ of its Sharpe ratio, the price of not observing the date is

```math
\Pi=\frac{1}{\gamma}\left[\ln\rho+\psi\left(1+\frac{1}{\rho}\right)\right],\qquad \rho=\frac{\Delta^2}{2\lambda},
```

where $\gamma$ is risk aversion and $\psi$ is the digamma function. The premium enters only through the *detectability ratio* $\rho$, because a larger loss also shows up in returns sooner.

### Main results

| Question | Result | Where |
|:--|:--|:--|
| How much does the hidden date cost? | At the median U.S. factor, $\rho=1.87$, an investor who learns optimally keeps **63%** of the value at risk, if deaths account for the decline of premia | Table&nbsp;2 |
| Does planning for age pay in separate accounts? | An age-based schedule gains **12.8** units of utility over a constant haircut, 95% interval [1.8, 23.3] | Table&nbsp;3 |
| Does learning pay in a joint portfolio? | Outside the U.S. the Sharpe ratio is **2.48** with a filter and **2.06** with the schedule, difference 0.43 [0.17, 0.82]. In the U.S. it is 2.21 and 1.87, difference 0.33 [−0.16, 0.77] | Table&nbsp;4 |
| Does learning survive trading costs? | Net of the full spread the filter gains **19.1** units over the schedule [3.9, 34.9] | Table&nbsp;5 |

<sub>Utility is per factor and year in units of 10⁻³/γ. Brackets are 95% block-bootstrap intervals.</sub>

## Quick start

**1. Install and compile**

```sh
git clone https://github.com/TheNeuroneLab/PNK.git && cd PNK
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./code/build_c.sh
```

**2. Try the formula.** This needs no data.

```sh
cd code

# price for γ = 1 (0.694) and share of the value at risk kept (0.629)
python -c "from theory import C_filter, kappa; print(C_filter(1.87), kappa(1.87))"

# independent check of the closed form with 30-digit arithmetic
python closed_form_check.py
```

**3. Download the data and run an experiment**

```sh
../download_data.sh --no-signals     # about 0.4 GB
export OMP_NUM_THREADS=1             # the scripts parallelise over factors and draws
python rtx.py op 1                   # real-time rules, about two minutes on 8 cores
python r3_table.py op_1              # Table 3
```

> [!IMPORTANT]
> Run every script from `code/`. Paths are relative to that folder.

## Repository

```text
PNK
├── code/                     experiments in Python, two likelihoods in C
│   ├── theory.py             closed forms
│   ├── engine.py             one likelihood for all rival models
│   ├── rtx.py                real-time trading rules
│   ├── build_c.sh            compiles the C code
│   └── paper_numbers.py      collects every value used in the paper
├── results/                  numerical output behind each table and figure
│   └── paper_numbers.json    the same values, grouped by table and figure
├── protocols/                protocols and the log of every experiment
├── download_data.sh          fetches the public source data
└── requirements.txt          exact package versions
```

```mermaid
flowchart LR
    A[Public data] --> B[Standardised<br/>factor returns]
    B --> C[Mortality models<br/>Tables 1 and 2]
    B --> D[Real-time rules<br/>rtx.py]
    D --> E[Separate accounts<br/>Tables 3 and 5]
    D --> F[Joint portfolio<br/>Tables 4 and 5]
    T[Closed forms<br/>theory.py] --> G[Figures 1 and 2]
    C --> H[paper_numbers.json]
    E --> H
    F --> H
    G --> H
```

## Data

The source data are public and are not redistributed here. `download_data.sh` fetches them.

| Sample | Source | Version |
|:--|:--|:--|
| United States | [Open Source Asset Pricing](https://www.openassetpricing.com), Chen and Zimmermann | Release 2026.10 |
| International | [jkpfactors.com](https://jkpfactors.com), Jensen, Kelly and Pedersen | Monthly, capped value weights |

> [!TIP]
> The firm-level signals (1.9 GB) are needed only to rebuild trading costs with `r4_costs.py`. Its output is already in `results/r4_costs.parquet`, so `--no-signals` is enough for everything else.

> [!NOTE]
> The provider may update the international files. Results for those samples can then differ slightly.

## Tables and figures

Results of all runs are stored in `results/`. To regenerate them, use the commands below, each preceded by `python`.

<details>
<summary><b>Values of <code>PANEL</code></b></summary>
<br>

| Value | Sample |
|:--|:--|
| `op` | All U.S. stocks |
| `nyse20` | Without microcaps |
| `p5` | Price above five dollars |
| `nyse` | NYSE stocks only |
| `vw` | Value-weighted |
| `net0.5`, `net` | Net of half or all of the measured spread |
| `jkp:world_ex_us` | World excluding the United States |

</details>

<details open>
<summary><b>Tables</b></summary>
<br>

| Table | Commands | Output |
|:--|:--|:--|
| **1** Rival models | `e3_models.py op 36 499 t`<br>`r1_rivals.py op fit`<br>`r1_rivals.py op test "types + calendar decay" "partial death" 399`<br>`r5_reboot.py op 200` | `e3_test_*`<br>`r1_*`<br>`r5_reboot_op.csv` |
| **2** Mortality and price | `e7_rho.py op 36 300 partial`<br>`r7_models.py PANEL fit FD,SD,FDM,SDM 0`<br>`r7_models.py PANEL test FT FD 199` | `e7_partial_op_36.csv`<br>`r7_*` |
| **3** Separate accounts | `rtx.py op 1`<br>`r3_table.py op_1` | `r3_op_1.csv` |
| **4** Joint portfolio | `rtx.py PANEL 1`<br>`r6_multi.py PANEL 1`<br>for `op` and `jkp:world_ex_us` | `r6_*.csv` |
| **5** Costs and size groups | `r4_costs.py` (optional)<br>`rtx.py PANEL 1`<br>`r3_table.py`<br>`r6_multi.py PANEL 1`<br>for each U.S. panel | `r3_*.csv`<br>`r6_*.csv` |

The other model pairs tested for Table 1 are listed in the `r1_test_*.json` files.

</details>

<details>
<summary><b>Figures</b></summary>
<br>

| Figure | Commands | Output |
|:--|:--|:--|
| **1** Price of the hidden date | `closed_form_check.py`<br>`theory_mc.py`<br>`theory_mc2.py` | Exact formulas in `theory.py`<br>Checks in `theory_mc*.csv` |
| **2** CUSUM exit | `r8_cusum.py`<br>`r89_check.py` | Exact formulas in `r8_cusum.py`<br>Checks in `r89_mc.csv` |
| **3** Beliefs | `e2b_realtime.py op 36 t`<br>`illus.py` | `illus.json` |
| **4** Implanted deaths | `e4_implant.py`<br>`e4_implant.py jkp:world_ex_us` | `e4_implant*.csv` |
| **5** Joint portfolio | As Table 4 | `r6_*.csv` |
| **6** Wrong hazard | `e2b_realtime.py PANEL 36 t`<br>`x12_insure.py PANEL`<br>for `op` and `jkp:world_ex_us` | `x12_*.csv` |
| **7** Calibration | `e2b_realtime.py PANEL 36 t`<br>for `op` and `jkp:world_ex_us` | `e2b_calib_t_*_36.csv` |

</details>

<details>
<summary><b>Results in the text</b></summary>
<br>

| Result | Commands | Output |
|:--|:--|:--|
| Order test | `x3_order.py op 199` | `x3_order_op.json` |
| Hazard shape and groups | `x4_hazard.py 200`<br>`r5_hazard_null.py 199` | `x4_hazard.csv`<br>`r5_hazard_null.csv` |
| Price with revival | `r9_revival.py` | Printed; checks in `r89_mc.csv` |
| Common shocks | `hedge_mc.py` | Printed |

</details>

> [!NOTE]
> `rtx.py` and `e2b_realtime.py` write large files, `results/rtx_*.pkl` and `results/e2b_*.pkl`. They contain source data and are not included. Create them first when a later script asks for them. Once the `rtx_*` files of all panels exist, `paper_numbers.py` rebuilds `paper_numbers.json` and reports any value that differs from the stored one.

## Reproducibility

Seeds are fixed inside the scripts. The stored results were produced with Python 3.15 on macOS (arm64) and the versions in `requirements.txt`. On that machine the package returns the stored output of the real-time rules, up to floating-point rounding in the joint portfolio (1e-11).

> [!WARNING]
> Compile with `build_c.sh`, which uses the flags of the stored results. Another compiler or processor changes the likelihoods by about 1e-10. The optimiser can then stop at a slightly different point where the likelihood is flat.

<details>
<summary><b>How large is this effect?</b></summary>
<br>

We compared the stored results with a build without `-ffast-math`.

| Quantity | Largest change |
|:--|:--|
| Table 3, schedule over never leaving | 137.7 becomes 133.0 |
| Table 3, all other gaps | Less than 0.2 |
| Table 4, Sharpe ratios | 0.03 |

No interval in either comparison gains or loses zero.

</details>

## Protocols

The logs cover all experiments, including those that the paper does not report.

| Protocol | Subject |
|:--|:--|
| [`DESIGN.md`](protocols/DESIGN.md) | Hypotheses written before returns after the original samples were examined, and a log of deviations |
| [`DESIGN_2_holdout.md`](protocols/DESIGN_2_holdout.md) | The test on international data, with hashes of the frozen code |
| [`DESIGN_3_extensions.md`](protocols/DESIGN_3_extensions.md) | Extensions of the theory and robustness |
| [`DESIGN_4_review.md`](protocols/DESIGN_4_review.md) | Rival models, revival, trading from publication, costs, joint portfolios |

<details>
<summary><b>Reading the logs</b></summary>
<br>

- In `DESIGN_4_review.md`, **U** marks an outcome used in the paper and **N** one that is not.
- Table and figure numbers refer to earlier drafts.
- Two internal notes that the logs mention are not part of the package.
- `code/superseded` and `results/superseded` hold first-pass versions that the paper does not use.

</details>

---

<div align="center">
<sub>Questions about the code or the results? Please <a href="https://github.com/TheNeuroneLab/PNK/issues">open an issue</a>.</sub>
</div>

# Protocol 2: common-shock purging, with an untouched holdout (written before any JKP return was read)
Motivation (post hoc, from US data): the filter's shortfall against the schedule sits in 2006-2010, when common shocks looked like deaths.
Theory: if a share R2 of a factor's variance is an observed common shock, evidence accrues at Delta^2/(2(1-R2)) while the loss rate stays
Delta^2/2, so price = (1-R2) C(rho/(1-R2))/gamma < C(rho)/gamma.
Method: loadings B = first K principal components of trailing 120m standardised returns. Forecast errors of the plain filter are regressed on B each
month; the fitted common part is removed from y before updating beliefs. Positions and utility still use raw y.
DEVELOPMENT (contaminated, exploratory): US Open Source panel; K chosen from {1,3,5,8}. All four K are reported.
CONFIRMATION (run ONCE after freezing K and code): JKP value-weight-capped factors, World ex US. Signal = Sharpe ratio in US JKP data over the original
study's sample; post = after that sample. Evaluation starts when >=30 factors have >=60 post months.
 PRIMARY: utility(purged filter) - utility(schedule with same parameters), 24m block bootstrap, two-sided 95%.
 SECONDARY: purged - plain filter; calibration slope; same for Japan, UK, Emerging.
Commitment: the primary result goes in the paper whatever its sign. No re-tuning after the holdout has been seen.

## FROZEN before holdout run: K=5
8002442d29ae7d3d6a938fa8687a982c9916d8ae04a116567af50f044b53e116  purge.py
d424b10cd1a4a290db9e6cf3ae4233630d4aaf59f34582fad7d532f39cc6824e  e9_purged.py
0101f5c7d129d674470d1f46834624fe965e1addbc3bfef39e98f5d939c751ae  jkp.py
f4ff8b6b48245c9678ff7a3e78cedc4508c5ffb13e9ebeaa9bc0fa3152d95315  rt.py
- First launch crashed before any output (year search began before the data). One-line index fix; method unchanged. New hash:
968bc811bd6e8d9bb679d71c45139a43dbbbec744350482ca385e5911e9afe7f  e9_purged.py
## RESULT (primary, run once): purged - schedule = +6.7 [-3.2,18.1], p=0.197. NOT CONFIRMED. Purged - plain = -2.5 [-23.5,20.9].
   US development result (+9.5, p=0.003 at K=5) is therefore reported as exploratory and unconfirmed. No re-tuning.
## Replication of the paper's CORE claims on the same regions (criteria written before running; existing code, unchanged settings)
 R1 invariance: across Delta .2-2.0, CUSUM delay elasticity in [-2,-1.6] and cost elasticity in [0,.4]; filter price within 25% of closed form for rho<=3.
 R2 mortality, World ex US: partial death beats (a) constant haircut and (b) static types (bootstrap interval of gap; parametric test B=99).
 R3 median rho: report with interval.
 All reported whatever the outcome.
 R1 CONFIRMED in all 4 regions. R2 NOT CONFIRMED (gap vs haircut 40.0 [-23.1,118.9]; vs static types 12.3 [-37.8,78.7], p=0.13). R3: rho 1.58 [0.98, 420].
 R4 (added before running): full real-time rule table for World ex US, run once, reported in full.
 R4: ex-US calibration slope 1.01 [0.72,1.30], forecast inside the interval in 9/9 bins. Filter beats trailing mean only; not schedule, haircut, never-leave, one-shot.

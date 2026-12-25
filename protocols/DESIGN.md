# Design (written 2026-12-23, BEFORE any post-sample return was inspected)
Question: what does it cost an investor that the death of a factor premium cannot be observed?
Theory: rho = Delta^2/(2 lambda). Price of unobserved death = [ln rho + psi(1+1/rho)]/gamma.

Data: Open Source Asset Pricing, release 2026.10, original-paper long-short monthly returns (primary);
value-weighted-forced version and daily data (robustness). Standardised by lagged 36m volatility (primary).
Post-sample = months after the original paper's sample end.

H1 (invariance): in real factor returns with an implanted death, delay scales with Delta^-2, cost is almost flat in Delta and
   follows the closed form. Tested by semi-synthetic block bootstrap of actual returns.
H2 (calibration): real-time posterior-weighted forecast theta_j p_jt predicts next-month standardised return with slope 1.
H3 (value of learning): real-time filter has higher realised utility than (a) never leaving (b) deterministic schedule with no
   learning, (c) trailing 60m mean, (d) one-shot exit.
H4 (undecided): report share of factors whose posterior at 2025-12 lies in (.05,.95).
Mortality model: alive Sharpe = b*in-sample Sharpe; dead on arrival prob pi0; hazard lambda; loses share delta.
   Composite likelihood; inference by calendar-month block bootstrap. Primary delta = 1 (full death), delta free reported.
Real-time evaluation: parameters re-estimated each January on data to that date; evaluation starts when >=30 factors have
   >=60 post-sample months. All results are reported whatever their sign; deviations are logged below.

## Deviations / log
- [after e1/e2] Primary spec delta=1 is REJECTED (composite ll -48 vs free delta; calibration slope 0.78, CI excludes 1). Headline moves to
  free delta (partial death); full death is still reported everywhere. H3(b) FAILS: the filter does not beat the no-learning schedule.
  Added (post hoc): e3 rival decay models; e5 model-implied distribution of every realised utility gap, to test whether H3(b)'s
  failure is what the theory predicts at the estimated rho.
- [bug, e3 v1] 'static types' fit hit a local optimum (ll below the constant haircut it nests) => first p-value void. v2: multi-start with
  nested starts and an assertion on nesting. 'Revival' under Gaussian errors fits one-month spikes (b=19, hazard 13/yr) = fat tails;
  v2 estimates every model under Gaussian AND Student-t errors.
- [after e5] The conjecture that theory explains H3(b)'s failure is NOT supported: model implies filter-schedule gap 14.7 [4.3,24.6], realised 2.6
  (1st pct). Reported in the paper as a rejection; the closed form is interpreted as a floor for investors with parameter/model uncertainty.
- [after e6] Predicted fat-tail discount C(J rho)/J does not appear in real daily returns; daily = monthly. Reported as negative.
- [robustness] H4 (undecided share) is NOT robust: .53 (t) vs .07 (Gaussian). Reported as likelihood-dependent, not headline.
- [robustness] Value-weighted: death not separable from static types (gap 1.9 [-8.6,11.8]). Reported.
- [final draft] Precision reruns, settings unchanged, seeds extended: death-vs-static test B=499 (was 99), implied gaps 1000 sims (was 160), mortality intervals 300 replications (was 100). New values replace old ones whatever they are.
- [final rerun outcome] Death vs static types U.S. p=0.002 (B=499). World ex US p=0.092 (was 0.13 in the first run logged in DESIGN_2); still not confirmed.
  Implied filter-schedule gap 14.3 [4.9,24.6] vs realised 2.6 (0.7th pct). Conclusions unchanged.

# Extensions (written 2026-12-23, before any script below was run)
Rule: every experiment below is reported in the paper or its appendix whatever the sign. Nothing is dropped because of its result.
World ex US data have already been opened once: anything run on them here is replication, not a fresh holdout.

THEORY (each must agree with simulation that does not use the derivation)
 T1 Perpetuity: likelihood ratio L of returns (premium vs no premium). Under no-premium law L=a/Gamma(1+a), under the true law a/Gamma(a), a=1/rho.
    => second proof of the closed form; law of final wealth of a log investor.
 T2 Power utility, relative risk aversion g>1, terminal wealth, horizon to infinity: exact price from Gamma functions.
 T3 Hindsight: an observer of the complete record still loses rho*C'(rho) = 1-psi'(1+1/rho)/rho < 1.
 T4 Outside evidence with multiplier m: price C(m rho)/m. Breadth: n*C(rho/n) -> rho/2.
 T5 Any lifetime distribution: share kept >= 1-Gini(lifetime); large rho: ln(mu)+h(xi)-(1+gamma_E).
EMPIRICS
 X1 Invariance of CUSUM cost for h=ln5, ln10, ln20, ln50, ln100 in US factor returns. Expect cost elasticity in [0,.4] for all h.
 X2 Gradual deaths: premium declines linearly over 0,2,5,10 years. Reported: filter cost vs closed form.
 X3 Order test: same random order of 24-month calendar blocks applied to every factor's post-sample history. Static types are invariant to order, deaths are not.
    US and World ex US.
 X4 Constant hazard: hazard = lam*k*age^(k-1) form (Weibull). Interval for k; LR against k=1.
 X5 Heterogeneity: hazard by data type (price/trading vs accounting vs other), by in-sample t (above/below median), by sample-end year (before/after median).
 X6 Leave-one-economic-category-out: rho, real-time gain over never-leave and schedule, slope.
 X7 More rules, real time: normal learner with permanent premia, trailing 120m, 36m; stop when trailing 60m mean <0; CUSUM exit; exponentially weighted mean.
 X8 Proportional costs 0,10,25,50 bp of notional traded when positions change. All rules.
 X9 Power: probability that the evaluation detects the gap over the schedule that the model implies.
 X10 Hindsight in data: smoothed deaths; implied survival curve against the exponential.
 X11 Cost of a wrong hazard/size: theory (simulation) and realised US utility when the hazard is scaled by 1/4..4.

## Log
- x12 (filter vs schedule when both use a wrong hazard; added after seeing X11): first run had a months/years bug in the schedule (gap 13.0 at f=1 against 2.6 in the main table). Void. Fixed, and the script now asserts that it reproduces the main table.
- T1-T5: all confirmed (40 simulated values within 2.1 s.e.; six lifetime distributions).
- X1 cost elasticity .31 (ln5) to .12 (ln100). X2: fading premia cost less than sudden deaths.
- X3 US p=.010 (198 of 199 orders worse), World ex US p=.365: NOT confirmed abroad.
- X4/X5: constant common hazard not rejected; intervals wide. X6: stable.
- X7: filter beats trailing means and CUSUM in US; NOT the normal learner (11.3 [-2.6,24.7]) nor the negative-mean stop. Abroad the normal learner is ahead by 5.3 (n.s.).
- X8: with costs of 25bp or more the schedule overtakes the filter. X9: power 37%.
- X10: hindsight variance ratio .76 (theory .74 at the median rho). X11/x12: learning protects against a wrong hazard; US understated x8: +16.5 [6.1,26.5]; abroad +5.1 [-1.1,13.9].
- x6: slope column was NaN in the first run (missing values in a sum); fixed and rerun, other columns unchanged.
- x7 cumulative figure first used equal month weights, inconsistent with the table; now uses the table's weights.
- x13_anatomy.py (post hoc, descriptive): exact split of realised utility U=q(s-1/2), checked against the main table; concentration of the filter-schedule gap (US: 18.1 without the 12 worst months, -7.1 without the 12 best). Both are reported.
- Correction: the schedule keeps 50% only if the factor is alive at the start. With 31% dead on arrival it keeps 34% (learner 52%). Earlier drafts compared 52% with 50%.

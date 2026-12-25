# Protocol 4: experiments requested by the referee (written before any of them was run)
Every outcome is logged here and reported to the authors. Seeds and block length (24 months) as before.
 V1 Rival: static types + common decay (by age; by calendar time). (a) Cox-type test: H0 = rival, statistic 2[ll(partial death)-ll(rival)], null by resampled
    residuals with both models re-estimated. (b) nested: rival vs rival + death. (c) reverse: H0 = partial death, does the rival fit better than chance? U.S. OP; then world ex US.
 V2 Revival: H0 = partial death, H1 = + revival; same simulated likelihood ratio. Theory: price per year when premia revive (stationary filter).
 V3 Trading starts after the PUBLICATION year; parameters in January q use only factors already published. All rules, intervals.
 V4 Net returns: factor-level trading costs if obtainable. Report rho, price, ranking.
 V5 Benchmarks: empirical-Bayes learner, age-varying haircut, Jones-Pomorski style decay with learning. Filter and schedule against each.
 V6 Multi-factor investor: w = Sigma^-1 mu with real-time shrunk covariance; utility and Sharpe ratio for every rule.
 V7 Unknown size: true Sharpe of each factor is latent, prior learned from the panel, in-sample estimate noisy; death on top. rho, pi0, hazard, test vs types, and as a real-time rule.
 V8 CUSUM total cost including false exits: exact in (h,rho); optimal threshold; check in factor returns.
 V9 Table 5: p-values from the simulated null in place of chi2. Table 3: bootstrap with re-estimation of every model.
 V10 Size groups: excluding microcaps (below NYSE 20th percentile), NYSE only, price>5, value-weighted: models, rho, rules.
 V11 In-sample Sharpe rule abroad: why it wins there; restrict claims.
## Log
- V1 cost construction check: gross-to-net cost 0.64% a month against 0.61% in Chen-Velikov (in-sample). 
- V1 U.S.: types+calendar decay is only 5.2 ll points behind death (types+age 16.5). Cox test H0 types+calendar: p=0.020 (B=399).
- V7: random size adds 18.6 ll (1 parameter); pi0 .31->.17, hazard .053->.045, delta .81->.90.
- V2: revival fit = spells of ~9 months (hazard 1.4/yr) in both samples, i.e. short-run momentum. Adding two momentum terms (lag 1; lags 2-12) raises ll by 301 (US) / 273 (ex US);
  revival then adds 0.0 in the US (eta=0). Ex US a fast-switching solution (2-month spells) remains 20 points better; slow revival adds 0.
### Outcomes (all experiments; U = in the paper, N = reported to the authors only)
- V1 (a) without momentum terms, H1 = partial death: static types p=.002 (U); + publication step .005 (U); + age decay .005 (U); + calendar decay .020 (U, reproduced twice); unknown size, types + calendar vs death .010.
  (b) death added to types + calendar: p=.0125 (U). (c) reverse test, H0 = death, H1 = types + calendar: p=.005, so death alone is also rejected (N; the text says neither is sufficient alone).
  Sensitivity with two momentum terms in every model: types .005 (U); types + calendar .245; types + age .145; nested .16; nested with unknown size .020 (N, all four to be reported together). World ex U.S.: types + calendar .065, types + age .065 (N).
- V2 revival: p=.005 without momentum terms, spells of 9 months; rate 0 with momentum terms in the U.S. (U). Ex U.S. p=.005, and ~20 points remain after momentum terms (N).
- V3 from publication, U.S. 2002-2025: filter 43.3, schedule 44.1, decay learner 45.9, age haircut 45.0, empirical Bayes 30.2, haircut 31.3, in-sample -85.9, never leave -93.6, trailing mean -57.5 (U).
  From the end of the samples: schedule - haircut 8.6 [-1.6,18.0] (N). Ex U.S.: in-sample 146.8, filter 144.8, schedule 131.3 from publication; 150.5, 151.2, 132.2 from the end of the samples (N in the main text, words only).
- V4 net of the full spread, 85 factors: filter 15.7, haircut -1.9, gaps significant (U); net of half the spread not significant (U). Same 114 equal-weighted factors before costs: joint Sharpe ratio of the filter 1.88, haircut 2.05, schedule 1.95, empirical Bayes 2.22 (N).
- V5 schedule, filter, age haircut and decay learner tie; schedule, age haircut and decay learner beat the constant haircut; filter does not significantly (U).
- V6 joint investor: Sharpe ratios in the paper (U). Utility at full positions is negative for every rule at a 120-month window: U.S. filter -35, schedule -315, haircut -863; ex U.S. -136, -265, -523 (N; utility gains removed from the paper for this reason).
  60-month window: trailing mean beats the filter, 2.41 vs 2.19 U.S., 2.81 vs 2.17 ex U.S. (N). Correlations ignored: filter behind the other rules (U, appendix).
- V7 unknown size: ratio 2.57, share kept 66% (U).
- V8 exact total cost of the CUSUM, best threshold 2 ln(rho) (U). Checked by simulation.
- V9 simulated p-values for the hazard tests .50, .52, .49, .20 (U); bootstrap with re-estimation, B=200 (U).
- V10 types vs death: no microcaps .005, NYSE .010, price>5 .005, net .005 (U); value-weighted not separated (U). Filter - haircut not significant in any size group (U).
- V11 share of the in-sample Sharpe ratio realised: .957 ex U.S., .426 U.S. (U). Claim on planning limited to high-mortality markets (U).
- Momentum-enhanced rules: adding death gains 6.4 [-5.6,17.0] (N).
- Price when a common calendar decline is modelled together with death (`r12_nested_price.py`, sizes at the end of each original sample): share kept .75 (loss 25% of the value at risk) against .63 with death alone; unknown size .73; with momentum terms .79 and .76 against .60 (N; the paper scopes its prices to a decline that consists of deaths alone).
- 2026-12-25: paper merged into one document of at most 10,000 words. The results of the former Online Appendix that are no longer in the paper are listed at the top of `REPORT_negative_results.md`; all of them remain in `results/` and in `code/superseded/draft5/`.

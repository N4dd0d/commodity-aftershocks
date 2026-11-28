# Commodity aftershocks

Do extreme daily moves in commodity futures leave aftershocks the way earthquakes do, and does a seismology-style
model of those aftershocks forecast the next extreme day better than a volatility model?

The project looks at 33 roll-adjusted commodity futures (energy, metals, grains and oilseeds, livestock, softs) from
1970 to July 2026 in two ways:

1. **Aftershock profiles.** After every large main shock, count how often the following 250 days move by more than two
   pre-shock standard deviations, subtract the pre-shock rate, and fit the excess with the Omori-Utsu law and with an
   exponential decay. The same profile is computed on panels simulated from GJR-GARCH-t and FIGARCH-t fitted to each
   market, so the data are compared with what standard volatility models already imply.
2. **Pooled ETAS forecasts.** A marked Hawkes process with an Omori kernel (ETAS) is fitted to extreme days in all
   markets at once, and its excitation is added to the next-day exceedance forecasts of three volatility models in a
   walk-forward evaluation from 1995.

## Method

### Aftershock profiles

Returns are standardized by an ex-ante EWMA volatility (centre of mass 60 days, lagged one day). A main shock is a day
with `|z| > 4` (downside and upside separately); runs of shocks are declustered with the Ferro-Segers (2003) extremal
index, and only the largest shock of each cluster is kept. For lag `tau = 1..250`

```
n(tau) = share of main shocks followed at lag tau by |r| > 2 sigma_pre
n0     = same rate on days -250..-60 before the shock
```

The pooled counts are fitted by Poisson maximum likelihood with

```
Omori-Utsu:   E n(tau) = n0 + K / (tau + c)^p
exponential:  E n(tau) = n0 + A exp(-tau / T)
```

`dNLL = NLL_Omori - NLL_exp` is negative when the power law fits better (both have three free parameters including
`n0` fixed from the pre-shock window). Confidence bands for `p` come from a calendar-year block bootstrap (300 draws),
so shocks from the same year (2008, 2020, 2022) are resampled together.

Each market is also fitted with GJR-GARCH(1,1)-t and FIGARCH(1,d,1)-t; 40 panels of the same length are simulated
from each and run through exactly the same pipeline. The columns `share` report how often a simulated panel is at
least as extreme as the data.

### ETAS

Extreme days are `|r_t| / sigma_t > 3` with a slow ex-ante EWMA sigma (centre of mass 250 days), and the mark is the
exceedance `m = |z| - 3`. Time is counted in each market's own trading days. The intensity of market `j` is

```
lambda_j(t) = mu_j + sum_{t_i < t} K exp(alpha m_i) / (t - t_i + c)^p
```

with a background rate `mu_j` per market and `K, alpha, c, p` shared by all markets. The log-likelihood uses the closed
form compensator

```
Lambda_j(T) = mu_j T + sum_i K exp(alpha m_i) [c^(1-p) - (T - t_i + c)^(1-p)] / (p - 1)
```

and is maximized with an analytic gradient (numba). The branching ratio is
`n = K c^(1-p) / (p - 1) * E exp(alpha m)`. Goodness of fit is checked by time rescaling (Ogata 1988): under the
model, the increments of `Lambda_j` between events are i.i.d. Exp(1), which is tested with Kolmogorov-Smirnov.

### Walk-forward forecasts

Target: `y_t = 1{|r_t - mu| / sigma_t > 2.5}`, where `sigma_t` is the one-step-ahead volatility of

| model | estimation |
|---|---|
| `gjr` | GJR-GARCH(1,1)-t, expanding window, refitted every 2 years |
| `figarch` | FIGARCH(1,d,1)-t, expanding window, refitted every 2 years |
| `gjr_rolling` | GJR-GARCH(1,1)-t on the last 504 days, refitted every 126 days |

The model's own tail probability `p0 = P(|t_nu| > 2.5)` enters as an offset, and two logistic forecasts are fitted on
the training sample of each block:

```
baseline:  logit P(y_t = 1) = logit p0_t + a
augmented: logit P(y_t = 1) = logit p0_t + a + b log(1 + E_t / mu_j)
```

`E_t` is the ETAS excitation from extreme days strictly before `t`, with ETAS refitted at the same dates. The
baseline is recalibrated, so any gain of the augmented model is not just a correction of the average tail
probability. Out-of-sample log loss and Brier score are compared with a Diebold-Mariano test on the daily sum of loss
differences across markets (Newey-West, 10 lags), which handles cross-market dependence on the same date.

## Data

Daily excess-return price indices of first generic futures from Artur Sepp's
[TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems) repository, downloaded at run time from a
pinned commit and checked against a SHA-256 hash (the data are not redistributed here). Market-wide holiday rows and
zero returns (stale prints) are removed. Twelve markets have exchange daily price limits (US grains and oilseeds,
canola, livestock, cotton); on locked-limit days the settlement understates the true move and spreads it over several
days, which looks like an aftershock, so every result is also reported for the 21 markets without daily limits.

## Usage

```bash
pip install -e .                       # or pip install -r requirements-lock.txt for the tested versions
aftershocks download
aftershocks aftershocks                # profiles, bootstrap and simulated nulls, about 3 minutes
aftershocks etas                       # full-sample pooled ETAS and time-rescaling tests, about 10 seconds
aftershocks forecast                   # walk-forward evaluation 1995-2026, about 8 minutes
aftershocks summary                    # results/summary.md
pytest
```

Options: `--markets CL1 NG1 GC1` restricts the panel, `--start` changes the first date, `forecast --first-test` and
`--refit-years` change the walk-forward design. Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, numba 0.68,
arch 9.0, statsmodels 0.15. Full tables are in `results/`.

## Results

### 1. Aftershocks exist, but they are weaker than GARCH implies

![Aftershock profiles](results/aftershock_profiles.png)

| shocks | markets | main shocks | p (90% band) | dNLL data | dNLL GJR null | share | dNLL FIGARCH null | share |
|---|---|---|---|---|---|---|---|---|
| down | all | 386 | 0.32 (0.18-0.45) | -79.2 | -17.8 | 0.00 | -73.3 | 0.40 |
| down | no daily limits | 298 | 0.29 (0.14-0.41) | -52.6 | -13.6 | 0.00 | -51.7 | 0.47 |
| up | all | 314 | 0.24 (0.16-0.34) | -51.6 | -17.5 | 0.00 | -62.7 | 0.75 |
| up | no daily limits | 197 | 0.21 (0.09-0.32) | -26.7 | -14.1 | 0.17 | -46.1 | 0.93 |

| shocks | markets | excess rate, days 1-20 | GJR null | FIGARCH null | excess rate, days 101-250 | GJR null | FIGARCH null |
|---|---|---|---|---|---|---|---|
| down | all | 0.086 | 0.132 | 0.133 | 0.035 | 0.070 | 0.047 |
| down | no daily limits | 0.087 | 0.122 | 0.130 | 0.038 | 0.066 | 0.045 |
| up | all | 0.098 | 0.149 | 0.130 | 0.049 | 0.077 | 0.046 |
| up | no daily limits | 0.098 | 0.141 | 0.126 | 0.054 | 0.070 | 0.045 |

- After a 4-sigma day the rate of 2-sigma days rises three- to fivefold in the first week (from a pre-shock rate of
  about 0.05) and is still 0.035-0.054 above it five to twelve months later. The decay is much closer to a power law than to an exponential:
  `dNLL` is between -27 and -79, and the bootstrap keeps the power law ahead in every resample of the pooled panel.
- The exponent is small (`p` about 0.2-0.3, well below the `p` about 1 of earthquakes and of the Lillo-Mantegna results
  for equity indices), so the memory is long and the curve is flat after the first weeks.
- GJR-GARCH produces a curve that is closer to exponential than the data (share 0.00 in three of four rows), but
  FIGARCH reproduces the shape: its simulated `dNLL` is as negative as in the data. The power-law shape is what a long
  memory volatility model already implies.
- The level is the surprise. In the first 20 days the data have about a third fewer aftershocks than both simulated
  models, and none of the 40 simulated GJR or FIGARCH panels has an early excess as low as the data in any pooled row.
  Late aftershocks are also below the GJR null; against FIGARCH they are lower after downside shocks and slightly
  higher after upside shocks. The largest commodity moves behave partly like jumps that feed volatility less than a
  GARCH recursion assumes.
- Excluding the markets with daily limits changes nothing material, so the profiles are not an artifact of locked
  limit days.

Per sector (in `results/aftershocks.csv`) the bands are wide; the power law still wins in 77-100% of bootstrap
draws. Grains have the fastest decay (`p` 0.46-0.61) and upside energy shocks (supply squeezes) have almost no decay
over 250 days.

### 2. Pooled ETAS: strong clustering with a short kernel

| markets | events | c (days) | p | alpha | branching | LR vs Poisson | KS Poisson | KS ETAS |
|---|---|---|---|---|---|---|---|---|
| all | 3730 | 15.7 | 2.76 | 0.11 | 0.50 | 3489 | 0.291 | 0.049 |
| no daily limits | 2257 | 14.4 | 2.56 | 0.11 | 0.50 | 1833 | 0.274 | 0.048 |
| livestock | 251 | 5.7 | 1.68 | 0.19 | 0.74 | 484 | 0.422 | 0.070 (p = 0.17) |
| softs | 760 | 10.4 | 1.80 | 0.20 | 0.53 | 546 | 0.260 | 0.038 (p = 0.23) |

About half of all 3-sigma days are triggered by earlier ones (branching ratio 0.50, stable between 0.49 and 0.58
across all 16 walk-forward refits). The kernel, however, is not Omori-like: with `c` about 15 days and `p` about 2.5-3
it is close to an exponential, with a median delay of about 8 days and a mean of about 3 weeks. Time rescaling removes most of the misfit (KS
distance from 0.29 to 0.05) but still rejects for the pooled panel, energy, metals and grains; livestock and softs
pass. The magnitude effect is weak (`alpha` about 0.1): a 6-sigma day triggers only about 40% more than a 3-sigma day.

### 3. ETAS adds nothing to a well-estimated volatility model

![Calibration by ETAS excitation](results/calibration.png)

Out of sample 1995-2026, 222,731 market-days, observed exceedance rate 2.1-2.5%:

| volatility model | log loss, baseline | log loss, + ETAS | gain | DM t | Brier gain | DM t |
|---|---|---|---|---|---|---|
| GJR-t, expanding | 0.1029 | 0.1029 | -0.01% | -0.40 | -0.00% | -0.29 |
| FIGARCH-t, expanding | 0.1051 | 0.1051 | -0.00% | -0.68 | -0.00% | -0.97 |
| GJR-t, rolling 2 years | 0.1153 | 0.1142 | 0.94% | 5.98 | 0.25% | 5.01 |

- With an expanding-window GJR or FIGARCH the ETAS excitation is worthless: the estimated slope `b` is between -0.08
  and 0.03 in every block and the observed exceedance rate is flat across deciles of excitation (left and middle
  panels). Per sector the differences are within 0.1% with mixed signs. For GJR the slope is even slightly negative,
  in line with section 1: after a cluster of extreme days GJR already expects slightly more exceedances than occur.
- With a two-year rolling GJR the excitation helps clearly in every sector except livestock. The rolling model
  underpredicts exceedances (1.9% vs 2.5%) and misses the clusters: in the top excitation decile the observed rate is
  4.6% against 2.4% predicted, and the ETAS term brings it to 4.2%. The excitation is a useful patch for a short-window
  volatility model, not new information.
- The raw t tail probability of GJR underpredicts the 2.5-sigma rate (2.0% vs 2.1%), which the recalibrated intercept
  fixes; this is why the baseline is recalibrated before any comparison.

## Limitations

- Bloomberg generic first-month series with excess-return roll adjustment; roll days can create artificial moves,
  and the series are not reconstructed from individual contracts.
- Daily closes only. Intraday aftershocks, which is where Omori behaviour is usually documented, are not observed;
  the first lag already averages a full session.
- Locked-limit days are handled only by excluding limit markets, not by modelling the censoring.
- ETAS uses one shared kernel for all markets (with separate background rates) and no cross-market triggering, so
  spillovers between, for example, Brent and WTI are absorbed into each market's own clustering.
- FIGARCH `d` is 0.25-0.65 for most markets but 0.81-0.99 for three (WTI is practically integrated), which makes
  those simulated paths more persistent than the real series and can favour FIGARCH in the shape comparison.
- The forecast target is a single threshold (2.5 sigma) and horizon (one day). Longer horizons, where long memory
  should matter more, are not evaluated.
- The data end in July 2026 and the comparison is on one public dataset without trading costs; nothing here is a
  trading strategy.

## References

- Omori F. (1894), Utsu T. (1961): aftershock decay laws.
- Ogata Y. (1988), Statistical models for earthquake occurrences and residual analysis for point processes, JASA 83.
- Lillo F., Mantegna R. N. (2003), Power-law relaxation in a complex system: Omori law after a financial market crash,
  Physical Review E 68.
- Ferro C., Segers J. (2003), Inference for clusters of extreme values, JRSS B 65.
- Baillie R., Bollerslev T., Mikkelsen H. O. (1996), Fractionally integrated GARCH, Journal of Econometrics 74.
- Glosten L., Jagannathan R., Runkle D. (1993), On the relation between the expected value and the volatility of the
  nominal excess return on stocks, Journal of Finance 48.
- Diebold F., Mariano R. (1995), Comparing predictive accuracy, JBES 13.
- Sepp A., TrendFollowingSystems (GitHub), source of the futures data.

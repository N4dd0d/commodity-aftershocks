# Commodity volatility: aftershocks, jump GARCH and self-exciting jumps

Three connected studies of extreme daily moves in 33 roll-adjusted commodity futures, 1970 to July 2026, in one
package:

1. **Aftershocks** (part 1): do extreme moves leave aftershocks the way earthquakes do, and does a seismology-style
   ETAS model forecast the next extreme day better than a volatility model? After 4-sigma days, commodity futures
   have about a third fewer aftershocks than GJR-GARCH implies.
2. **Jump GARCH with a separate jump channel** (part 2): if large moves are partly jumps, and jumps raise volatility
   less persistently than ordinary news, a GARCH recursion that treats every squared return the same overstates the
   aftermath of large moves. A jump GARCH in which jumps feed volatility through a separate, short-lived channel
   reproduces the observed aftershocks and forecasts better out of sample.
3. **Self-exciting jump probability** (part 3): the jump probability of that model becomes time-varying and
   self-exciting, in the spirit of the ARJI model of Chan and Maheu (2002). Do jumps cluster beyond what volatility
   clustering already implies, and does modelling that clustering improve forecasts?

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
cvol download

cvol aftershocks profiles              # part 1: profiles, bootstrap and 200 simulated panels per null model
cvol aftershocks etas                  # part 1: full-sample pooled ETAS and time-rescaling tests
cvol aftershocks forecast              # part 1: walk-forward evaluation 1995-2026
cvol aftershocks summary               # results/aftershocks/summary.md

cvol jump fit                          # part 2: in-sample fits of 5 models x 33 markets
cvol jump aftershocks                  # part 2: simulated aftershock profiles
cvol jump forecast                     # part 2: walk-forward 1995-2026
cvol jump summary                      # results/jump/summary.md

cvol arji fit                          # part 3: 6 models x 33 markets and the bootstrap LR null (6 draws per market)
cvol arji simulate                     # part 3: simulated clustering and aftershocks
cvol arji forecast                     # part 3: walk-forward 1995-2026
cvol arji summary                      # results/arji/summary.md
pytest
```

`--markets "CL1,NG1,GC1"` restricts the panel, `--start` changes the first date, `--workers` sets the number of
processes and `--out` the output folder (default `results/<part>`); `forecast --first-test` and `--refit-years`
change the walk-forward design. Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, numba 0.68, arch 9.0,
statsmodels 0.15.

The package keeps the shared parts once: `data.py` (download and returns), `events.py` (ex-ante volatility, main
shocks), `omori.py` (aftershock profiles and decay fits), `filters.py` and `models.py` (one Numba filter and one set of
GARCH, jump GARCH and ARJI models; the constant-probability models are the ARJI model with the intensity switched
off), `stats.py` (Newey-West and Diebold-Mariano) and `plotting.py`. The three studies are in `aftershocks/`, `jump/`
and `arji/`.

## Part 1. Aftershocks and ETAS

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

### Method



#### Aftershock profiles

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

`dNLL = NLL_Omori - NLL_exp` is negative when the power law fits better. With `n0` fixed from the pre-shock window
the Omori law has three free parameters (`K`, `c`, `p`) and the exponential two (`A`, `T`), so
`results/aftershocks/aftershocks.csv` also reports `dAIC = 2 dNLL + 2`; the conclusions below hold on either scale.
The Poisson likelihood treats the counts at different lags as independent, although the same main shocks enter all
250 lags, so `dNLL` overstates the evidence; the bootstrap share is the more reliable measure. Confidence bands for `p` come from a calendar-year block bootstrap (300 draws),
so shocks from the same year (2008, 2020, 2022) are resampled together.

Each market is also fitted with GJR-GARCH(1,1)-t and FIGARCH(1,d,1)-t; 200 panels of the same length are simulated
from each and run through exactly the same pipeline. The columns `share` report how often a simulated panel is at
least as extreme as the data.

#### ETAS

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

#### Walk-forward forecasts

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

### Results



#### 1. Aftershocks exist, but they are weaker than GARCH implies

![Aftershock profiles](results/aftershocks/aftershock_profiles.png)

| shocks | markets | main shocks | p (90% band) | dNLL data | dNLL GJR null | share | dNLL FIGARCH null | share |
|---|---|---|---|---|---|---|---|---|
| down | all | 386 | 0.32 (0.18-0.45) | -79.2 | -16.0 | 0.00 | -68.5 | 0.31 |
| down | no daily limits | 298 | 0.29 (0.14-0.41) | -52.6 | -14.5 | 0.00 | -48.1 | 0.42 |
| up | all | 314 | 0.24 (0.16-0.34) | -51.6 | -16.6 | 0.00 | -68.4 | 0.84 |
| up | no daily limits | 197 | 0.21 (0.09-0.32) | -26.7 | -14.3 | 0.11 | -47.4 | 0.96 |

| shocks | markets | excess rate, days 1-20 | GJR null | FIGARCH null | excess rate, days 101-250 | GJR null | FIGARCH null |
|---|---|---|---|---|---|---|---|
| down | all | 0.086 | 0.132 | 0.133 | 0.035 | 0.070 | 0.047 |
| down | no daily limits | 0.087 | 0.123 | 0.128 | 0.038 | 0.065 | 0.044 |
| up | all | 0.098 | 0.150 | 0.133 | 0.049 | 0.078 | 0.046 |
| up | no daily limits | 0.098 | 0.143 | 0.128 | 0.054 | 0.075 | 0.045 |

- After a 4-sigma day the rate of 2-sigma days rises three- to fivefold in the first week (from a pre-shock rate of
  about 0.05) and is still 0.035-0.054 above it five to twelve months later. The decay is much closer to a power law than to an exponential:
  `dNLL` is between -27 and -79, and the bootstrap keeps the power law ahead in every resample of the pooled panel.
- The exponent is small (`p` about 0.2-0.3, well below the `p` about 1 of earthquakes and of the Lillo-Mantegna results
  for equity indices), so the memory is long and the curve is flat after the first weeks. The equity evidence comes
  from intraday data: Weber et al. (2007) find Omori decay with an exponent near 1 after crashes and on all scales,
  and Petersen et al. (2010) relate the decay to the size of 219 volatility shocks in 531 US stocks at one-minute
  resolution. Daily commodity data measure the slow tail of that relaxation, weeks to months after the shock, where
  a flatter curve is what a long-memory volatility process implies.
- GJR-GARCH produces a curve that is closer to exponential than the data (share 0.00 in three of four rows), but
  FIGARCH reproduces the shape: its simulated `dNLL` is as negative as in the data. The power-law shape is what a long
  memory volatility model already implies.
- The level is the surprise. In the first 20 days the data have about a third fewer aftershocks than both simulated
  models, and none of the 200 simulated GJR or FIGARCH panels has an early excess as low as the data in any pooled row.
  Late aftershocks are also below the GJR null; against FIGARCH they are lower after downside shocks and slightly
  higher after upside shocks. The largest commodity moves behave partly like jumps that feed volatility less than a
  GARCH recursion assumes.
- Excluding the markets with daily limits changes nothing material, so the profiles are not an artifact of locked
  limit days.

Per sector (in `results/aftershocks/aftershocks.csv`) the bands are wide; the power law still wins in 77-100% of
bootstrap draws, and by AIC in every sector except upside energy shocks (dAIC +0.7). Grains have the fastest decay (`p` 0.46-0.61) and upside energy shocks (supply squeezes) have almost no decay
over 250 days.

#### 2. Pooled ETAS: strong clustering with a short kernel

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

#### 3. ETAS adds nothing to a well-estimated volatility model

![Calibration by ETAS excitation](results/aftershocks/calibration.png)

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

### Limitations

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

## Part 2. Jump GARCH with a separate jump channel

### Model

Returns in percent, with diffusion variance `h_t = h^c_t + h^j_t`:

```
r_t = mu + sqrt(h_t) (x_t - pi m)
x_t ~ N(0, 1)              with probability 1 - pi   (diffusion day)
x_t ~ N(m, 1 + s^2)        with probability pi       (jump day)
```

so a jump is a draw whose size scales with the current volatility. The filter computes the posterior probability that
day `t` contained a jump,

```
w_t = pi phi((u_t - m) / sqrt(1 + s^2)) / sqrt(1 + s^2) / [(1 - pi) phi(u_t) + pi phi((u_t - m) / sqrt(1 + s^2)) / sqrt(1 + s^2)]
u_t = (r_t - mu) / sqrt(h_t) + pi m
```

and splits the squared innovation `eps_t^2 = (r_t - E_{t-1} r_t)^2` between two channels:

```
h^c_{t+1} = omega + beta h^c_t + (alpha + gamma 1{eps_t < 0}) (1 - w_t) eps_t^2
h^j_{t+1} =         rho  h^j_t + (a_J   + g_J   1{eps_t < 0})      w_t  eps_t^2
```

Everything is predictable: `w_t` uses only data up to `t`. The conditional variance of the return is
`kappa h_t` with `kappa = 1 + pi (m^2 + s^2) - (pi m)^2`. Stationarity is checked with the spectral radius of the 2x2
expected feedback matrix of the two channels.

| model | free parameters | description |
|---|---|---|
| `gjr_n` | 5 | GJR-GARCH(1,1), normal |
| `gjr_t` | 6 | GJR-GARCH(1,1), Student t (the usual benchmark) |
| `jump_equal` | 8 | jump mixture, one channel: `rho = beta`, `a_J = alpha`, `g_J = gamma`, so every squared return feeds the same recursion |
| `jump_split` | 11 | jump mixture, separate jump channel (the model of this part) |
| `jump_none` | 8 | jump mixture, jumps do not feed volatility at all (`a_J = g_J = 0`) |

`jump_equal` is nested in `jump_split` with three restrictions, so the likelihood ratio has a chi-squared(3) limit.
The filter and the simulator are written in numba; estimation is maximum likelihood with L-BFGS-B, several starting
values and nested starting points (`jump_split` always starts from the fitted `jump_equal`), so the larger model never
ends below the smaller one.

### Evaluation

1. **In sample**, full history of each market: parameters, likelihood ratio of split vs one channel, AIC/BIC, the
   variance response to a 5-sigma drop, and the share of 4-sigma days that the filter classifies as jumps.
2. **Aftershocks**: the profile from part 1 (declustered 4-sigma main shocks, rate of 2-sigma days in
   the following 250 days above the pre-shock rate) is computed on the data and on 40 panels simulated from each fitted
   `gjr_t`, `jump_equal` and `jump_split`. `share` is the fraction of simulated panels at or below the data.
3. **Out of sample**: walk-forward from 1995, expanding window, all models refitted every 2 years per market. Scores are
   the one-step-ahead predictive log density and QLIKE (`log V_t + (r_t - mu)^2 / V_t`, with each model's own mean). Diebold-Mariano statistics compare
   each model with `jump_split` on the daily sum of losses across markets (Newey-West, 10 lags); positive values favour
   `jump_split`.

### Results



#### 1. Jumps raise volatility more on the day, then fade within days

![Impulse response and jump classification](results/jump/impulse_response.png)

| | all 33 markets | no daily limits (21) |
|---|---|---|
| jump probability `pi` (median) | 0.15 | 0.15 |
| jump size sd relative to diffusion, `sqrt(1 + s^2)` (median) | 1.93 | |
| half-life of the diffusion channel (median, days) | 55 | 59 |
| half-life of the jump channel (median, days) | 2.6 | 2.4 |
| LR split vs one channel (sum, 3 df per market) | 1577 | 1059 |
| markets where split beats one channel at 5% | 32 / 33 | 20 / 21 |
| log-likelihood gain of split over GJR-t (sum) | 775 | 393 |
| markets with the best BIC: split / GJR-t / other | 17 / 13 / 3 | 9 / 10 / 2 |

- The separate channel is supported almost everywhere: the likelihood ratio rejects the single channel in 32 of 33
  markets (the exception is ethanol, `LR = 1.6`), and in every sector.
- The jump channel is not weak but short. Its loading is larger than the diffusion loading in 24 markets (median ratio
  1.3), but its persistence `rho` is about 0.77 against `beta + alpha` of about 0.99. For a 5-sigma drop in the median
  market, conditional variance rises 181% the next day in the split model against 153% in GJR-t, but after 20 days the
  remaining rise is 55% against 134%. Over any horizon beyond a few days the jump feeds volatility much less.
- Moves above about 4 conditional standard deviations are classified as jumps almost with certainty. Every
  declustered 4-sigma main shock is classified as a jump in 28 of 33 markets, and at least 88% in the others.
- In three markets (lean hogs, feeder cattle, cotton) `pi` sits at its upper bound of 0.5 and the jump channel is
  slower (half-life 6-13 days). There the "jump" component works as a second volatility regime rather than as rare
  jumps.

#### 2. The split model reproduces the aftershock puzzle

![Aftershocks: data vs simulated models](results/jump/aftershocks.png)

| shocks | markets | data, days 1-20 | GJR-t | one channel | split | share split <= data | data, days 101-250 | GJR-t | one channel | split |
|---|---|---|---|---|---|---|---|---|---|---|
| down | all | 0.086 | 0.133 | 0.132 | 0.089 | 0.25 | 0.035 | 0.071 | 0.068 | 0.051 |
| down | no daily limits | 0.086 | 0.123 | 0.123 | 0.081 | 0.72 | 0.038 | 0.065 | 0.062 | 0.046 |
| up | all | 0.098 | 0.150 | 0.152 | 0.111 | 0.10 | 0.049 | 0.075 | 0.077 | 0.060 |
| up | no daily limits | 0.097 | 0.142 | 0.138 | 0.106 | 0.23 | 0.054 | 0.073 | 0.071 | 0.056 |

- None of the 40 simulated GJR-t or one-channel panels has as few early aftershocks as the data. The split model lands
  on the data: its median early excess is within 0.015 of the observed value, and the data are inside or at the edge
  of its simulated distribution in every pooled row (share 0.10-0.72).
- Adding jumps alone does not help: the one-channel jump model is as far from the data as GJR-t. What matters is that
  the jump part of a large move decays quickly.
- Late aftershocks (5-12 months) also move most of the way towards the data, but after downside shocks the split model
  still has about 50% more than observed for the full panel. Some long-horizon overreaction remains in the slow
  diffusion channel.

#### 3. Small but significant gains out of sample

Walk-forward 1995-2026, 222,731 market-days:

| model | log score | DM t vs split | QLIKE | DM t vs split |
|---|---|---|---|---|
| GJR normal | -6.4741 | 17.5 | -7.3104 | 3.4 |
| GJR-t | -6.4550 | 3.2 | -7.3099 | 4.3 |
| jump, one channel | -6.4558 | 7.4 | -7.3100 | 4.1 |
| **jump, split channels** | **-6.4540** | | **-7.3129** | |

| | log score GJR-t | log score split | QLIKE GJR-t | QLIKE split |
|---|---|---|---|---|
| 20 days after a 4-sigma move (9,096 obs) | -6.6820 | -6.6748 | -6.8017 | -6.8280 |
| all other days (213,635 obs) | -6.4453 | -6.4446 | -7.3315 | -7.3336 |

- The split model has the best predictive density and the best variance forecast overall, with Diebold-Mariano
  statistics between 3 and 18 against all alternatives.
- The gain is concentrated where the model differs: in the 20 days after a large move the log score improves by 0.0072
  per observation and QLIKE by 0.026, against 0.0007 and 0.002 on other days.
- By sector, the split model beats GJR-t on QLIKE in every sector except livestock (t -0.3) and energy (t 0.8), and on
  the log score in energy, grains and the pooled panel; in metals, livestock and softs the log-score difference to
  GJR-t is not significant. Student t tails are still a strong competitor for the density.

### Limitations

- Jumps are Bernoulli with a constant probability. Jump clustering (a time-varying intensity, as in Chan and Maheu's
  ARJI model) and jumps whose size does not scale with volatility are not modelled.
- The diffusion is normal. With Student t diffusion the mixture would compete with the tails for the same large moves;
  the identification of `pi` and `s` would be weaker.
- In three markets the jump probability reaches its bound and the jump component acts as a volatility regime, so the
  word "jump" is a model label, not a statement about price discontinuities. Daily closes cannot separate a true jump
  from a large diffusive day; intraday data would.
- Locked-limit days in grains, livestock and cotton spread one move over several days, which can look like a short
  burst of volatility; results without these markets are similar but not identical.
- The aftershock comparison uses the same profile statistic as part 1; it is a check on one feature
  of the data, not a full goodness-of-fit test.
- Generic first-month series with roll adjustment; roll days can create artificial moves. No trading strategy or
  costs are evaluated.

## Part 3. Self-exciting jump probability

### Model

Returns in percent. Each day is a draw from a two-component normal mixture whose scale is the GARCH diffusion
variance `h_t = h^c_t + h^j_t`:

```
r_t = mu + sqrt(h_t) (x_t - pi_t m)
x_t ~ N(0, 1)              with probability 1 - pi_t
x_t ~ N(m, 1 + s^2)        with probability pi_t        (jump)
```

The posterior probability that day `t` was a jump is

```
w_t = pi_t f_J(u_t) / [(1 - pi_t) f_D(u_t) + pi_t f_J(u_t)],   u_t = (r_t - mu) / sqrt(h_t) + pi_t m
```

with `f_D` and `f_J` the densities of the two components. It drives three recursions:

```
h^c_{t+1} = omega + beta h^c_t + (alpha + gamma 1{eps_t < 0}) (1 - w_t) eps_t^2
h^j_{t+1} =         rho  h^j_t + (a_J   + g_J   1{eps_t < 0})      w_t  eps_t^2
pi_{t+1}  = (1 - phi) pi_bar + (phi - kappa) pi_t + kappa w_t
```

The last line is the Bernoulli analogue of the ARJI recursion `lambda_t = lambda_0 + rho lambda_{t-1} + gamma xi_{t-1}`,
where `xi_{t-1} = E[n_{t-1} | I_{t-1}] - lambda_{t-1}` is the news about the number of jumps. With
`0 <= kappa <= phi < 1`, the jump probability is a weighted average of its long-run level, its last value and the
posterior jump probability, so it always stays in (0, 1). `phi` is the persistence of the jump probability, `kappa`
its reaction to a jump, and after a sure jump `pi` rises by `kappa (1 - pi_bar)` and decays at rate `phi`.
`kappa = 0` gives back the constant-probability model of part 2. Estimation uses `kappa = phi * share`
with `share` in [0, 1].

| model | parameters | description |
|---|---|---|
| `gjr_t` | 6 | GJR-GARCH(1,1) with Student t innovations |
| `jump_split` | 11 | constant jump probability, separate jump channel (part 2) |
| `arji_equal` | 10 | self-exciting jump probability, one variance channel |
| `arji_split` | 13 | self-exciting jump probability, separate jump channel |

Estimation is maximum likelihood (numba filter, L-BFGS-B). Every model starts from the fitted smaller model it nests,
so `arji_split` can never end below `jump_split`.

Under `kappa = 0` the persistence `phi` is not identified, so the likelihood ratio does not have the usual
chi-squared(2) limit (Davies 1987, Hansen 1996). The critical value is therefore taken from a parametric bootstrap:
each market's fitted `jump_split` model is simulated six times with its own sample length, both models are refitted
on the simulated data, and the 95% quantile of the 198 likelihood ratios is used. A 90% interval for that quantile
comes from resampling markets with their draws.

### Evaluation

1. **In sample**: parameters, likelihood ratios against the bootstrap null, BIC.
2. **Clustering of extreme days**: `P(an extreme day within the next 5 days | extreme day today) / P(extreme day)`,
   with extreme days defined as `|r_t| > k sigma_t` from an ex-ante EWMA volatility, `k = 3` and `4`. The same statistic
   is computed on 40 panels simulated from each fitted `gjr_t`, `jump_split` and `arji_split`, together with the
   aftershock profile of part 1.
3. **Out of sample**: walk-forward 1995-2026, expanding window, refits every 2 years. Scores are the predictive log
   density, QLIKE (on returns minus each model's own mean) and the log loss of the predicted probability of an extreme day, `P(|r_t| > 3 sigma_t)` with the
   same model-free EWMA threshold for all models, so every model forecasts the same event. Diebold-Mariano statistics
   compare each model with `arji_split` on daily sums across markets (Newey-West, 10 lags); positive values favour
   `arji_split`.

### Results



#### 1. In sample, jump probabilities are clearly time-varying

![Filtered jump probability and its response to a jump](results/arji/jump_intensity.png)

| | all 33 markets | no daily limits (21) |
|---|---|---|
| long-run jump probability `pi_bar` (median) | 0.144 | 0.123 |
| jump probability the day after a sure jump (median) | 0.28 | 0.23 |
| 99th percentile of the filtered `pi_t` (median market) | 0.38 | 0.34 |
| LR self-exciting vs constant (sum) | 956 | 415 |
| markets above the bootstrap 95% critical value (4.7, 90% interval 3.4-6.2) | 29 / 33 | 17 / 21 |
| markets above the upper end of that interval (6.2) | 25 / 33 | 13 / 21 |
| mean LR under the bootstrap null, summed over markets | 36 | 23 |
| log-likelihood gain of `arji_split` over GJR-t (sum) | 1253 | 600 |
| best BIC: `arji_split` / `jump_split` / GJR-t / other | 11 / 7 / 8 / 7 | 6 / 5 / 8 / 2 |

- The bootstrap null (198 draws, 6 per market) is tighter than chi-squared(2): its 95% quantile is 4.7 instead of 6.0,
  with a 90% interval of 3.4-6.2 from resampling markets, and the median simulated likelihood ratio is 0.04.
  Against it the constant jump probability is rejected in 29 of 33 markets. The exceptions are gold, iron ore,
  sugar No. 11 and robusta coffee; Brent, gasoline, ethanol and palladium lie inside the interval of the critical value.
- In the median market a jump almost doubles the jump probability the next day (from 0.14 to 0.28). Two kinds of
  dynamics appear. In 21 markets the half-life of the extra probability is below 30 days (median 5 days), which is
  short-lived self-excitation, for example WTI, Brent, corn, platinum and the wheats. In the other 12 markets `phi` is
  close to 1 and the probability moves slowly between calm and turbulent years (gasoil, ethanol, natural gas, silver,
  arabica and robusta coffee, cocoa, white sugar, soybean oil, cotton, lean hogs and feeder cattle). There the "self-excitation" is closer to a slowly changing jump
  regime.
- The separate variance channel remains strongly supported once the probability is dynamic (LR 1637 summed over
  markets), so the two extensions capture different things.

#### 2. Clustering improves, aftershocks stay right, but jumps still cluster more than any model

![Clustering of extreme days and aftershocks](results/arji/simulation_checks.png)

| all 33 markets | data | GJR-t | constant probability | self-exciting probability |
|---|---|---|---|---|
| clustering of 3-sigma days | 4.26 | 3.26 | 2.94 | 3.39 |
| clustering of 4-sigma days | 9.81 | 6.84 | 6.62 | 7.58 |
| aftershocks, days 1-20 after a 4-sigma drop | 0.086 | 0.133 | 0.089 | 0.085 |
| aftershocks, days 101-250 after a 4-sigma drop | 0.035 | 0.071 | 0.051 | 0.044 |
| aftershocks, days 1-20 after a 4-sigma rise | 0.098 | 0.150 | 0.111 | 0.111 |

- A 3-sigma day makes another 3-sigma day within a week 4.3 times more likely than usual. The constant-probability
  jump model clusters extreme days even less than GJR-t (2.94), because it moves part of the tail into jumps that
  arrive independently. The self-exciting probability restores and exceeds the GJR-t level (3.39), but no
  simulated panel of any model reaches the observed clustering of 3-sigma days in the pooled panel.
- The self-exciting model keeps the good aftershock fit of part 2 in the first 20 days and moves late
  aftershocks closer to the data (0.044 against 0.051; data 0.035).
- Livestock is an outlier (4-sigma clustering ratio 78 in the data): locked-limit days spread one move over several
  sessions. Without the limit markets the clustering ratios are 3.79 (data), 3.10 (GJR-t), 2.75 (constant) and 3.35
  (self-exciting).

#### 3. Out of sample the self-exciting probability does not help

Walk-forward 1995-2026, 222,731 market-days; extreme day = `|r_t| > 3 sigma_t` (observed rate 1.01%):

| model | log score | DM t | QLIKE | DM t | P(extreme) mean | log loss of P(extreme) | DM t |
|---|---|---|---|---|---|---|---|
| GJR-t | -6.45499 | 2.13 | -7.30989 | 4.51 | 1.07% | 0.05454 | -0.27 |
| jump, constant probability | **-6.45403** | -0.58 | -7.31291 | 1.48 | 1.14% | 0.05471 | 1.41 |
| jump, self-exciting, one channel | -6.45561 | 4.96 | -7.31163 | 2.93 | 1.16% | 0.05461 | 0.44 |
| jump, self-exciting, separate channel | -6.45418 | | **-7.31368** | | 1.14% | 0.05457 | |

| 20 days after a 4-sigma move (9,096 obs) | log score | QLIKE | P(extreme) mean | log loss of P(extreme) |
|---|---|---|---|---|
| GJR-t | -6.68202 | -6.80166 | 2.39% | 0.08833 |
| jump, constant probability | **-6.67482** | **-6.82795** | 1.96% | **0.08686** |
| jump, self-exciting, separate channel | -6.67838 | -6.82635 | 1.98% | 0.08815 |
| observed rate of extreme days | | | 1.88% | |

- The self-exciting model is not better than the constant-probability model: the log score is marginally worse
  (DM t = -0.58), QLIKE marginally better (t = 1.48), and the extreme-day forecast is no better (t = 1.41 in favour of
  the self-exciting model, not significant). In metals and in the markets without daily limits the constant model is
  significantly better on the log score (t = -3.5 and -2.4).
- Both separate-channel models still beat GJR-t on the log score and QLIKE, while the one-channel self-exciting model
  has the worst log score of all four. The separate variance channel is what carries the out-of-sample gain; the dynamic jump
  probability adds in-sample fit that does not survive refitting.
- Where self-excitation should matter most, in the 20 days after a large move, the constant-probability model is
  better calibrated (predicted 1.96% vs observed 1.88%) and has the lowest log loss. GJR-t overpredicts extreme days
  after large moves (2.39%), which is the aftershock overreaction of part 1 seen in a forecast.
- GJR-t has the lowest extreme-day log loss overall, although the difference to the self-exciting model is not
  significant (t = -0.27). Unconditional calibration matters here: the jump models overpredict the rate of extreme days
  by 12-15%, GJR-t by 6%.

In short: jump clustering in commodity futures is statistically clear in sample and helps reproduce the clustering of
extreme days, but with daily data it is too weak, too unstable across refits (in 12 markets the half-life of the extra
jump probability is below 30 days in some refits and above it in others) and too much absorbed by the variance channels to forecast better
than a constant jump probability. This matches Prokopczuk, Symeonidis and Wese Simen (2016), who find strong evidence
of jumps in energy futures but no forecasting gain from modelling them explicitly, and contrasts with the strong
in-sample support for time-varying intensities in Chan and Maheu (2002) and Christoffersen, Jacobs and Ornthanalai
(2012), which part 3 confirms in sample.

### Limitations

- Bernoulli jumps (at most one per day) with jump size scaled by volatility; ARJI models usually have Poisson counts
  and jump sizes in return units.
- The jump probability reacts to the posterior probability of a jump only. It does not react to diffusive variance
  (as in Christoffersen, Jacobs and Ornthanalai 2012) or to jumps in other markets (mutually exciting jumps as in
  Aït-Sahalia, Cacho-Diaz and Laeven 2015), which is where cross-commodity contagion would show up.
- In four markets (soybean oil, lean hogs, feeder cattle, cotton) the long-run jump probability reaches its bound of 0.5, so the "jump" component works as a second
  volatility regime. The slow-moving jump probabilities of twelve markets also behave more like regimes than like
  self-excitation.
- The bootstrap null uses six draws per market (198 in total) and assumes the null distribution is similar across
  markets; the interval of the critical value (3.6-6.2) shows how much that choice matters for borderline markets.
- Daily closes cannot separate a jump from a large diffusive day; intraday data, as in the realized-variance
  literature, would identify jumps much better.
- Locked-limit days inflate clustering in livestock, grains and cotton.
- Generic first-month series with roll adjustment. No trading strategy or costs are evaluated.

## References

- Omori F. (1894), Utsu T. (1961): aftershock decay laws.
- Ogata Y. (1988), Statistical models for earthquake occurrences and residual analysis for point processes, JASA 83.
- Lillo F., Mantegna R. N. (2003), Power-law relaxation in a complex system: Omori law after a financial market crash,
  Physical Review E 68.
- Weber P., Wang F., Vodenska-Chitkushev I., Havlin S., Stanley H. E. (2007), Relation between volatility
  correlations in financial markets and Omori processes occurring on all scales, Physical Review E 76, 016109.
- Petersen A. M., Wang F., Havlin S., Stanley H. E. (2010), Market dynamics immediately before and after financial
  shocks: quantifying the Omori, productivity, and Bath laws, Physical Review E 82, 036114.
- Ferro C., Segers J. (2003), Inference for clusters of extreme values, JRSS B 65.
- Baillie R., Bollerslev T., Mikkelsen H. O. (1996), Fractionally integrated GARCH, Journal of Econometrics 74.
- Glosten L., Jagannathan R., Runkle D. (1993), On the relation between the expected value and the volatility of the
  nominal excess return on stocks, Journal of Finance 48.
- Diebold F., Mariano R. (1995), Comparing predictive accuracy, JBES 13.
- Sepp A., TrendFollowingSystems (GitHub), source of the futures data.
- Chan W. H., Maheu J. M. (2002), Conditional jump dynamics in stock market returns, JBES 20.
- Maheu J. M., McCurdy T. H. (2004), News arrival, jump dynamics, and volatility components for individual stock
  returns, Journal of Finance 59.
- Andersen T., Bollerslev T., Diebold F. (2007), Roughing it up: including jump components in the measurement,
  modeling, and forecasting of return volatility, Review of Economics and Statistics 89.
- Engle R., Lee G. (1999), A long-run and short-run component model of stock return volatility.
- Patton A. (2011), Volatility forecast comparison using imperfect volatility proxies, Journal of Econometrics 160.
- Christoffersen P., Jacobs K., Ornthanalai C. (2012), Dynamic jump intensities and risk premiums: evidence from S&P500
  returns and options, Journal of Financial Economics 106(3), 447-472.
- Durham G., Geweke J., Ghosh P. (2015), A comment on Christoffersen, Jacobs, and Ornthanalai (2012), Journal of
  Financial Economics 115(1), 210-214.
- Aït-Sahalia Y., Cacho-Diaz J., Laeven R. (2015), Modeling financial contagion using mutually exciting jump
  processes, Journal of Financial Economics 117(3), 585-606.
- Fulop A., Li J., Yu J. (2015), Self-exciting jumps, learning, and asset pricing implications, Review of Financial
  Studies 28(3), 876-912.
- Filimonov V., Bicchetti D., Maystre N., Sornette D. (2014), Quantification of the high level of endogeneity and of
  structural regime shifts in commodity markets, Journal of International Money and Finance 42, 174-192.
- Lee Y.-H., Hu H.-N., Chiou J.-S. (2010), Jump dynamics with structural breaks for crude oil prices, Energy
  Economics 32(2), 343-350.
- Gronwald M. (2012), A characterization of oil price behavior: evidence from jump models, Energy Economics 34(5).
- Gonzato L., Sgarra C. (2021), Self-exciting jumps in the oil market: Bayesian estimation and dynamic hedging, Energy
  Economics.
- Prokopczuk M., Symeonidis L., Wese Simen C. (2016), Do jumps matter for volatility forecasting? Evidence from energy
  markets, Journal of Futures Markets 36(8), 758-792.
- Davies R. B. (1987), Hypothesis testing when a nuisance parameter is present only under the alternative,
  Biometrika 74(1), 33-43.
- Hansen B. E. (1996), Inference when a nuisance parameter is not identified under the null hypothesis, Econometrica
  64(2), 413-430.
- Diebold F., Mariano R. (1995), Comparing predictive accuracy, Journal of Business and Economic Statistics 13.

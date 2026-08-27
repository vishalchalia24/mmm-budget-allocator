# Marketing Mix Model with a budget allocator

A Bayesian MMM fitted on three years of weekly media spend, validated against ground truth,
with a constrained optimiser that reallocates budget across channels and reports how much of
that recommendation the data actually supports.

The data is synthetic and that is the point. I set the true adstock, saturation and ROAS for
each channel myself, so every estimate in here can be scored against a known answer. On real
spend data there is no such check — you fit a model, get a ROAS of 2.4, and have nothing to
hold it against.

## The question

Five channels, 156 weeks, one budget. Which channels are worth the money, where should the
next euro go, and how confident can anyone be about either answer?

## What the model got right, and wrong

| channel | true ROAS | estimated | 94% interval | covered |
|---|---|---|---|---|
| TV | 3.06 | 2.60 | 2.24 – 2.94 | no |
| OOH | 1.47 | 0.94 | 0.53 – 1.40 | no |
| print | 1.02 | 1.03 | 0.00 – 3.36 | yes |
| social | 1.45 | 1.79 | 0.45 – 3.09 | yes |
| search | 2.06 | 3.05 | 1.25 – 4.96 | yes |

Three of five covered. The two misses are the two channels the model is most confident about.

TV has the highest signal-to-noise ratio in the dataset and the tightest interval of any
channel — and the truth sits outside it. Precise and wrong is the worst failure mode there
is, because it looks identical to precise and right until someone hands you the answer key.

Print is the mirror image. Its point estimate lands 0.01 off the true value, which reads like
the model's best work until you notice the interval spans 0.00 to 3.36. That bullseye is
luck, and reporting the point estimates alone would have inverted the ranking of what this
model does and doesn't know.

## Does it forecast?

Trained on the first 125 weeks, tested on the remaining 31:

| | MAE | RMSE | MAPE |
|---|---|---|---|
| MMM | 8,215 | 9,403 | 2.8% |
| ridge, Robyn-style | 21,612 | 27,612 | 7.2% |
| naive (last-year mean) | 18,404 | 22,771 | 6.2% |

I injected Gaussian noise with sd 9,000 into the generator, so a model that knew every true
parameter would still average |error| of 9,000 × √(2/π) = 7,181. The MMM comes in 14% above
that floor. Being able to compute the floor at all is the reward for generating the data
rather than downloading it.

## Is the Bayesian machinery worth it?

Ridge regression on the same adstock and saturation transforms is much simpler to fit and
explain, so it deserved a real comparison rather than a strawman I could beat. It lost on
forecast error, but I don't think that's a fair verdict on the method — my version searches
400 random parameter combinations with one fixed penalty, where Robyn uses evolutionary
optimisation over a far larger space with constrained coefficients.

The ROAS comparison is the fair one, and there the gap is real: mean absolute error 0.47 for
the Bayesian model against 0.76 for ridge.

The clearest difference is a single number. Ridge returns a ROAS of **−0.06** for print — a
channel that supposedly destroys revenue when you advertise on it. No such thing exists, and
nothing in ordinary ridge prevents the answer, because it has no positivity constraint. The
Bayesian version says 1.03 with an interval from 0.00 to 3.36: less decisive, and honest
about being less decisive.

## The allocation

Fixed total budget, per-channel bounds at 50–150% of current spend, because no media team can
move a whole TV budget into search in one quarter.

| channel | current €/week | recommended | change |
|---|---|---|---|
| TV | 10,781 | 9,820 | −9% |
| OOH | 4,772 | 5,075 | +6% |
| print | 3,990 | 2,345 | −41% |
| social | 14,789 | 13,834 | −6% |
| search | 13,236 | 16,495 | +25% |

Predicted gain: 1.0% of revenue, roughly €80,600 a year at unchanged spend. That is not a
number a consultancy deck would lead with, and I'd rather report it than widen the bounds
until it looks impressive.

Rather than optimising the posterior mean and reporting one allocation, I re-ran the
optimisation independently on 300 posterior draws. Search comes back consistent — 90% of
draws want more of it. Print likewise, 90% wanting a cut. OOH is a coin flip at 49%, with the
draws spread across the entire allowed range, so the mean optimisation's "+6%" is an artefact
of averaging rather than a recommendation.

The most useful result isn't about reallocation at all. Marginal revenue per extra euro of
*total* budget falls from 1.17 at current spend to 0.87 at 115%. Break-even sits just above
where the business already is, so the answer to "should we increase the media budget" is no.
The gain here comes from moving money, not adding it.

## What didn't work

`HillSaturation` matches the data generator exactly — same functional form, same parameters.
It would not sample: 3,218 divergences out of 4,000 draws, with the `slope` and `kappa`
posteriors coming back identical to their priors. 156 weekly observations cannot identify
three parameters per channel. `LogisticSaturation` has two, is the wrong functional form, and
samples cleanly at 2 divergences. I kept the wrong one.

The intercept prior was centred at 0.4, copied from a tutorial whose data had different
proportions. Mean sales here sit at 0.789 of the maximum, so the prior fought the data:
r-hat 1.81, bulk ESS of 6, and media parameters distorting to compensate. One number.

My first spend generator gave TV, OOH and print a shared flight pattern. TV and OOH correlated
at 0.93, which makes their effects mathematically inseparable no matter how good the model is.
Splitting the schedules dropped every off-diagonal correlation below 0.4.

I also guessed wrong about why some channels are recoverable. My hypothesis was flighting —
channels that go dark should reveal their decay rate. The correlation came back at −0.20.
What predicts recovery quality is signal-to-noise: each channel's contribution variance
against the residual noise, correlating at −0.80 with interval width. Spend share predicts
nothing at all; social has the largest budget and the worst adstock estimate in the set.

## Repo

```
notebooks/
  01_adstock_saturation_intuition.ipynb   the two transformations, from scratch in numpy
  02_synthetic_data_generation.ipynb      the generator and its known answers
  03_model_fit_diagnostics.ipynb          priors, prior predictive, sampling, diagnostics
  04_validation_recovery_holdout.ipynb    recovery, forward holdout, ridge comparison
  05_budget_optimisation.ipynb            response curves, allocation, per-draw uncertainty
src/
  transforms.py    geometric adstock, Hill saturation
  response.py      steady-state response curves, SLSQP allocator over posterior draws
```

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

Run the notebooks in order. Notebook 02 writes the dataset, 03 writes the posterior as a
pickle, and 04 and 05 both read it. Sampling takes a few minutes on CPU via nutpie; nothing
else is slow. Both the dataset and the posterior are gitignored, so a clean clone regenerates
them.

One caveat if you rerun: the RNG is created once in notebook 02's first cell, so re-executing
the spend cell on its own advances it and silently produces a different dataset. Run 02
through 05 top to bottom in a single pass or the numbers in the prose will drift from the
outputs beneath them.

## Limitations

The response curves assume constant weekly spend. TV and OOH run in flights, and concentrating
a budget into bursts accumulates adstock differently than spreading it evenly, so the TV
recommendation is about the level rather than the schedule.

MMM recovers association between spend and sales conditional on the controls. It becomes
causal only under assumptions about unobserved confounders that no amount of sampling can
verify. Calibration against lift tests is the standard fix, and a geo holdout on OOH here
would collapse that interval and correct the error the model made.

The 50–150% bounds keep proposals near observed spend. Ask this model what happens at 5× TV
spend and it will answer confidently about a region where it has no data.

## Stack

Python 3.13, PyMC-Marketing 1.0, PyMC 6.0, nutpie, ArviZ, scikit-learn, scipy.

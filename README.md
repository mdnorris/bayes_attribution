# Bayesian Attribution Basics

A first look at Bayesian marketing attribution in PyMC3. It estimates how the cost of a marketing tactic relates to the sales lift it produces.

## Method

1. Load weekly marketing data, and turn the holiday and category columns into indicators.
2. Calculate sales lift as incremental sales divided by dollar sales.
3. Fit an ordinary linear regression as a baseline.
4. Fit the same relationship as a Bayesian model, with normal priors on the slope and intercept and a uniform prior on the noise.
5. Sample with Metropolis, and plot the traces and posterior distributions.

The model uses total tactic cost as its only predictor. The holiday and category columns are prepared but not used yet.

## Running it

The input data is not included. `bayes_intro_v1.py` reads a file named `attr_training.csv`.

## Status

This is an early learning project from 2021, and it needs a fix before the posterior plots will work. The script draws 10,000 samples per chain but discards the first 20,000 as burn-in, which leaves nothing to plot. Use a smaller burn-in, such as 2,000.

The broader follow-up work is in [attribution](https://github.com/mdnorris/attribution).

**Stack:** Python, PyMC3, ArviZ, scikit-learn, pandas

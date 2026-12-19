# vart-jax

A compact single-tree implementation of **VaRT: Variational Regression Trees** in JAX and NumPyro.

VaRT fits a truncated stochastic regression tree with relaxed Bernoulli split indicators and Gaussian split and leaf parameters using NumPyro SVI.

## Quick start

```bash
uv run python -m vart_jax.check_gpu
uv run pytest
uv run python main.py --depth 3 --steps 2000
# Equivalent installed script:
uv run vart-sim --depth 3 --steps 2000
```

Simulation outputs are written to:

- `data/vart_sim.duckdb`
- `reports/loss_trace.png`
- `reports/predictions_true_vs_estimated.png`

## Model sketch

For a truncation depth `d`, let `b = 2**d`. Internal nodes are indexed `1..b-1`; candidate leaf nodes are indexed `1..2b-1`, because any internal node may stop early and become a leaf. Split indicators are represented by a continuous Concrete/relaxed Bernoulli variable during SVI. Given split-rule vectors `beta`, candidate leaf linear parameters `theta`, and leaf scales, the likelihood is the normalized finite mixture

```text
p(y_n | x_n) = sum_i w_i(x_n, s, beta) Normal(y_n | x_n' theta_i, sigma_i),
```

where `w_i` combines structural leaf indicators with stochastic path probabilities.

## Likelihood evaluation

During fitting, each row starts with the log densities of the terminal leaves. At every level, VaRT combines the left and right child densities using the split rule, then mixes that result with the density for stopping at the parent. Each subtree contributes once. The root gives the log likelihood without constructing a separate path for each candidate leaf.

`fit_vart` compiles the optimizer updates with `jax.lax.scan`. Sampling and predictive moments still use the explicit NumPyro `MixtureSameFamily` representation.

Run the following command to compare the two likelihoods and their parameter gradients on the current JAX device.

```bash
uv run python benchmarks/likelihood.py --rows 8192 --depths 3 6 8
```

The benchmark reports median milliseconds per evaluation over nine blocks after compilation and warm-up. It excludes optimization and prediction. The explicit mixture can be faster for shallow trees.

## CLI style

The CLI is implemented with standard-library `argparse` in `src/vart_jax/main.py`. The repository root `main.py` delegates to that package entrypoint, so `uv run python main.py ...` and `uv run vart-sim ...` exercise the same code.

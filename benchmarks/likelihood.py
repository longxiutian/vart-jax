"""Time one compiled batch log likelihood and its parameter gradients."""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import jax
import numpy as np

from vart_jax.likelihood import leaf_mixture_distribution, mixture_log_likelihood
from vart_jax.tree import make_tree_arrays


def benchmark(depth: int, rows: int, repeats: int) -> None:
    tree = make_tree_arrays(depth)
    rng = np.random.default_rng(791 + depth)
    p = 9
    values = (
        rng.normal(size=(rows, p)),
        rng.normal(size=rows),
        rng.uniform(0.12, 0.9, tree.num_internal),
        rng.normal(0, 0.25, (tree.num_internal, p)),
        rng.normal(0, 0.3, (tree.num_candidates, p)),
        rng.uniform(0.4, 1.5, tree.num_candidates),
    )
    X, y, *params = jax.device_put(tuple(v.astype(np.float32) for v in values))

    def explicit(params, X, y):
        return leaf_mixture_distribution(X, *params, tree).log_prob(y).sum()

    def bottom_up(params, X, y):
        return mixture_log_likelihood(X, y, *params, tree).sum()

    args = (params, X, y)
    fns = [jax.jit(jax.value_and_grad(f)).lower(*args).compile() for f in (explicit, bottom_up)]
    for fn in fns:
        for _ in range(4):
            jax.block_until_ready(fn(*args))

    timings = [[], []]
    for _ in range(9):
        for index in rng.permutation(2):
            fn = fns[index]
            start = perf_counter()
            for _ in range(repeats):
                result = fn(*args)
            jax.block_until_ready(result)
            timings[index].append(1_000 * (perf_counter() - start) / repeats)

    before, after = map(median, timings)
    print(f"{depth:5d} {before:12.4f} {after:13.4f} {before / after:9.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", nargs="+", type=int, default=[3, 6, 8])
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=24)
    args = parser.parse_args()
    if min(args.rows, args.repeats, *args.depths) < 1:
        parser.error("rows, repeats and depths must be positive")
    print(f"JAX {jax.__version__} | {jax.devices()[0].device_kind} | {args.rows} rows")
    print("depth  explicit ms  bottom-up ms    speedup")
    for depth in args.depths:
        benchmark(depth, args.rows, args.repeats)

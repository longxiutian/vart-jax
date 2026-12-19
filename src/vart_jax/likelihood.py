from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.nn import log_sigmoid

from vart_jax.tree import VartTreeSpec, log_leaf_mixture_weights


def leaf_mixture_distribution(
    X: jnp.ndarray,
    split: jnp.ndarray,
    beta: jnp.ndarray,
    theta: jnp.ndarray,
    leaf_scale: jnp.ndarray,
    arrays: VartTreeSpec,
) -> dist.MixtureSameFamily:
    """Vectorized Normal mixture over VaRT candidate leaves."""

    log_weights = log_leaf_mixture_weights(X, split, beta, arrays)
    means = X @ theta.T
    mixing = dist.CategoricalLogits(logits=log_weights)
    components = dist.Normal(means, leaf_scale[None, :])
    return dist.MixtureSameFamily(mixing, components)


@jax.jit
def mixture_log_likelihood(
    X: jnp.ndarray,
    y: jnp.ndarray,
    split: jnp.ndarray,
    beta: jnp.ndarray,
    theta: jnp.ndarray,
    leaf_scale: jnp.ndarray,
    arrays: VartTreeSpec,
) -> jnp.ndarray:
    """Marginalize each subtree once, without gathering paths for every leaf."""
    split = jnp.clip(split, 1e-6, 1.0 - 1e-6)
    scores = X @ beta.T
    components = dist.Normal(X @ theta.T, leaf_scale)
    leaf = components.log_prob(jnp.expand_dims(y, -1))

    # Nodes are in breadth-first order. At the deepest level stopping is mandatory.
    subtree = leaf[..., arrays.num_internal :]
    for level in reversed(range(arrays.depth)):
        nodes = slice(2**level - 1, 2 ** (level + 1) - 1)
        logits = scores[..., nodes]
        branch = jnp.logaddexp(
            log_sigmoid(logits) + subtree[..., 0::2],
            log_sigmoid(-logits) + subtree[..., 1::2],
        )
        s = split[nodes]
        subtree = jnp.logaddexp(jnp.log1p(-s) + leaf[..., nodes], jnp.log(s) + branch)
    return subtree[..., 0]


class TreeMixture(dist.Distribution):
    """NumPyro observation site with fast scoring and the original mixture sampler."""

    support = dist.constraints.real
    pytree_data_fields = ("X", "split", "beta", "theta", "leaf_scale", "arrays")

    def __init__(self, X, split, beta, theta, leaf_scale, arrays):
        self.X = X
        self.split = split
        self.beta = beta
        self.theta = theta
        self.leaf_scale = leaf_scale
        self.arrays = arrays
        super().__init__(batch_shape=(X.shape[0],))

    def log_prob(self, value):
        return mixture_log_likelihood(
            self.X, value, self.split, self.beta, self.theta, self.leaf_scale, self.arrays
        )

    @property
    def _mixture(self):
        return leaf_mixture_distribution(
            self.X, self.split, self.beta, self.theta, self.leaf_scale, self.arrays
        )

    def sample(self, key, sample_shape=()):
        return self._mixture.sample(key, sample_shape)

    @property
    def mean(self):
        return self._mixture.mean

    @property
    def variance(self):
        return self._mixture.variance


@jax.jit
def mixture_moments(
    X: jnp.ndarray,
    split: jnp.ndarray,
    beta: jnp.ndarray,
    theta: jnp.ndarray,
    leaf_scale: jnp.ndarray,
    arrays: VartTreeSpec,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Mean and variance of the leaf-mixture predictive distribution."""

    mixture = leaf_mixture_distribution(X, split, beta, theta, leaf_scale, arrays)
    return mixture.mean, jnp.maximum(mixture.variance, 1e-8)

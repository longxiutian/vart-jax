import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro import handlers

from vart_jax.likelihood import leaf_mixture_distribution, mixture_log_likelihood
from vart_jax.model import vart_model
from vart_jax.tree import make_tree_arrays


def _toy_inputs():
    arrays = make_tree_arrays(2)
    X = jnp.array([[1.0, -0.5], [1.0, 0.5]])
    y = jnp.array([0.1, -0.2])
    split = jnp.full((arrays.num_internal,), 0.5)
    beta = jnp.zeros((arrays.num_internal, 2))
    theta = jnp.zeros((arrays.num_candidates, 2))
    leaf_scale = jnp.ones((arrays.num_candidates,))
    return arrays, X, y, split, beta, theta, leaf_scale


def test_leaf_mixture_distribution_uses_numpyro_mixture_same_family():
    arrays, X, _, split, beta, theta, leaf_scale = _toy_inputs()
    mixture = leaf_mixture_distribution(X, split, beta, theta, leaf_scale, arrays)
    assert isinstance(mixture, dist.MixtureSameFamily)
    assert mixture.batch_shape == (2,)
    assert mixture.component_distribution.batch_shape == (2, arrays.num_candidates)


def test_mixture_log_likelihood_is_finite():
    arrays, X, y, split, beta, theta, leaf_scale = _toy_inputs()
    ll = mixture_log_likelihood(X, y, split, beta, theta, leaf_scale, arrays)
    assert ll.shape == (2,)
    assert jnp.all(jnp.isfinite(ll))


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_bottom_up_matches_explicit_mixture_and_gradients(depth):
    arrays = make_tree_arrays(depth)
    rng = np.random.default_rng(13)
    X = jnp.asarray(rng.normal(size=(7, 3)))
    y = jnp.asarray(rng.normal(size=7))
    params = (
        jnp.asarray(rng.uniform(0.1, 0.9, arrays.num_internal)),
        jnp.asarray(rng.normal(size=(arrays.num_internal, 3))),
        jnp.asarray(rng.normal(size=(arrays.num_candidates, 3))),
        jnp.asarray(rng.uniform(0.3, 1.5, arrays.num_candidates)),
    )

    def score(params, explicit):
        if explicit:
            ll = leaf_mixture_distribution(X, *params, arrays).log_prob(y)
        else:
            ll = mixture_log_likelihood(X, y, *params, arrays)
        return ll.sum(), ll

    evaluate = jax.value_and_grad(score, has_aux=True)
    (_, expected), expected_grad = evaluate(params, True)
    (_, actual), actual_grad = evaluate(params, False)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
    for grad, reference in zip(actual_grad, expected_grad, strict=True):
        np.testing.assert_allclose(grad, reference, rtol=2e-5, atol=5e-6)


def test_clipped_splits_and_saturated_routes():
    arrays, X, y, _, _, theta, scale = _toy_inputs()
    split = jnp.array([1.0, 0.0, 1.0])
    beta = jnp.array([[0.0, 500.0], [0.0, -500.0], [500.0, 0.0]])
    theta = theta.at[:, 0].set(jnp.arange(arrays.num_candidates))
    args = split, beta, theta, scale, arrays
    actual = mixture_log_likelihood(X, y, *args)
    expected = leaf_mixture_distribution(X, *args).log_prob(y)
    assert jnp.all(jnp.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)


def test_model_observation_and_sampling_match_explicit_mixture():
    arrays, X, y, split, beta, theta, scale = _toy_inputs()
    values = dict(split=split, beta=beta, theta=theta.at[1, 0].set(2.0), leaf_scale=scale)
    model = handlers.substitute(vart_model, data=values)
    site = handlers.trace(model).get_trace(X, y, depth=2)["y"]
    assert site["is_observed"]
    np.testing.assert_array_equal(site["value"], y)
    expected = leaf_mixture_distribution(X, arrays=arrays, **values)
    actual = site["fn"]
    key = jax.random.PRNGKey(32)
    samples = expected.sample(key, (3,))
    np.testing.assert_array_equal(actual.sample(key, (3,)), samples)
    np.testing.assert_allclose(actual.log_prob(samples), expected.log_prob(samples), atol=1e-6)
    np.testing.assert_allclose(actual.mean, expected.mean)
    np.testing.assert_allclose(actual.variance, expected.variance)

import jax
import jax.numpy as jnp
import numpy as np
from jax import random
from numpyro.infer import SVI, Trace_ELBO
from numpyro.optim import Adam

from vart_jax.model import fit_vart, posterior_predictive, standardize_train_test, vart_guide, vart_model
from vart_jax.simulation import simulate_piecewise_regression


def test_svi_smoke_tiny_dataset():
    sim = simulate_piecewise_regression(random.PRNGKey(0), n_train=32, n_test=12, n_features=4, noise_scale=0.2)
    X_train, X_test, _, _ = standardize_train_test(sim.X_train, sim.X_test)
    fit = fit_vart(random.PRNGKey(1), X_train, sim.y_train, depth=2, steps=8, learning_rate=0.02, temperature=0.7)
    assert fit.losses.shape == (8,)
    assert jnp.all(jnp.isfinite(fit.losses))
    pred = posterior_predictive(random.PRNGKey(2), fit.params, X_test, depth=2, temperature=0.7, num_samples=5)
    assert pred["mean"].shape == (12,)
    assert pred["lower"].shape == (12,)
    assert pred["upper"].shape == (12,)
    assert jnp.all(jnp.isfinite(pred["mean"]))


def test_compiled_fit_preserves_updates_and_progress(capsys):
    X = jnp.array([[1.0, -0.5], [1.0, 0.5], [1.0, 1.0]])
    y = jnp.array([0.1, -0.2, 0.3])
    key = random.PRNGKey(37)
    config = dict(depth=1, temperature=0.7)
    fit = fit_vart(key, X, y, **config, steps=3, learning_rate=0.02, progress_every=2)
    jax.block_until_ready(fit.losses)
    jax.effects_barrier()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("step     2 | loss ")

    svi = SVI(vart_model, vart_guide, Adam(0.02), Trace_ELBO(num_particles=1))
    state = svi.init(key, X, y, **config)
    losses = []
    for _ in range(3):
        state, loss = svi.update(state, X, y, **config)
        losses.append(loss)
    np.testing.assert_allclose(fit.losses, losses, rtol=1e-5, atol=1e-5)
    for name, value in svi.get_params(state).items():
        np.testing.assert_allclose(fit.params[name], value, rtol=1e-5, atol=1e-5)

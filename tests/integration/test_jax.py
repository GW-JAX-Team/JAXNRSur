"""jit / vmap / grad, exercised on every surrogate."""

import jax
import jax.numpy as jnp
import pytest

from tests.helpers.params import (
    MODELS,
    PHI,
    THETA,
    TIME,
    aligned,
    canonical,
    slow_for,
)

# Measured: jit, eager and batched calls agree to 1e-13 for NRSur7dq4 and to 2e-8
# for NRHybSur3dq8, whose spline solve over 150,000 knots carries round-off.
CONSISTENCY_RTOL = {"NRHybSur3dq8": 1e-6, "NRSur7dq4": 1e-10}
# Measured with step 1e-4: grad and finite difference agree to 1e-8 for NRSur7dq4 and
# to 1e-4 for NRHybSur3dq8, whose forward pass carries 1e-11 noise.
FD_RTOL = {"NRHybSur3dq8": 1e-3, "NRSur7dq4": 1e-6}


def _peak(hp, hc):
    return jnp.max(jnp.abs(hp - 1j * hc))


# An eager NRSur7dq4 call dispatches its dynamics scans op by op (about 35 s).
@pytest.mark.parametrize("name", slow_for(MODELS, {"NRSur7dq4"}))
def test_jit_matches_eager(name, compiled_model):
    waveform, model = compiled_model(name)
    params = canonical(name)
    hp, hc = model(TIME, params, THETA, PHI)
    hp_jit, hc_jit = waveform(TIME, params, THETA, PHI, 0.0)
    scale = _peak(hp, hc)
    assert jnp.max(jnp.abs(hp - hp_jit)) < CONSISTENCY_RTOL[name] * scale
    assert jnp.max(jnp.abs(hc - hc_jit)) < CONSISTENCY_RTOL[name] * scale


@pytest.mark.parametrize("name", MODELS)
def test_vmap_matches_single_calls(name, compiled_model):
    """A batch of different parameters gives each sample's own waveform."""
    waveform, _ = compiled_model(name)
    batch = jnp.stack(
        [canonical(name), aligned(name, 1.0, 0.1, 0.1), aligned(name, 1.5, 0.6, -0.6)]
    )
    hp_batch, hc_batch = jax.jit(
        jax.vmap(lambda p: waveform(TIME, p, THETA, PHI, 0.0))
    )(batch)
    assert hp_batch.shape == (3, TIME.size)
    for i, params in enumerate(batch):
        hp, hc = waveform(TIME, params, THETA, PHI, 0.0)
        scale = _peak(hp, hc)
        assert jnp.max(jnp.abs(hp_batch[i] - hp)) < CONSISTENCY_RTOL[name] * scale
        assert jnp.max(jnp.abs(hc_batch[i] - hc)) < CONSISTENCY_RTOL[name] * scale


@pytest.mark.parametrize("name", MODELS)
def test_grad_matches_finite_difference(name, compiled_loss):
    loss, grad = compiled_loss(name)
    params = canonical(name)
    g = grad(params)
    h = 1e-4
    for i in range(params.size):
        step = jnp.zeros(params.size).at[i].set(h)
        fd = (loss(params + step) - loss(params - step)) / (2 * h)
        assert jnp.isclose(g[i], fd, rtol=FD_RTOL[name], atol=1e-8 * jnp.abs(g).max())


@pytest.mark.parametrize("name", MODELS)
def test_grad_wrt_time_is_finite(name, compiled_model):
    waveform, _ = compiled_model(name)
    params = canonical(name)

    def loss(time):
        hp, hc = waveform(time, params, THETA, PHI, 0.0)
        return jnp.sum(hp**2 + hc**2)

    g = jax.grad(loss)(TIME)
    assert g.shape == TIME.shape
    assert jnp.all(jnp.isfinite(g))
    assert jnp.any(g != 0)


@pytest.mark.parametrize("name", MODELS)
def test_grad_wrt_angles_is_finite(name, compiled_model):
    waveform, _ = compiled_model(name)
    params = canonical(name)

    def loss(angles):
        hp, hc = waveform(TIME, params, angles[0], angles[1], 0.0)
        return jnp.sum(hp**2 + hc**2)

    g = jax.grad(loss)(jnp.array([THETA, PHI]))
    assert jnp.all(jnp.isfinite(g))

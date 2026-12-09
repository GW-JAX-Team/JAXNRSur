"""Edges of the parameter space: equal mass, the largest trained and extrapolated
mass ratios, extremal and zero spins, face-on and edge-on, frequency cutoffs.

Each case must give a finite, non-zero waveform and a finite gradient.
"""

import jax.numpy as jnp
import pytest

from tests.helpers.params import MODELS, PHI, Q_MAX, THETA, TIME, aligned

# Beyond the training range; both surrogates extrapolate without a warning.
Q_EXTRAPOLATED = {"NRHybSur3dq8": 10.0, "NRSur7dq4": 6.0}

ZERO_SPIN_BUG = pytest.mark.xfail(
    strict=True,
    reason="NRSur7dq4 divides by the spin norm, so an exactly zero spin gives NaN",
)


def _cases():
    cases = []
    for name in MODELS:
        q_max = Q_MAX[name]
        bug = ZERO_SPIN_BUG if name == "NRSur7dq4" else ()
        cases += [
            pytest.param(
                name,
                aligned(name, 1.0, 0.0, 0.0),
                id=f"{name}-q1-nonspinning",
                marks=bug,
            ),
            pytest.param(
                name,
                aligned(name, 2.0, 0.5, 0.0),
                id=f"{name}-one-zero-spin",
                marks=bug,
            ),
            pytest.param(
                name, aligned(name, 1.0, 0.5, 0.5), id=f"{name}-q1-equal-spins"
            ),
            pytest.param(
                name, aligned(name, q_max, 0.8, 0.8), id=f"{name}-qmax-spins-up"
            ),
            pytest.param(
                name, aligned(name, q_max, -0.8, -0.8), id=f"{name}-qmax-spins-down"
            ),
            pytest.param(
                name, aligned(name, 2.0, 0.99, -0.99), id=f"{name}-near-extremal"
            ),
            pytest.param(
                name,
                aligned(name, Q_EXTRAPOLATED[name], 0.5, 0.5),
                id=f"{name}-q-extrapolated",
            ),
        ]
    precessing = {
        "in-plane": [2.0, 0.8, 0.0, 0.0, 0.0, 0.8, 0.0],
        "qmax-precessing": [4.0, 0.5, 0.5, 0.1, -0.4, 0.3, -0.1],
        "anti-aligned-tilt": [1.0, 0.1, 0.0, -0.8, 0.0, -0.1, 0.8],
    }
    cases += [
        pytest.param("NRSur7dq4", jnp.array(p), id=f"NRSur7dq4-{label}")
        for label, p in precessing.items()
    ]
    return cases


@pytest.mark.parametrize("name, params", _cases())
def test_finite_waveform_and_gradient(name, params, compiled_model, compiled_loss):
    waveform, _ = compiled_model(name)
    hp, hc = waveform(TIME, params, THETA, PHI, 0.0)
    assert jnp.all(jnp.isfinite(hp)) and jnp.all(jnp.isfinite(hc))
    assert jnp.max(jnp.abs(hp)) > 0.01
    _, grad = compiled_loss(name)
    assert jnp.all(jnp.isfinite(grad(params)))


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("theta", [0.0, jnp.pi / 2, jnp.pi])
def test_inclination_edges(name, theta, compiled_model):
    """Face-on, edge-on and face-away views give a finite, non-zero waveform."""
    waveform, _ = compiled_model(name)
    hp, hc = waveform(TIME, aligned(name, 2.0, 0.3, -0.3), theta, PHI, 0.0)
    assert jnp.all(jnp.isfinite(hp)) and jnp.all(jnp.isfinite(hc))
    assert jnp.max(jnp.abs(hp)) > 0.01


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            "NRHybSur3dq8",
            marks=pytest.mark.xfail(
                strict=True,
                reason="NRHybSur3dq8 orbital frequency has the wrong sign, "
                "so any omega_lower > 0 zeroes the whole waveform",
            ),
        ),
        "NRSur7dq4",
    ],
)
def test_omega_lower_zeroes_only_the_early_inspiral(name, compiled_model):
    waveform, _ = compiled_model(name)
    params = aligned(name, 1.5, 0.3, -0.2)
    hp, _ = waveform(TIME, params, THETA, PHI, 0.0)
    # The orbital frequency rises from about 0.025 at t = -1000 M to 0.2 at the peak.
    hp_cut, _ = waveform(TIME, params, THETA, PHI, 0.04)
    zeroed = hp_cut == 0.0
    n_zero = int(jnp.sum(zeroed))
    assert 0 < n_zero < TIME.size - 10
    # The cut is a single leading block; the rest is the uncut waveform.
    assert jnp.all(zeroed[:n_zero])
    assert jnp.array_equal(hp_cut[n_zero:], hp[n_zero:])


@pytest.mark.xfail(
    strict=True,
    reason="argmax of an all-false mask is 0, so a cutoff above the band keeps everything",
)
@pytest.mark.parametrize("name", MODELS)
def test_omega_lower_above_band_zeroes_everything(name, compiled_model):
    waveform, _ = compiled_model(name)
    hp, hc = waveform(TIME, aligned(name, 1.5, 0.3, -0.2), THETA, PHI, 10.0)
    assert jnp.all(hp == 0.0) and jnp.all(hc == 0.0)

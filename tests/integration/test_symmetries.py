"""Symmetries of non-precessing binaries that every surrogate must respect.

The surrogates fit each mode separately, so a symmetry holds only to the fit
accuracy; tolerances are relative to the peak strain and about 5x the measured error.
"""

import jax.numpy as jnp
import pytest

from tests.helpers.params import MODELS, PHI, THETA, TIME, aligned

# Measured: 2e-16 for NRHybSur3dq8 (h_{l,-m} is built from h_{lm}), 4e-3 for NRSur7dq4.
EQUATORIAL_RTOL = {"NRHybSur3dq8": 1e-12, "NRSur7dq4": 2e-2}
# Measured: phi + pi 4e-4 for NRHybSur3dq8.
EQUAL_MASS_RTOL = {"NRHybSur3dq8": 5e-3, "NRSur7dq4": 5e-3}


def _max_diff(a, b, scale):
    return float(jnp.max(jnp.abs(a - b)) / scale)


@pytest.mark.parametrize("name", MODELS)
def test_equatorial_reflection(name, compiled_model):
    """Aligned spins: hp(pi - theta) = hp(theta) and hc(pi - theta) = -hc(theta)."""
    waveform, _ = compiled_model(name)
    params = aligned(name, 2.0, 0.5, -0.3)
    hp, hc = waveform(TIME, params, THETA, PHI, 0.0)
    hp_r, hc_r = waveform(TIME, params, jnp.pi - THETA, PHI, 0.0)
    scale = jnp.max(jnp.abs(hp))
    assert _max_diff(hp_r, hp, scale) < EQUATORIAL_RTOL[name]
    assert _max_diff(hc_r, -hc, scale) < EQUATORIAL_RTOL[name]


@pytest.mark.parametrize("name", MODELS)
def test_equal_mass_equal_spins_has_no_odd_m_modes(name, compiled_model):
    """q = 1 with equal spins is symmetric under a rotation by pi: h(phi + pi) = h(phi)."""
    waveform, _ = compiled_model(name)
    params = aligned(name, 1.0, 0.4, 0.4)
    hp, hc = waveform(TIME, params, THETA, PHI, 0.0)
    hp_r, hc_r = waveform(TIME, params, THETA, PHI + jnp.pi, 0.0)
    scale = jnp.max(jnp.abs(hp))
    assert _max_diff(hp_r, hp, scale) < EQUAL_MASS_RTOL[name]
    assert _max_diff(hc_r, hc, scale) < EQUAL_MASS_RTOL[name]


# NRSur7dq4's fits break this symmetry by 7e-2 (gwsurrogate: 5e-2); NRHybSur3dq8
# keeps it to 1e-3 (gwsurrogate: 9e-4).
@pytest.mark.parametrize("name", ["NRHybSur3dq8"])
def test_equal_mass_exchange(name, compiled_model):
    """At q = 1, swapping the two spins is the same binary rotated by pi."""
    waveform, _ = compiled_model(name)
    hp, hc = waveform(TIME, aligned(name, 1.0, 0.6, -0.2), THETA, PHI, 0.0)
    hp_x, hc_x = waveform(TIME, aligned(name, 1.0, -0.2, 0.6), THETA, PHI + jnp.pi, 0.0)
    scale = jnp.max(jnp.abs(hp))
    assert _max_diff(hp_x, hp, scale) < EQUAL_MASS_RTOL[name]
    assert _max_diff(hc_x, hc, scale) < EQUAL_MASS_RTOL[name]

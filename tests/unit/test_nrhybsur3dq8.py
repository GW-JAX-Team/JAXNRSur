"""Unit tests for NRHybSur3dq8: parameter map, T3 phase, mode bookkeeping and assembly."""

import jax
import jax.numpy as jnp
import pytest

from jaxnrsur.NRHybSur3dq8 import NRHybSur3dq8Model, _map_params, get_T3_phase
from tests.helpers.params import N_TIME, PHI, TIME, aligned

NAME = "NRHybSur3dq8"


def _jit(model):
    return jax.jit(
        lambda time, params, theta: model.get_waveform_geometric(
            time, params, theta, PHI
        )
    )


@pytest.mark.parametrize("q", [1.0, 3.0, 8.0])
def test_map_params(q):
    """chiHat equals the common spin when both spins are equal, for any q."""
    log_q, chi_hat, chi_a = _map_params(jnp.array([q, 0.4, 0.4])).tolist()
    assert log_q == pytest.approx(float(jnp.log(q)), abs=1e-15)
    assert chi_hat == pytest.approx(0.4, abs=1e-15)
    assert chi_a == 0.0
    chi_a = float(_map_params(jnp.array([q, 0.7, -0.1]))[2])
    assert chi_a == pytest.approx(0.4, abs=1e-15)


@pytest.mark.parametrize("q, t_ref", [(1.0, 1000.0), (5.0, 1000.0), (2.0, 500.0)])
def test_T3_phase_vanishes_at_calibration_time(q, t_ref):
    phase = get_T3_phase(q, jnp.array([-1000.0]), t_ref=t_ref)
    assert float(phase[0]) == pytest.approx(0.0, abs=1e-12)


def test_mode_bookkeeping(compiled_model):
    """h_{l,-m} = (-1)^l conj(h_{lm}) for m > 0; m = 0 modes have no negative partner."""
    _, model = compiled_model(NAME)
    assert model.n_modes == 11
    assert model.mode_22_index == 0
    modes = [mode["mode"] for mode in model.mode_no22]
    assert (2, 2) not in modes
    assert model.m_mode.tolist() == [m for _, m in modes]
    expected = [(-1) ** ell if m > 0 else 0 for ell, m in modes]
    assert model.negative_mode_prefactor.tolist() == expected
    assert len(model.harmonics) == len(model.negative_harmonics) == 10


@pytest.mark.parametrize("mode, empty", [((2, 0), "imag"), ((3, 0), "real")])
def test_m0_mode_has_one_empty_component(mode, empty, compiled_model):
    _, model = compiled_model(NAME)
    data = next(d for d in model.mode_no22 if d["mode"] == mode)
    real, imag = model.get_real_imag(data, _map_params(aligned(NAME, 2.0, 0.3, 0.1)))
    zero, nonzero = (imag, real) if empty == "imag" else (real, imag)
    assert jnp.all(zero == 0.0)
    assert jnp.max(jnp.abs(nonzero)) > 0.0


@pytest.mark.parametrize("theta", [0.0, jnp.pi])
def test_face_on_only_m2_modes_contribute(theta, compiled_model):
    """At theta = 0 only m = 2 harmonics are non-zero, at theta = pi only m = -2."""
    waveform, _ = compiled_model(NAME)
    subset = _jit(NRHybSur3dq8Model(modelist=[(2, 2), (3, 2), (4, 2)]))
    params = aligned(NAME, 3.0, 0.5, -0.4)
    hp, hc = waveform(TIME, params, theta, PHI, 0.0)
    hp_sub, hc_sub = subset(TIME, params, theta)
    scale = jnp.max(jnp.abs(hp))
    assert jnp.max(jnp.abs(hp_sub - hp)) < 1e-12 * scale
    assert jnp.max(jnp.abs(hc_sub - hc)) < 1e-12 * scale


def test_modelist_order_does_not_matter():
    params = aligned(NAME, 3.0, 0.5, -0.4)
    hp, _ = _jit(NRHybSur3dq8Model(modelist=[(2, 2), (2, 1)]))(TIME, params, 1.0)
    hp_swapped, _ = _jit(NRHybSur3dq8Model(modelist=[(2, 1), (2, 2)]))(
        TIME, params, 1.0
    )
    assert jnp.allclose(hp_swapped, hp, rtol=0.0, atol=1e-12)


def test_modelist_with_only_22():
    """At theta = 0 the (2,1) mode does not contribute."""
    params = aligned(NAME, 3.0, 0.5, -0.4)
    hp, _ = _jit(NRHybSur3dq8Model(modelist=[(2, 2), (2, 1)]))(TIME, params, 0.0)
    hp_22, _ = _jit(NRHybSur3dq8Model(modelist=[(2, 2)]))(TIME, params, 0.0)
    assert jnp.allclose(hp_22, hp, rtol=0.0, atol=1e-12)


def test_modelist_without_22():
    """Leaving out (2,2) removes only its own term from the waveform."""
    params = aligned(NAME, 3.0, 0.5, -0.4)
    model = NRHybSur3dq8Model(modelist=[(2, 1), (3, 3)])
    assert model.n_modes == 2
    hp, hc = _jit(model)(TIME, params, 1.0)
    hp_all, hc_all = _jit(NRHybSur3dq8Model(modelist=[(2, 2), (2, 1), (3, 3)]))(
        TIME, params, 1.0
    )
    hp_22, hc_22 = _jit(NRHybSur3dq8Model(modelist=[(2, 2)]))(TIME, params, 1.0)
    scale = jnp.max(jnp.abs(hp_all))
    assert jnp.max(jnp.abs(hp - (hp_all - hp_22))) < 1e-12 * scale
    assert jnp.max(jnp.abs(hc - (hc_all - hc_22))) < 1e-12 * scale
    assert jnp.max(jnp.abs(hp)) > 1e-3 * scale


def test_grid_past_peak_does_not_change_the_waveform(compiled_model):
    waveform, _ = compiled_model(NAME)
    params = aligned(NAME, 1.5, 0.3, -0.2)
    time_a = jnp.linspace(-1000.0, 50.0, N_TIME)
    time_b = time_a.at[-1].set(100.0)
    hp_a, _ = waveform(time_a, params, 1.0, PHI, 0.0)
    hp_b, _ = waveform(time_b, params, 1.0, PHI, 0.0)
    scale = jnp.max(jnp.abs(hp_a))
    assert jnp.max(jnp.abs(hp_a[:-1] - hp_b[:-1])) < 1e-8 * scale

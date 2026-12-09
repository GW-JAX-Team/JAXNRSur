"""Output contract of every surrogate: shape and dtype, the time domain it covers,
the merger time convention, and the SI scaling of the JAXNRSur wrapper.
"""

import jax
import jax.numpy as jnp
import pytest

from jaxnrsur import C_SI, MPC_SI, RSUN_SI, JAXNRSur
from tests.helpers.params import MODELS, N_TIME, PHI, THETA, TIME, aligned, canonical


@pytest.mark.parametrize("name", MODELS)
def test_output_shape_and_dtype(name, compiled_model):
    waveform, _ = compiled_model(name)
    hp, hc = waveform(TIME, canonical(name), THETA, PHI, 0.0)
    for h in (hp, hc):
        assert h.shape == TIME.shape
        assert h.dtype == jnp.float64
        assert jnp.all(jnp.isfinite(h))


@pytest.mark.parametrize("name", MODELS)
def test_zero_outside_surrogate_domain(name, compiled_model):
    waveform, model = compiled_model(name)
    t_start, t_end = model.data.sur_time[0], model.data.sur_time[-1]
    time = jnp.linspace(-5000.0, t_end + 100.0, N_TIME)
    hp, hc = waveform(time, canonical(name), THETA, PHI, 0.0)
    outside = (time < t_start) | (time > t_end)
    assert jnp.any(time > t_end)
    assert jnp.all(hp[outside] == 0.0) and jnp.all(hc[outside] == 0.0)
    assert jnp.all(jnp.abs(hp[~outside]) + jnp.abs(hc[~outside]) > 0.0)


@pytest.mark.parametrize("name", MODELS)
def test_peak_at_time_zero(name, compiled_model):
    """Both surrogates put the peak of the summed mode amplitude at t = 0 M."""
    waveform, _ = compiled_model(name)
    time = jnp.linspace(-100.0, 100.0, N_TIME)
    hp, hc = waveform(time, aligned(name, 2.0, 0.3, -0.3), 0.0, PHI, 0.0)
    t_peak = time[jnp.argmax(jnp.abs(hp - 1j * hc))]
    assert jnp.abs(t_peak) <= 3.0


@pytest.mark.parametrize("name", MODELS)
def test_wrapper_si_scaling(name, compiled_model):
    """``get_waveform_td`` is the geometric waveform times M/d at t/M."""
    waveform, model = compiled_model(name)
    mtot, dist_mpc = 60.0, 400.0
    time_s = jnp.linspace(-0.2, 0.0, N_TIME)
    wrapper = JAXNRSur(model, alpha_window=0.0)
    params = jnp.concatenate([jnp.array([mtot, dist_mpc, THETA, PHI]), canonical(name)])
    hp, hc = jax.jit(wrapper.get_waveform_td)(time_s, params)
    time_m = time_s * C_SI / RSUN_SI / mtot
    hp_geo, hc_geo = waveform(time_m, canonical(name), THETA, PHI, 0.0)
    scale = mtot * RSUN_SI / (dist_mpc * MPC_SI)
    assert 1e-22 < jnp.max(jnp.abs(hp)) < 1e-19
    assert jnp.allclose(hp, scale * hp_geo, rtol=1e-12, atol=0.0)
    assert jnp.allclose(hc, scale * hc_geo, rtol=1e-12, atol=0.0)

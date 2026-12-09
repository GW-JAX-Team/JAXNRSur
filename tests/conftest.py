"""Shared fixtures: one instance of each surrogate per session and its jitted waveform.

Loading a surrogate reads its data file (downloaded from Zenodo on first use),
so every test that needs a model goes through these caches.
"""

from functools import cache

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from jaxnrsur.NRHybSur3dq8 import NRHybSur3dq8Model
from jaxnrsur.NRSur7dq4 import NRSur7dq4Model
from tests.helpers.params import PHI, THETA, TIME

_MODEL_CLASSES = {"NRHybSur3dq8": NRHybSur3dq8Model, "NRSur7dq4": NRSur7dq4Model}


@cache
def _model(name: str):
    return _MODEL_CLASSES[name]()


@cache
def _jit_waveform(name: str):
    model = _model(name)
    # jax.jit traces Python floats, so new angles or cutoffs do not recompile.
    return jax.jit(
        lambda time, params, theta, phi, omega_lower: model.get_waveform_geometric(
            time, params, theta, phi, omega_lower
        )
    )


@cache
def _jit_loss(name: str):
    waveform = _jit_waveform(name)

    def loss(params):
        hp, hc = waveform(TIME, params, THETA, PHI, 0.0)
        return jnp.sum(hp**2 + hc**2)

    return jax.jit(loss), jax.jit(jax.grad(loss))


@pytest.fixture(scope="session")
def compiled_model():
    """``compiled_model(name) -> (waveform, model)``.

    ``waveform(time, params, theta, phi, omega_lower)`` is the jitted
    ``model.get_waveform_geometric``.
    """

    def _get(name: str):
        return _jit_waveform(name), _model(name)

    return _get


@pytest.fixture(scope="session")
def compiled_loss():
    """``compiled_loss(name) -> (loss, grad)``: jitted sum of hp^2 + hc^2 on ``TIME`` and its gradient."""
    return _jit_loss

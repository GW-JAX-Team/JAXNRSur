"""Parameter vectors and time grids shared by the surrogate tests.

Both surrogates take geometric time and a parameter vector:
NRHybSur3dq8 ``[q, chi1z, chi2z]``, NRSur7dq4 ``[q, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z]``.
"""

import jax.numpy as jnp
import pytest

MODELS = ("NRHybSur3dq8", "NRSur7dq4")

# Largest mass ratio in each surrogate's training set.
Q_MAX = {"NRHybSur3dq8": 8.0, "NRSur7dq4": 4.0}

# Every test that compiles a waveform uses this many samples, so each model compiles once.
N_TIME = 201
# Ends at the peak, t = 0 M.
TIME = jnp.linspace(-1000.0, 0.0, N_TIME)
THETA = 1.0
PHI = 0.3


def aligned(name: str, q: float, chi1z: float, chi2z: float) -> jnp.ndarray:
    """Parameter vector for spins along the orbital angular momentum."""
    if name == "NRHybSur3dq8":
        return jnp.array([q, chi1z, chi2z])
    return jnp.array([q, 0.0, 0.0, chi1z, 0.0, 0.0, chi2z])


def canonical(name: str) -> jnp.ndarray:
    """A generic point inside the training range; precessing for NRSur7dq4."""
    if name == "NRHybSur3dq8":
        return jnp.array([3.0, 0.5, -0.4])
    return jnp.array([2.0, 0.3, 0.2, 0.4, -0.1, 0.3, 0.2])


def slow_for(names, slow_names):
    """``names`` as pytest parameters, with those in ``slow_names`` marked ``slow``."""
    return [
        pytest.param(name, marks=pytest.mark.slow) if name in slow_names else name
        for name in names
    ]

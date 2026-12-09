"""Unit tests for NRSur7dq4 parameter maps, rotations, dynamics and modes."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxnrsur.NRSur7dq4 import NRSur7dq4Model
from tests.helpers.params import PHI, THETA, aligned, canonical

NAME = "NRSur7dq4"


@pytest.fixture(scope="module")
def model(compiled_model):
    _, model = compiled_model(NAME)
    return model


@pytest.fixture(scope="module")
def inertial_permode(model):
    waveform = eqx.filter_jit(
        lambda p, phi, op: model.get_waveform_inertial_permode(
            p, theta=THETA, phi=phi, init_orb_phase=op
        )
    )
    return waveform.lower(canonical(NAME), jnp.asarray(PHI), jnp.asarray(0.0)).compile()


def test_multiply_quats_matches_hamilton_product():
    rng = np.random.default_rng(42)
    left, right = rng.normal(size=(2, 5, 4))
    left_scalar, left_vector = left[:, 0], left[:, 1:]
    right_scalar, right_vector = right[:, 0], right[:, 1:]
    scalar = left_scalar * right_scalar - np.sum(left_vector * right_vector, axis=1)
    vector = (
        left_scalar[:, None] * right_vector
        + right_scalar[:, None] * left_vector
        + np.cross(left_vector, right_vector)
    )
    expected = np.column_stack((scalar, vector))

    product = NRSur7dq4Model.multiply_quats(jnp.asarray(left), jnp.asarray(right))
    np.testing.assert_allclose(product, expected.T, rtol=0.0, atol=1e-14)
    expected_norm = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    np.testing.assert_allclose(
        np.linalg.norm(product, axis=0), expected_norm, rtol=0.0, atol=1e-14
    )


def test_multiply_quats_identity_and_basis():
    identity, i, j, k = jnp.eye(4)[:, None, :]
    multiply = NRSur7dq4Model.multiply_quats
    quats = jnp.array([[0.5, 0.1, -0.2, 0.3], [0.2, -0.3, 0.5, -0.1]])
    identities = jnp.broadcast_to(identity, quats.shape)
    np.testing.assert_array_equal(multiply(identities, quats), quats.T)
    np.testing.assert_array_equal(multiply(quats, identities), quats.T)
    np.testing.assert_array_equal(multiply(i, j), k.T)


@pytest.mark.parametrize("q", [1.0, 2.0, 4.0])
def test_fit_params_spin_components(model, q):
    c = 0.4
    coorb = np.array([q, 0.3, 0.2, c, -0.1, 0.3, c])
    fit = np.asarray(model._get_fit_params(jnp.asarray(coorb)))
    np.testing.assert_allclose(fit[3], c, rtol=0.0, atol=1e-15)
    assert fit[6] == 0.0
    np.testing.assert_array_equal(fit[[1, 2, 4, 5]], coorb[[1, 2, 4, 5]])

    coorb[6] = -0.2
    fit = model._get_fit_params(jnp.asarray(coorb))
    assert float(fit[6]) == (coorb[3] - coorb[6]) / 2


def test_fit_params_mass_ratio_range(model):
    coorb = jnp.tile(canonical(NAME), (100, 1))
    coorb = coorb.at[:, 0].set(jnp.linspace(1.0, 4.0, coorb.shape[0]))
    q_fit = np.asarray(jax.vmap(model._get_fit_params)(coorb)[:, 0])
    assert np.all((-1.0 <= q_fit) & (q_fit <= 1.0)), (q_fit.min(), q_fit.max())
    np.testing.assert_allclose(q_fit[[0, -1]], [-1.0, 1.0], rtol=0.0, atol=0.02)


@pytest.mark.parametrize("phase", [0.0, PHI])
def test_coorb_params_rotate_spins(model, phase):
    q, *spins = np.asarray(canonical(NAME))
    spins = np.reshape(spins, (2, 3))
    omega = jnp.array([1.0, 0.0, 0.0, 0.0, phase, *spins.ravel()])
    coorb = np.asarray(model._get_coorb_params(jnp.asarray(q), omega))
    assert coorb[0] == q
    rotated = coorb[1:].reshape(2, 3)
    if phase == 0.0:
        np.testing.assert_array_equal(rotated, spins)
    else:
        cos, sin = np.cos(-phase), np.sin(-phase)
        rotation = np.array([[cos, -sin], [sin, cos]])
        np.testing.assert_allclose(
            rotated[:, :2], spins[:, :2] @ rotation.T, rtol=0.0, atol=1e-15
        )
        np.testing.assert_array_equal(rotated[:, 2], spins[:, 2])
        np.testing.assert_allclose(
            np.linalg.norm(rotated, axis=1),
            np.linalg.norm(spins, axis=1),
            rtol=0.0,
            atol=1e-15,
        )


def test_normalize_omega_preserves_phase_and_spin_directions(model):
    omega = np.random.default_rng(42).normal(size=11)
    norm_a, norm_b = 0.4, 0.7
    normalized = np.asarray(model.normalize_Omega(jnp.asarray(omega), norm_a, norm_b))
    np.testing.assert_allclose(
        np.linalg.norm(normalized[:4]), 1.0, rtol=0.0, atol=1e-15
    )
    assert normalized[4] == omega[4]
    spins = omega[5:].reshape(2, 3)
    normalized_spins = normalized[5:].reshape(2, 3)
    spin_norms = np.linalg.norm(normalized_spins, axis=1)
    np.testing.assert_allclose(spin_norms, [norm_a, norm_b], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        normalized_spins / spin_norms[:, None],
        spins / np.linalg.norm(spins, axis=1, keepdims=True),
        rtol=0.0,
        atol=1e-15,
    )


def test_dynamics_preserve_norms_and_increase_orbital_phase(inertial_permode):
    params = canonical(NAME)
    _, omega_interp = inertial_permode(params, jnp.asarray(PHI), jnp.asarray(0.0))
    omega = np.asarray(omega_interp)
    for columns, expected_norm in (
        (slice(0, 4), 1.0),
        (slice(5, 8), np.linalg.norm(params[1:4])),
        (slice(8, 11), np.linalg.norm(params[4:7])),
    ):
        np.testing.assert_allclose(
            np.linalg.norm(omega[:, columns], axis=1),
            expected_norm,
            rtol=0.0,
            atol=1e-12,
        )
    phase_steps = np.diff(omega[:, 4])
    assert np.all(phase_steps > 0.0), phase_steps.min()


def test_initial_orbital_phase_equals_observer_rotation(inertial_permode):
    params = aligned(NAME, 2.0, 0.4, 0.2)
    delta = 0.4
    phase_modes, _ = inertial_permode(params, jnp.asarray(PHI), jnp.asarray(delta))
    observer_modes, _ = inertial_permode(
        params, jnp.asarray(PHI + delta), jnp.asarray(0.0)
    )
    phase_wave = np.asarray(phase_modes).sum(axis=1)
    observer_wave = np.asarray(observer_modes).sum(axis=1)
    peak = np.max(np.abs(observer_wave))
    assert peak > 0.0
    relative_error = np.max(np.abs(phase_wave - observer_wave)) / peak
    assert relative_error < 1e-10


def test_wigner_d_identity_and_unitarity(model):
    modes = [
        model.modelist_dict_extended[index] for index in range(model.n_modes_extended)
    ]
    assert set(modes) == {(ell, m) for ell in (2, 3, 4) for m in range(-ell, ell + 1)}
    assert len(modes) == len(set(modes))
    degrees = np.array([ell for ell, _ in modes])

    identity = jnp.array([[1.0, 0.0, 0.0, 0.0]])
    rng = np.random.default_rng(42)
    quats = rng.normal(size=(5, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    phases = jnp.asarray(rng.uniform(-np.pi, np.pi, size=5))
    unit_quats = jnp.asarray(quats)
    # One mode per degree and sign of m keeps the eager calls few.
    checked = [(2, 2), (2, -1), (3, 0), (3, 3), (4, -4), (4, 1)]
    for mode in checked:
        index = modes.index(mode)
        coeffs = model.wigner_d_coefficients(identity, jnp.zeros(1), mode)
        expected = np.zeros((1, len(modes)))
        expected[0, index] = 1.0
        np.testing.assert_array_equal(coeffs, expected, err_msg=f"{mode=}")

        coeffs = np.asarray(model.wigner_d_coefficients(unit_quats, phases, mode))
        assert coeffs.shape == (5, len(modes))
        same_degree = degrees == mode[0]
        np.testing.assert_array_equal(coeffs[:, ~same_degree], 0.0, err_msg=f"{mode=}")
        np.testing.assert_allclose(
            np.sum(np.abs(coeffs[:, same_degree]) ** 2, axis=1),
            1.0,
            rtol=0.0,
            atol=1e-10,
            err_msg=f"{mode=}",
        )


def test_mode_bookkeeping(model):
    assert model.n_modes == 12
    assert model.n_modes_extended == 21
    assert model.max_lm == (4, 4)
    extended = set(model.modelist_dict_extended.values())
    assert {(ell, -m) for ell, m in model.modelist_dict.values() if m > 0} <= extended


def test_m0_mode_has_no_antisymmetric_part(model):
    assert model.modelist_dict[0] == (2, 0)
    coorb = aligned(NAME, 2.0, 0.3, 0.1)
    lambdas = jax.vmap(model._get_fit_params)(
        jnp.tile(coorb, (model.data.sur_time.size, 1))
    )
    h_lm_plus, h_lm_minus = model.get_coorb_hlm(lambdas, 0)
    np.testing.assert_array_equal(h_lm_minus, 0.0)
    assert np.max(np.abs(h_lm_plus)) > 0.0


@pytest.mark.xfail(
    strict=True,
    reason="normalize_Omega divides by the spin norm, so a zero spin gives NaN",
)
def test_normalize_omega_zero_spin_is_finite(model):
    omega = jnp.array([1.0, 0.0, 0.0, 0.0, PHI, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4])
    normalized = np.asarray(model.normalize_Omega(omega, 0.0, 0.4))
    assert np.all(np.isfinite(normalized)), normalized
    np.testing.assert_array_equal(normalized[5:8], 0.0)

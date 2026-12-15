"""Unit tests for the EIM node predictors, against NumPy hand computations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxnrsur.EIMPredictor import (
    EIMpredictor,
    GaussianProcessRegressor,
    LinearRegressor,
)
from jaxnrsur.Kernels import RBF, ConstantKernel, ProductKernel, SumKernel, WhiteKernel


@pytest.fixture
def gpr_params():
    return {
        "DICT_kernel_": {"name": b"RBF", "length_scale": 0.8},
        "X_train_": np.array([[-0.5, 0.2], [0.0, -0.3], [0.6, 0.9], [1.0, -0.4]]),
        "_y_train_mean": -0.4,
        "_y_train_std": 1.7,
        "alpha_": np.array([0.3, -0.7, 0.4, 0.9]),
        "L_": np.eye(4),
    }


@pytest.fixture
def eim_params(gpr_params):
    return {
        "DICT_GPR_params": gpr_params,
        "data_mean": 0.6,
        "data_std": 2.3,
        "DICT_lin_reg_params": None,
    }


@pytest.fixture
def x():
    return np.array([[0.2, 0.4]])


def _rbf_covariance(x, x_train, length_scale):
    squared_distances = np.sum((x[:, None, :] - x_train) ** 2, axis=-1)
    return np.exp(-squared_distances / (2 * length_scale**2))


def _rbf_mean(x, gpr_params):
    kernel = _rbf_covariance(
        x, gpr_params["X_train_"], gpr_params["DICT_kernel_"]["length_scale"]
    )
    return (
        gpr_params["_y_train_std"] * (kernel @ gpr_params["alpha_"])
        + gpr_params["_y_train_mean"]
    )


def test_gpr_predict_mean_rbf(gpr_params):
    x = np.array([[0.2, 0.4], [0.8, -0.1]])
    model = GaussianProcessRegressor(gpr_params)

    np.testing.assert_allclose(
        model.predict_mean(jnp.asarray(x)), _rbf_mean(x, gpr_params), rtol=1e-12
    )


def test_gpr_compose_kernel(gpr_params, x):
    rbf_params = gpr_params["DICT_kernel_"]
    constant = 1.8
    gpr_params["DICT_kernel_"] = {
        "name": b"Sum",
        "DICT_k1": {
            "name": b"Product",
            "DICT_k1": {"name": b"ConstantKernel", "constant_value": constant},
            "DICT_k2": rbf_params,
        },
        "DICT_k2": {"name": b"WhiteKernel", "noise_level": 0.2},
    }
    model = GaussianProcessRegressor(gpr_params)
    kernel = model.kernel
    assert isinstance(kernel, SumKernel)
    assert isinstance(kernel.k1, ProductKernel)
    assert isinstance(kernel.k1.k1, ConstantKernel)
    assert isinstance(kernel.k1.k2, RBF)
    assert isinstance(kernel.k2, WhiteKernel)

    covariance = constant * _rbf_covariance(
        x, gpr_params["X_train_"], rbf_params["length_scale"]
    )
    expected = (
        gpr_params["_y_train_std"] * (covariance @ gpr_params["alpha_"])
        + gpr_params["_y_train_mean"]
    )
    np.testing.assert_allclose(model.predict_mean(jnp.asarray(x)), expected, rtol=1e-12)


def test_gpr_rejects_unknown_kernel(gpr_params):
    gpr_params["DICT_kernel_"] = {"name": b"Unknown"}

    with pytest.raises(NotImplementedError):
        GaussianProcessRegressor(gpr_params)


def test_linear_regressor(x):
    coefficients = np.array([1.2, -0.7])
    intercept = 0.3
    model = LinearRegressor({"coef_": coefficients, "intercept_": intercept})
    expected = coefficients @ x[0] + intercept

    np.testing.assert_allclose(model(jnp.asarray(x[0])), expected, rtol=1e-12)


@pytest.mark.parametrize("with_linear", [False, True])
def test_eim_predict(eim_params, gpr_params, x, with_linear):
    expected = (
        eim_params["data_std"] * _rbf_mean(x, gpr_params) + eim_params["data_mean"]
    )
    if with_linear:
        coefficients = np.array([1.2, -0.7])
        intercept = 0.3
        eim_params["DICT_lin_reg_params"] = {
            "coef_": coefficients,
            "intercept_": intercept,
        }
        expected += x @ coefficients + intercept

    predictor = EIMpredictor(eim_params)
    x_jax = jnp.asarray(x)
    prediction = predictor.predict(x_jax)
    np.testing.assert_allclose(prediction, expected, rtol=1e-12)
    np.testing.assert_array_equal(predictor(x_jax), prediction)


def test_eim_defaults_missing_training_std_to_one(eim_params, gpr_params, x):
    del gpr_params["_y_train_std"]
    covariance = _rbf_covariance(
        x, gpr_params["X_train_"], gpr_params["DICT_kernel_"]["length_scale"]
    )
    gpr_mean = covariance @ gpr_params["alpha_"] + gpr_params["_y_train_mean"]
    expected = eim_params["data_std"] * gpr_mean + eim_params["data_mean"]

    predictor = EIMpredictor(eim_params)
    np.testing.assert_allclose(predictor(jnp.asarray(x)), expected, rtol=1e-12)


def test_eim_does_not_modify_its_input(eim_params, gpr_params):
    del gpr_params["_y_train_std"]
    EIMpredictor(eim_params)
    assert "_y_train_std" not in gpr_params


def test_eim_undo_normalization(eim_params):
    predictor = EIMpredictor(eim_params)
    normed = np.array([-1.0, 0.5, 2.0])
    error = np.array([0.1, 0.2, 0.3])
    std, mean = eim_params["data_std"], eim_params["data_mean"]
    expected = normed * std + mean

    values, errors = predictor.undo_normalization(
        jnp.asarray(normed), jnp.asarray(error)
    )
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    np.testing.assert_allclose(errors, error * std, rtol=1e-12)

    values, errors = predictor.undo_normalization(jnp.asarray(normed), None)
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    assert errors is None


def test_eim_jit_matches_eager(eim_params, gpr_params, x):
    predictor = EIMpredictor(eim_params)
    x_jax = jnp.asarray(x)
    expected = (
        eim_params["data_std"] * _rbf_mean(x, gpr_params) + eim_params["data_mean"]
    )
    eager = predictor(x_jax)

    np.testing.assert_allclose(eager, expected, rtol=1e-12)
    np.testing.assert_allclose(
        jax.jit(lambda point: predictor(point))(x_jax), eager, rtol=1e-12
    )


def test_eim_gradient_matches_analytic_rbf_derivative(eim_params, gpr_params, x):
    predictor = EIMpredictor(eim_params)
    x_train = gpr_params["X_train_"]
    length_scale = gpr_params["DICT_kernel_"]["length_scale"]
    covariance = _rbf_covariance(x, x_train, length_scale)[0]
    kernel_gradient = covariance[:, None] * (x_train - x[0]) / length_scale**2
    expected = (
        eim_params["data_std"]
        * gpr_params["_y_train_std"]
        * (gpr_params["alpha_"] @ kernel_gradient)
    )

    actual = jax.grad(lambda point: predictor(point[None, :])[0])(jnp.asarray(x[0]))
    np.testing.assert_allclose(actual, expected, rtol=1e-10)

##############################################################################
# Spin-weighted spherical harmonics
#
# This is a JAX adaptation of the `harmonics.py` from gwsurrogate.
# The original code can be found in:
# https://bitbucket.org/chadgalley/gwtools/src/master/gwtools/harmonics.py
#
# The recusion logic is based on the algorithm described in
# Prezeau & Reinecke, "ALGORITHM FOR THE EVALUATION OF REDUCED WIGNER MATRICES", 2010
##############################################################################
import equinox as eqx
import jax.numpy as jnp
from jax.lax import integer_pow
from jaxtyping import Array, Complex, Float

from jaxnrsur.typing import FloatLike


def fac(n: int) -> int:
    """Compute the factorial of a non-negative integer n.

    Args:
        n (int): The integer for which to compute the factorial.

    Returns:
        int: The factorial of n.
    """
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


def half_integer_pow(x: FloatLike, n: int) -> FloatLike:
    """Compute x raised to the power of n/2.

    Args:
        x (float): The base value.
        n (int): The exponent, which is halved.

    Returns:
        Float[Array, " 1"]: The result of x^(n/2).
    """
    if n % 2 == 0:
        return integer_pow(x, n // 2)

    return integer_pow(jnp.sqrt(x), n)


def Cslm(s: int, l_mode: int, m_mode: int) -> Float[Array, " 1"]:
    """Compute the recursion coefficient for spin-weighted spherical harmonics.

    This coefficient (Cslm) comes from Eq.8 of Prezeau & Reinecke.

    Essentially, it is the inverse of the coefficient preceeding the d^(l-1)_mm' and d^(l+1)_mm' terms
    in the recursion relation for the Wigner's small d matrices.

    One small difference is that instead of having l^2 (2l + 1)^2 in the numerator, we have:
        l^2 (4l^2 - 1) = l^2 (2l - 1)(2l + 1)
    this accounts for the √(2l + 1) factor in the relation of the sλlm and d^l_ms:
        sλlm = √[(2l + 1)/(4π)] d^l_-ms
    (see for example, Eq.36 in the paper.)

    Ultimately, if we rewrite Eq. 8 as:
        (...) d^l = [ B(l) d^(l-1) + B(l+1) d^(l+1) ] / (2l + 1)
    then in terms of the sλlm, we have:
        (...) sλlm = { B(l) / √[(2l - 1)(2l + 1)] sλ(l-1)m
                        + B(l+1) / √[(2l + 1)(2l + 3)] sλ(l+1)m }
    hence, we define
        1 / Cslm = B(l) / √[(2l - 1)(2l + 1)]
                 = √[(l^2 - m^2)(l^2 - s^2) / (l^2 (4l^2 - 1))]

    Args:
        s (int): Spin weight.
        l_mode (int): Spherical harmonic degree.
        m_mode (int): Spherical harmonic order.

    Returns:
        Float[Array, " 1"]: The computed coefficient.
    """
    l_sq = l_mode * l_mode
    return jnp.sqrt(
        l_sq * (4.0 * l_sq - 1.0) / ((l_sq - m_mode * m_mode) * (l_sq - s * s))
    )


def s_lambda_lm(
    s_mode: int, l_mode: int, m_mode: int, theta: Float[Array, " 1"]
) -> Float[Array, " 1"]:
    """Recursively compute the spin-weighted spherical harmonics.

    λ(l+1)m = (...) Cslm * λlm - (Cslm / Cs(l-1)m) λ(l-1)m

    In the code, we use the following notation:
        Pm = λmm  (the lowest l-order, also the λ(l-1)m term)
        Pm1 = λ(m+1)m  (the current l-order, also the λlm term)
        Pn = λ(l+1)m  (the next l-order)

    As the seed, Pm takes the following form:

    Pm = √[(2m+1)/(4π)] * (-1)^m cos(θ/2)^(m+s) sin(θ/2)^(m-s) √[(2m)!/((m+s)! (m-s)!)]
       = (-0.5)^m √[(1+x)^(m+s) (1-x)^(m-s)] √[(2m+1)!/(4π (m+s)! (m-s)!)]

    Note that the first sqrt term is the normalisation and relation between sλlm and
    the Wigner's small d matrices.

    Then the desired sλlm is obtained by recusing from sλmm up to the desired l-mode.

    See also:
        * Eq.(8) in Prezeau & Reinecke, "Algorithm for the evaluation of Reduced Wigner Matrices", 2010
          https://arxiv.org/abs/1002.1050
        * Eq.(11) in Reinecke & Seljebotn, "Libsharp -- spherical harmonic transforms revisited", 2013
          https://arxiv.org/abs/1303.4945

    Args:
        s_mode (int): Spin weight.
        l_mode (int): Spherical harmonic degree.
        m_mode (int): Spherical harmonic order.
        theta (Float[Array, " 1"]): Cosine of the polar angle (cos(theta)).

    Returns:
        Float[Array, " 1"]: The value of the spin-weighted spherical harmonic.
    """
    # The leading coefficient of the seed
    Pm: Float[Array, " 1"] = integer_pow(-0.5, m_mode) * jnp.sqrt(
        fac(2 * m_mode + 1)
        / (4.0 * jnp.pi * fac(m_mode + s_mode) * fac(m_mode - s_mode))
    )
    # The following improves numerical stability at large m
    # Naively computing (1 ± x)^m would result in two very large and small numbers.
    k: int = m_mode - abs(s_mode)
    base = 1 - theta if s_mode >= 0 else 1 + theta
    if k > 0:
        Pm = Pm * half_integer_pow(1 - theta * theta, k)
    Pm *= integer_pow(base, abs(s_mode))

    if l_mode == m_mode:
        return Pm
    Pm1 = (theta + s_mode / (m_mode + 1)) * Cslm(s_mode, m_mode + 1, m_mode) * Pm
    if l_mode == m_mode + 1:
        return Pm1
    else:
        Pn = jnp.array(0.0)
        for n in range(m_mode + 2, l_mode + 1):
            Pn = Cslm(s_mode, n, m_mode) * (
                Pm1 * (theta + s_mode * m_mode / (n * (n - 1.0)))
                - Pm / Cslm(s_mode, n - 1, m_mode)
            )
            Pm = Pm1
            Pm1 = Pn
        return Pn


class SpinWeightedSphericalHarmonics(eqx.Module):
    """Class for evaluating spin-weighted spherical harmonics.

    Attributes:
        Pm_coeff (float): Coefficient for normalization and phase.
        s_mode (int): Spin weight.
        l_mode (int): Spherical harmonic degree.
        m_mode (int): Spherical harmonic order (absolute value).
        mm_mode (int): Original m value (can be negative).
    """

    Pm_coeff: float
    s_mode: int
    l_mode: int
    m_mode: int
    mm_mode: int

    def __init__(self, s_mode: int, l_mode: int, m_mode: int) -> None:
        """Initialize the spin-weighted spherical harmonics object.

        Args:
            s_mode (int): Spin weight.
            l_mode (int): Spherical harmonic degree.
            m_mode (int): Spherical harmonic order.
        """
        Pm = 1.0

        ell = l_mode
        m = m_mode
        s = s_mode

        if ell < 0:
            raise ValueError("l must be non-negative")
        if abs(m) > ell or ell < abs(s):
            raise ValueError("l must be greater than or equal to |s| and |m|")

        if abs(m_mode) < abs(s_mode):
            s = m_mode
            m = s_mode
            if (m + s) % 2:
                Pm = -Pm

        if m < 0:
            s = -s
            m = -m
            if (m + s) % 2:
                Pm = -Pm

        self.Pm_coeff = Pm
        self.s_mode = s
        self.l_mode = ell
        self.m_mode = m
        self.mm_mode = m_mode

    def __call__(self, theta: FloatLike, phi: FloatLike) -> Complex[Array, " 1"]:
        """Evaluate the spin-weighted spherical harmonic at given angles.

        The spin-weighted spherical harmonic is defined as:

            sYlm(θ, φ) = (sign) * sλlm(cos(θ)) * exp(i mφ)

        and we evaluate sλlm(cos(θ)) recursively using the algorithm described in Prezeau & Reinecke, 2010.

        Args:
            theta (float): Polar angle (in radians).
            phi (float): Azimuthal angle (in radians).

        Returns:
            Float[Array, " 1"]: The value of the spin-weighted spherical harmonic at (theta, phi).
        """
        result = s_lambda_lm(self.s_mode, self.l_mode, self.m_mode, jnp.cos(theta))
        return self.Pm_coeff * result * jnp.exp(1j * self.mm_mode * phi)

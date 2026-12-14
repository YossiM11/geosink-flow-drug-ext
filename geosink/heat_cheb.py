# I removed the theoretical components of this file, and kept only
# the functions that my implementation of the heat chebyshev equation needs.
# I also deleted the other cases for tau in expm_multiply, where tau can be
# either a list  or a numpy array, because I am only implementing singular
# values of tau in my version (when training the AE)

import numpy as np
from scipy.special import ive  # Bessel function

## Geosinkhorn Flow's method to compute diffusion

def compute_chebychev_coeff_all(phi, tau, K):
    """Compute the K+1 Chebychev coefficients for our functions."""
    return 2 * ive(np.arange(0, K + 1), -tau * phi)


def expm_multiply(L, X, phi, coeff, tau, K=None):
    """Approximate exp(-tau * L) @ X with a K-th order Chebyshev polynomial.

    L: graph Laplacian (sparse), X: signals to diffuse (here the identity matrix),
    phi: largest eigenvalue of L / 2, coeff: from compute_chebychev_coeff_all.
    """

    # Confirm tau is a single value
    if not isinstance(tau, (float, int)):
        raise TypeError(f"expm_multiply: tau must be a single number, got {type(tau)}")
    # Initialize the accumulator with only the first coeff*polynomial
    T0 = X
    Y = 0.5 * coeff[0] * T0
    # Add the second coeff*polynomial to the accumulator
    T1 = (1 / phi) * L @ X - T0
    Y = Y + coeff[1] * T1
    # Recursively add the next coeff*polynomial
    for j in range(2, K + 1):
        T2 = (2 / phi) * L @ T1 - 2 * T1 - T0
        Y = Y + coeff[j] * T2
        T0 = T1
        T1 = T2
    return Y

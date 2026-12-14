# -----------------------------------------------------------------------------
# Trimmed from reference/geosink-drug-ot/src/heatgeo_dist.py (lab code, a694614).
# Changes (drug-ext): kept only the path the AE uses: an alpha-decay kNN graph
# (graphtools) + Chebyshev heat kernel -> heat-geodesic distances. Removed the
# plain kNN graph option, the cheb_pygsp / lowrank / exact / euler heat methods,
# HeatFilter as a separate class (folded into fit/compute_distance), and
# compute_heat_kernel. The math of the kept path is unchanged.
# -----------------------------------------------------------------------------
import graphtools as gt
import numpy as np
from scipy.sparse.linalg import eigsh

from geosink.heat_cheb import compute_chebychev_coeff_all, expm_multiply


class HeatGeoDist:
    """Heat-geodesic distances between the points of one batch.

    1. Build an alpha-decay kNN graph on the points (graphtools).
    2. Diffuse heat for time `tau` with a Chebyshev approximation of exp(-tau * L).
    3. Distance d_ij = sqrt(-4 * tau * log(heat_ij)) (LitAE.step takes the sqrt).
    """

    def __init__(self, knn, tau, order, n_pca=None, method="cheb", alpha=5.0):
        if method != "cheb":
            raise ValueError("Only method='cheb' is kept in this trimmed version.")
        self.knn = knn
        self.tau = tau
        self.order = order          # Chebyshev polynomial order (K)
        self.n_pca = n_pca
        self.alpha = alpha          # kernel decay of the alpha-decay graph

    def fit(self, x):
        """Build the graph and precompute the Chebyshev coefficients."""
        self.graph = gt.Graph(x, knn=self.knn, decay=self.alpha, anisotropy=0,
                              n_pca=self.n_pca, use_pygsp=True, random_state=42)
        self.phi = eigsh(self.graph.L, k=1, return_eigenvectors=False)[0] / 2  # largest eigenvalue / 2
        self.coeff = compute_chebychev_coeff_all(self.phi, self.tau, self.order)

    def compute_distance(self, x):
        self.fit(x)
        # Diffuse from every point at once: column i of `heat` is heat started at point i.
        heat = expm_multiply(self.graph.L, np.eye(x.shape[0]), self.phi, self.coeff,
                             tau=self.tau, K=self.order)
        heat[heat < 1e-7] = 1e-7
        heat = 0.5 * (heat + heat.T)
        return -4 * self.tau * np.log(heat)

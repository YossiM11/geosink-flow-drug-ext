# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/src/heatgeo_dist.py (lab code, a694614).
# Changes (drug-ext): imports renamed `src.` -> `geosink.`; otherwise verbatim.
# -----------------------------------------------------------------------------
# from geosink.heat_euler import HeatEuler # TODO: (GH) removed due to error installing scikit-sparse
from typing import Union

import graphtools as gt
import numpy as np
import pygsp
import scipy
from scipy.sparse.linalg import eigsh

from geosink.heat_cheb import compute_chebychev_coeff_all, expm_multiply


def get_knn_graph(x, knn=5, **kwargs):
    return pygsp.graphs.NNGraph(x, k=knn)


def get_alpha_decay_graph(x, knn=5, decay=5.0, anisotropy=0, n_pca=None, **kwargs):
    return gt.Graph(
        x,
        knn=knn,
        decay=decay,
        anisotropy=anisotropy,
        n_pca=n_pca,
        use_pygsp=True,
        random_state=42,
    )


class HeatFilter:
    """Wrapper for the approximation of the heat kernel.

    Arguments
    ---------
    graph:
    t: diffusion time.
    order: number of steps or order of the polynomial approximation.
    method: 'euler', 'cheb_pygsp', 'cheb'.


    Returns
    -------
    Callable that takes as input a vector b and returns its diffusion.
    """

    _valid_methods = ["cheb_pygsp", "cheb", "lowrank", "exact"]

    def __init__(self, graph, tau, order, method="cheb"):
        self.graph = graph
        self.tau = tau
        self.order = order
        self.method = method

        # if isinstance(tau, (list,int)):

        if method not in self._valid_methods:
            raise ValueError("method must be one of {}".format(self._valid_methods))

        # if method == "euler":
        #     if isinstance(self.tau,list):
        #         self.tau = np.array(self.tau)
        #     if isinstance(self.tau,Union[int,float]):
        #         self.tau = np.array([self.tau])
        #     if len(self.tau)==1:
        #         self._filter = [HeatEuler(graph.L, self.tau[0], order)]
        #     else:
        #         self._filter = [HeatEuler(graph.L, self.tau[i], order) for i in range(len(self.tau))]

        elif method == "cheb_pygsp":
            graph.estimate_lmax()
            self._filter = pygsp.filters.Heat(graph, tau)

        elif method == "cheb":
            self.phi = eigsh(self.graph.L, k=1, return_eigenvectors=False)[0] / 2
            self.coeff = compute_chebychev_coeff_all(self.phi, self.tau, self.order)

        elif method == "lowrank":
            N = graph.L.shape[0]
            eval, evec = scipy.sparse.linalg.eigsh(self.graph.L, k=order, which="SM")
            self._filter = evec @ np.diag(np.exp(-self.tau * eval)) @ evec.T

        elif method == "exact":
            eval, evec = scipy.linalg.eigh(graph.L.toarray())
            self._filter = evec @ np.diag(np.exp(-self.tau * eval)) @ evec.T

    def __call__(self, b):
        if self.method == "euler":
            N = b.shape[0]
            diff = np.zeros((N, N, len(self.tau)))
            for i in range(N):
                for i_f, f in enumerate(self._filter):
                    diff[i, :, i_f] = f(b[i, :])
            return diff

        elif self.method == "cheb_pygsp":
            return self._filter.filter(b, order=self.order)

        elif self.method == "cheb":
            diff = expm_multiply(
                self.graph.L, b, self.phi, self.coeff, tau=self.tau, K=self.order
            )
            diff = np.stack(diff)
            if diff.ndim == 3:  # shape n_tau x n x n
                return diff.transpose(2, 1, 0)  # shape n x n x n_tau
            else:
                return diff

        elif self.method == "lowrank":
            return self._filter @ b

        elif self.method == "exact":
            return self._filter @ b


class HeatGeoDist:
    def __init__(
        self,
        knn,
        tau,
        order,
        n_pca=None,
        graph_type="alpha_decay",
        method="cheb",
        alpha=5.0,
    ):
        self.knn = knn
        self.tau = tau
        self.order = order
        self.graph_type = graph_type
        self.method = method
        self.n_pca = n_pca
        self.alpha = alpha

    def fit(self, x):
        """compute the graph"""
        if self.graph_type == "knn":
            self.graph = get_knn_graph(x, knn=self.knn)
        elif self.graph_type == "alpha_decay":
            self.graph = get_alpha_decay_graph(
                x, knn=self.knn, n_pca=self.n_pca, decay=self.alpha
            )
        else:
            raise ValueError("graph_type must be one of ['knn', 'alpha_decay']")

        self.filter = HeatFilter(self.graph, self.tau, self.order, self.method)

    def compute_heat_kernel(self, x):
        """compute the heat kernel"""
        self.fit(x)
        id_matrix = np.eye(x.shape[0])
        heat = self.filter(id_matrix)
        heat = 0.5 * (heat + heat.T)
        heat[heat < 1e-7] = 1e-7
        return heat

    def compute_distance(self, x):
        """compute the distance"""
        self.fit(x)
        id_matrix = np.eye(x.shape[0])
        diff = self.filter(id_matrix)
        diff[diff < 1e-7] = 1e-7
        diff = 0.5 * (diff + diff.T)
        return -4 * self.tau * np.log(diff)

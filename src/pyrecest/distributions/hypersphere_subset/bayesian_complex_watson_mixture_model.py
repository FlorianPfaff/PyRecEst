# pylint: disable=redefined-builtin,no-name-in-module,no-member
"""
Bayesian Complex Watson Mixture Model.

Extends the complex Watson mixture model by adding:
- A complex Bingham prior for the mode vectors.
- A Dirichlet prior for the mixture weights.

Fitting is performed via a variational EM algorithm.

Reference:
    Derived from libDirectional (MATLAB):
    https://github.com/libDirectional/libDirectional
"""

from collections.abc import Mapping

import numpy as np
import pyrecest.backend
from pyrecest.backend import (  # pylint: disable=no-name-in-module,no-member
    allclose,
    any,
    asarray,
    copy,
    diag,
    exp,
    eye,
    full,
    isnan,
    linalg,
    linspace,
    log,
    maximum,
    ones,
    real,
    zeros,
)
from scipy.linalg import expm_frechet
from scipy.special import digamma  # pylint: disable=no-name-in-module

from .complex_watson_distribution import ComplexWatsonDistribution


def _require_parameter(parameters, *keys):
    current = parameters
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            path = ".".join(str(item) for item in keys)
            raise ValueError(f"parameters must contain {path}")
        current = current[key]
    return current


def _validate_bingham_stack(B, K: int, name: str):
    if B.ndim != 3:
        raise ValueError(f"{name} must have shape (D, D, K)")
    if B.shape[0] != B.shape[1]:
        raise ValueError(f"{name} matrices must be square")
    if B.shape[2] != K:
        raise ValueError(f"{name}.shape[2] must equal len(alpha)")
    for k in range(K):
        if not bool(allclose(B[:, :, k], B[:, :, k].conj().T, atol=1e-6)):
            raise ValueError(f"{name}[:,:,{k}] must be Hermitian")


class BayesianComplexWatsonMixtureModel:
    """
    Bayesian complex Watson mixture model.

    Stores the posterior parameters (complex Bingham matrices B, concentration
    parameters, and Dirichlet parameter alpha) resulting from fitting the model
    to observations.

    Attributes
    ----------
    B : ndarray of shape (D, D, K), complex
        Complex Bingham parameter matrices for each component.
    concentrations : ndarray of shape (K,)
        Concentration parameters (kappa) for each Watson component.
    alpha : ndarray of shape (K,)
        Dirichlet parameter vector (proportional to mixture weights).
    K : int
        Number of mixture components.
    dim : int
        Dimension D of the complex space C^D.
    """

    def __init__(self, B, concentrations, alpha):
        """
        Construct a BayesianComplexWatsonMixtureModel from posterior parameters.

        Args:
            B: (D, D, K) complex array of Hermitian Bingham parameter matrices.
            concentrations: (K,) array of concentration parameters.
            alpha: (K,) Dirichlet parameter vector.
        """
        B = asarray(B, dtype=complex)
        concentrations = asarray(concentrations, dtype=float).ravel()
        alpha = asarray(alpha, dtype=float).ravel()

        K = alpha.shape[0]
        _validate_bingham_stack(B, K, "B")
        if concentrations.shape[0] != K:
            raise ValueError("len(concentrations) must equal len(alpha)")

        self.B = B
        self.concentrations = concentrations
        self.alpha = alpha
        self.K = K
        self.dim = B.shape[0]

    @staticmethod
    def fit(Z, parameters):
        """
        Fit the model to observations Z using the given hyperparameters.

        Args:
            Z: (D, N) complex matrix of unit-vector observations.
            parameters (dict): Hyperparameter dict. Must contain:
                - ``initial``: dict with keys ``B`` (D,D,K complex), ``alpha`` (K,),
                  and ``kappa`` (scalar or (K,)).
                - ``prior``: dict with keys ``B`` (D,D,K complex) and ``alpha`` (K,).
                - ``I`` (int): number of EM iterations.
                Optionally:
                - ``uniformComponent`` (bool): if True, last component is uniform.
                - ``prior['saliencies']`` (float or (N,)): observation saliencies.

        Returns:
            tuple: (BayesianComplexWatsonMixtureModel, posterior dict)
        """
        posterior = BayesianComplexWatsonMixtureModel.estimate_posterior(Z, parameters)
        model = BayesianComplexWatsonMixtureModel(
            posterior["B"], posterior["kappa"], posterior["alpha"]
        )
        return model, posterior

    @staticmethod
    def fit_default(Z, K):
        """
        Fit the model with default hyperparameters.

        Args:
            Z: (D, N) complex matrix of unit-vector observations.
                The feature dimension D must be less than 100.
            K (int): Number of mixture components.

        Returns:
            tuple: (BayesianComplexWatsonMixtureModel, posterior dict)
        """
        Z = asarray(Z, dtype=complex)
        if Z.ndim != 2:
            raise ValueError("Z must have shape (D, N).")
        if Z.shape[0] >= 100:
            raise ValueError(
                "fit_default assumes D < 100 (feature dimension, not sample count)."
            )
        D = Z.shape[0]
        parameters = BayesianComplexWatsonMixtureModel.parameters_default(D, K)
        return BayesianComplexWatsonMixtureModel.fit(Z, parameters)

    @staticmethod
    def parameters_default(D, K):
        """
        Build the default hyperparameter dict for dimension D and K components.

        Args:
            D (int): Dimension of the complex space.
            K (int): Number of mixture components.

        Returns:
            dict: Default parameter dict compatible with ``fit`` and
                ``estimate_posterior``.
        """
        parameters = {}
        parameters["initial"] = {
            "B": zeros((D, D, K), dtype=complex),
            "kappa": 20.0,
            "alpha": 1.0 / K + linspace(-0.14 / K, 0.14 / K, K),
        }
        parameters["prior"] = {
            "B": zeros((D, D, K), dtype=complex),
            "alpha": ones(K) / K,
            "saliencies": 1.0,
        }
        parameters["I"] = 40
        parameters["uniformComponent"] = False
        return parameters

    @staticmethod
    def estimate_posterior(
        Z, parameters
    ):  # pylint: disable=too-many-locals,too-many-statements
        """
        Run the variational EM algorithm to estimate posterior parameters.

        E-step: update soft assignments gamma[n, k] using the current parameters.
        M-step: update B, alpha, and kappa from the weighted sufficient statistics.

        Args:
            Z: (D, N) complex matrix of unit-vector observations.
            parameters (dict): Hyperparameter dict as returned by
                ``parameters_default``.

        Returns:
            dict: Posterior with keys ``B``, ``kappa``, ``alpha``, ``gamma``.
        """
        if pyrecest.backend.__backend_name__ == "jax":  # pylint: disable=no-member
            raise NotImplementedError(
                "estimate_posterior is not supported on the JAX backend."
            )

        if not isinstance(parameters, Mapping):
            raise TypeError("parameters must be a mapping.")

        missing_paths = []
        for path in (
            ("initial",),
            ("initial", "B"),
            ("initial", "alpha"),
            ("initial", "kappa"),
            ("prior",),
            ("prior", "B"),
            ("prior", "alpha"),
            ("I",),
        ):
            current = parameters
            for key in path:
                if not isinstance(current, Mapping) or key not in current:
                    missing_paths.append(".".join(path))
                    break
                current = current[key]
        if missing_paths:
            raise ValueError(
                "parameters missing required entries: " + ", ".join(missing_paths)
            )

        initial = parameters["initial"]
        prior = parameters["prior"]
        initial_B = initial["B"]
        initial_alpha = initial["alpha"]
        initial_kappa = initial["kappa"]
        prior_B_input = prior["B"]
        prior_alpha_input = prior["alpha"]
        iterations = parameters["I"]
        uniform_component = parameters.get("uniformComponent", False)

        Z = asarray(Z, dtype=complex)
        if Z.ndim != 2:
            raise ValueError("Z must have shape (D, N)")
        D, N = Z.shape
        K = len(asarray(initial_alpha).ravel())

        B_init = asarray(initial_B, dtype=complex)
        _validate_bingham_stack(B_init, K, "initial B")

        kappa_init = initial_kappa
        if asarray(kappa_init).ndim == 0:
            kappa_init_arr = full((K,), float(kappa_init))
        else:
            kappa_init_arr = copy(asarray(kappa_init, dtype=float).ravel())
            if kappa_init_arr.shape[0] != K:
                raise ValueError("len(initial.kappa) must equal len(initial.alpha)")

        posterior = {
            "B": copy(B_init),
            "alpha": copy(asarray(initial_alpha, dtype=float).ravel()),
            "kappa": kappa_init_arr,
            "gamma": zeros((N, K)),
        }

        # Precompute outer products Z[:, n] * conj(Z)[:, n] reshaped to (D*D, N)
        ZZ = (Z[:, None, :] * Z.conj()[None, :, :]).reshape(D * D, N)

        # Log saliencies shape (N, K)
        saliencies = prior.get("saliencies", 1.0)
        saliencies_arr = asarray(saliencies)
        if saliencies_arr.ndim == 0:
            ln_saliencies = full((N, K), log(max(float(saliencies_arr), 1e-7)))
        else:
            saliencies_vec = saliencies_arr.ravel()
            if len(saliencies_vec) != N:
                raise ValueError(
                    "prior saliencies must contain one entry per observation."
                )
            ln_saliencies = log(maximum(saliencies_vec, 1e-7))[:, None] * ones((N, K))

        prior_B = asarray(prior_B_input, dtype=complex)
        _validate_bingham_stack(prior_B, K, "prior B")
        prior_alpha = asarray(prior_alpha_input, dtype=float).ravel()
        if prior_alpha.shape[0] != K:
            raise ValueError("len(prior.alpha) must equal len(initial.alpha)")
        concentration_max = 500.0

        for _ in range(iterations):
            # E-step
            log_gamma = copy(ln_saliencies)

            quad = BayesianComplexWatsonMixtureModel.quadratic_expectation(
                ZZ.reshape(D, D, N), posterior["B"]
            )
            log_gamma += posterior["kappa"][None, :] * quad
            log_gamma += ComplexWatsonDistribution.log_norm(D, posterior["kappa"])[
                None, :
            ]
            alpha = posterior["alpha"]
            if pyrecest.backend.__backend_name__ == "pytorch":
                log_gamma += alpha.digamma()[None, :]
            else:
                log_gamma += digamma(alpha)[None, :]

            log_gamma_row_max = log_gamma.max(axis=1, keepdims=True)
            if (
                pyrecest.backend.__backend_name__ == "pytorch"
            ):  # pylint: disable=no-member
                log_gamma_row_max = log_gamma_row_max.values
            log_gamma = log_gamma - log_gamma_row_max
            gamma = exp(log_gamma)
            gamma /= gamma.sum(axis=1, keepdims=True)

            if bool(any(isnan(gamma))):
                raise FloatingPointError("NaN in gamma during E-step.")
            posterior["gamma"] = gamma

            # M-step
            N_k = gamma.sum(axis=0)

            posterior["alpha"] = prior_alpha + N_k

            cov_matrix = (ZZ @ asarray(gamma, dtype=complex)) / maximum(
                N_k[None, :], 1e-300
            )
            cov_matrix = cov_matrix.reshape(D, D, K)

            for k in range(K):
                posterior["B"][:, :, k] = (
                    posterior["kappa"][k] * N_k[k] * cov_matrix[:, :, k]
                    + prior_B[:, :, k]
                )
                posterior["B"][:, :, k] = 0.5 * (
                    posterior["B"][:, :, k] + posterior["B"][:, :, k].conj().T
                )

            for k in range(K):
                if uniform_component and k == K - 1:
                    posterior["kappa"][k] = 0.0
                    continue

                cov_k = cov_matrix[:, :, k].reshape(D, D, 1)
                Bk = posterior["B"][:, :, k].reshape(D, D, 1)
                quad_k = float(
                    real(
                        BayesianComplexWatsonMixtureModel.quadratic_expectation(
                            cov_k, Bk
                        )[0, 0]
                    )
                )
                posterior["kappa"][k] = (
                    ComplexWatsonDistribution._hypergeometric_ratio_inverse(  # pylint: disable=protected-access
                        quad_k, D, kappa_max=concentration_max
                    )
                )

        return posterior

    @staticmethod
    def quadratic_expectation(dyadic_products, B):  # pylint: disable=too-many-locals
        """
        Compute E_{z ~ cBingham(B_k)}[z^H * A * z] for each A in dyadic_products.

        Adding a scalar multiple of the identity to B leaves the density
        unchanged. Only a constant spectrum gives uniform moments.

        Args:
            dyadic_products: (D, D, N) complex array of D x D matrices A_n.
            B: (D, D, K) complex Hermitian Bingham parameters, or (D, D) for K=1.

        Returns:
            ndarray of shape (N, K): real values E[z^H A_n z].
        """
        dyadic_products = asarray(dyadic_products, dtype=complex)
        B = asarray(B, dtype=complex)

        if B.ndim == 2:
            B = B[:, :, None]

        D = B.shape[0]
        N = dyadic_products.shape[2] if dyadic_products.ndim == 3 else 1
        K = B.shape[2]

        if dyadic_products.ndim == 2:
            dyadic_products = dyadic_products[:, :, None]

        dp_reshaped = dyadic_products.reshape(D * D, N)
        E = zeros((N, K))

        for k in range(K):
            Bk = 0.5 * (B[:, :, k] + B[:, :, k].conj().T)
            eigenvalues, U = linalg.eigh(Bk)

            if eigenvalues[0] == eigenvalues[-1]:
                cov_k = eye(D, dtype=complex) / D
            else:
                moments = _complex_bingham_first_order_moments(eigenvalues, D)
                cov_k = U @ diag(asarray(moments, dtype=complex)) @ U.conj().T

            cov_vec = cov_k.ravel()
            E[:, k] = real(dp_reshaped.T @ cov_vec.conj())

        return E


# ---------------------------------------------------------------------------
# Helpers: first-order moments and simplex integral
# ---------------------------------------------------------------------------


def _complex_bingham_first_order_moments(Lambda_shifted, D):
    """Return E[|z_i|^2] in the input eigenvalue order, for any common shift."""
    if pyrecest.backend.__backend_name__ == "jax":  # pylint: disable=no-member
        raise NotImplementedError(
            "_complex_bingham_first_order_moments is not supported on the JAX backend."
        )
    _, moments = _simplex_log_integral_and_moments(Lambda_shifted)
    return asarray(moments, dtype=float).reshape(D)


def _simplex_integral(Lambda):
    """Integrate exp(Lambda . s) over the standard simplex."""
    log_integral, _ = _simplex_log_integral_and_moments(Lambda)
    return float(np.exp(log_integral))


def _simplex_log_integral_and_moments(eigenvalues):
    """Compute the log simplex integral and its gradient, even at repeated nodes."""
    values = np.array([float(x) for x in eigenvalues])
    order = np.argsort(-values)
    offset = values[order[0]]
    nodes = values[order] - offset

    # The integral is the exponential divided difference at the nodes.
    # For upper bidiagonal T, exp(T)[0, -1] is that divided difference times
    # the product of its superdiagonal. Scale up to avoid underflow in high
    # dimensions and at large gaps. Hold the scales fixed when differentiating.
    scales = np.maximum(len(nodes), -nodes[1:])
    matrix = np.diag(nodes) + np.diag(scales, 1)

    # By the adjoint identity for the Frechet derivative, one evaluation
    # gives all diagonal derivatives of exp(T)[0, -1]. They sum to that
    # entry because the simplex coordinates sum to one.
    direction = np.zeros_like(matrix)
    direction[-1, 0] = 1.0
    # For widely separated nodes, repeated squaring can amplify roundoff
    # on the diagonal enough to obscure small gaps near the mode. Keep the
    # initial span below 128 and restore the exact diagonal at each doubling.
    steps = max(0, int(np.frexp(-nodes[-1])[1]) - 7)
    exponential, derivative = expm_frechet(np.ldexp(matrix, -steps), direction)
    for level in range(steps, 0, -1):
        np.fill_diagonal(exponential, np.exp(np.ldexp(nodes, -level)))
        derivative = (exponential @ derivative + derivative @ exponential) / 2
        exponential = exponential @ exponential
    gradient = derivative.diagonal()
    total = gradient.sum()
    log_integral = offset + np.log(total) - np.log(scales).sum()
    moments = np.empty_like(values)
    moments[order] = gradient / total
    return log_integral, moments

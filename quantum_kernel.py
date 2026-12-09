"""
quantum_kernel.py
=================

Numerical companion to the string-diagrammatic construction in
:mod:`symbolic_proof`: a statevector simulator for the IQP-style quantum
feature map, the induced quantum kernel, and the classical (RKHS) kernel-ridge
baseline against which the Banach-space solver of :mod:`kan_solver` is compared.

The feature map
---------------
Following Havlicek et al. (*Supervised learning with quantum-enhanced feature
spaces*, Nature 2019), the encoding is the IQP-type circuit

    U(z)  =  [ U_Z(z) . H^{(x)n} ]^{depth},

    U_Z(z) = prod_{j<k} CX_{jk} Rz_k(theta_{jk}) CX_{jk}  .  prod_j Rz_j(theta_j),

with angles ``theta_j = 2 z_j`` and ``theta_{jk} = 2 (pi - z_j)(pi - z_k)``.
The diagonal two-qubit term is what makes the map non-classical: the
entangling phases are conjectured hard to sample classically, which is the
entire motivation for quantum kernels.

The state ``|phi(z)> = U(z)|0...0>`` defines the **quantum kernel**

    K(x, y)  =  | <phi(y) | phi(x)> |^2 ,

the fidelity between the two encoded states.

Provable properties (all checked in :func:`kernel_diagnostics`)
--------------------------------------------------------------
*Normalisation.*  ``K(x,x) = |<phi|phi>|^2 = 1`` since ``U`` is unitary.

*Symmetry.*  ``K(x,y) = K(y,x)``, as the modulus is symmetric.

*Positive semi-definiteness -- and why it is a theorem, not a hope.*  Let
``G = Psi Psi^H`` be the Gram matrix of the encoded states, which is Hermitian
PSD by construction.  Then ``K = |G|^2 = G o conj(G)`` entrywise, and the
**Schur product theorem** says the entrywise product of two PSD matrices is
PSD (``conj(G) = G^T`` is PSD whenever ``G`` is).  So ``K`` is a genuine
positive-definite kernel and Mercer's theorem applies: there is a bona fide
RKHS behind it.

Two representer theorems, side by side
--------------------------------------
This module exists mainly to make one comparison concrete.  Kernel ridge
regression in the RKHS ``H_K`` obeys the **classical representer theorem**: the
minimiser of ``sum_i (f(x_i) - y_i)^2 + gamma ||f||_H^2`` is

    f(x) = sum_{i=1}^{n} alpha_i K(x, x_i),

a **dense** expansion touching every one of the ``n`` training points.  The
Banach-space (``F_1``) solver in :mod:`kan_solver` obeys the **Neural
Representer Theorem** instead, and returns

    f(x) = sum_{j=1}^{m} c_j relu(<w_j, x> + b_j),      m << n.

Same data, same manifold, two different function-space geometries: the Hilbert
one pays ``n`` coefficients, the Banach one pays ``m``.  Quantifying that gap
is what :func:`compare_representers` reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

__all__ = [
    "QuantumFeatureMap",
    "quantum_kernel_matrix",
    "kernel_diagnostics",
    "kernel_ridge_fit",
    "compare_representers",
    "bandwidth_sweep",
]


# --------------------------------------------------------------------------
# Statevector simulation
# --------------------------------------------------------------------------
def _apply_h(state: np.ndarray, n: int, q: int) -> np.ndarray:
    """Hadamard on qubit ``q`` of a batch of statevectors.

    Qubit ``0`` is the most significant bit, matching discopy's wire order, so
    that :mod:`symbolic_proof` and this simulator agree amplitude by amplitude.
    """
    N = state.shape[0]
    st = state.reshape(N, 2**q, 2, 2 ** (n - q - 1))
    a, b = st[:, :, 0, :], st[:, :, 1, :]
    inv = 1.0 / math.sqrt(2.0)
    out = np.empty_like(st)
    out[:, :, 0, :] = inv * (a + b)
    out[:, :, 1, :] = inv * (a - b)
    return out.reshape(N, 2**n)


def _apply_rz(state: np.ndarray, n: int, q: int, theta: np.ndarray) -> np.ndarray:
    """``Rz(theta) = diag(exp(-i theta/2), exp(+i theta/2))`` on qubit ``q``.

    ``theta`` is per-sample, so the whole batch of encodings is produced in one
    pass.  discopy parametrises the same gate in *turns*, ``Rz_discopy(p) =
    diag(exp(-i pi p), exp(+i pi p))``, hence ``p = theta / (2 pi)``; that
    conversion is applied in :mod:`symbolic_proof` so the two constructions are
    numerically identical rather than merely analogous.
    """
    N = state.shape[0]
    st = state.reshape(N, 2**q, 2, 2 ** (n - q - 1))
    ph = np.stack([np.exp(-0.5j * theta), np.exp(0.5j * theta)], axis=1)
    return (st * ph[:, None, :, None]).reshape(N, 2**n)


def _cx_permutation(n: int, control: int, target: int) -> np.ndarray:
    """Index permutation realising ``CX`` with the given control and target."""
    idx = np.arange(2**n)
    cbit = (idx >> (n - 1 - control)) & 1
    return idx ^ (cbit << (n - 1 - target))


@dataclass
class QuantumFeatureMap:
    """IQP-style quantum feature map ``z -> |phi(z)>``.

    Parameters
    ----------
    n_qubits:
        One qubit per input coordinate.
    depth:
        Number of ``[U_Z . H^{(x)n}]`` layers.  Depth 1 is classically
        simulable by inspection; depth >= 2 is the interesting regime.
    scale:
        Multiplier applied to inputs before they become rotation angles.
    """

    n_qubits: int
    depth: int = 2
    scale: float = 1.0

    def angles(self, Z: np.ndarray) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray]]:
        """Single-qubit and two-qubit rotation angles for a batch of inputs."""
        Z = self.scale * Z
        single = 2.0 * Z
        pair: dict[tuple[int, int], np.ndarray] = {}
        for j in range(self.n_qubits):
            for k in range(j + 1, self.n_qubits):
                pair[(j, k)] = 2.0 * (math.pi - Z[:, j]) * (math.pi - Z[:, k])
        return single, pair

    def states(self, Z: np.ndarray | torch.Tensor) -> np.ndarray:
        """Encode a batch of inputs, returning ``(N, 2**n)`` statevectors."""
        if isinstance(Z, torch.Tensor):
            Z = Z.detach().cpu().numpy()
        Z = np.asarray(Z, dtype=np.float64)
        if Z.shape[1] != self.n_qubits:
            raise ValueError(
                f"feature map has {self.n_qubits} qubits but input has "
                f"{Z.shape[1]} coordinates"
            )
        N, n = Z.shape[0], self.n_qubits
        single, pair = self.angles(Z)

        state = np.zeros((N, 2**n), dtype=np.complex128)
        state[:, 0] = 1.0  # |0...0>
        perms = {
            (j, k): _cx_permutation(n, j, k)
            for j in range(n)
            for k in range(j + 1, n)
        }
        for _ in range(self.depth):
            for q in range(n):
                state = _apply_h(state, n, q)
            for q in range(n):
                state = _apply_rz(state, n, q, single[:, q])
            for (j, k), theta in pair.items():
                p = perms[(j, k)]
                state = state[:, p]
                state = _apply_rz(state, n, k, theta)
                state = state[:, p]
        return state


def quantum_kernel_matrix(
    fmap: QuantumFeatureMap,
    A: np.ndarray | torch.Tensor,
    B: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Fidelity kernel ``K[i,j] = |<phi(B_j)|phi(A_i)>|^2``.

    Computed from the encoded states in one matrix product rather than by
    simulating ``n^2`` separate overlap circuits.
    """
    PA = fmap.states(A)
    PB = PA if B is None else fmap.states(B)
    G = PA @ PB.conj().T
    return np.abs(G) ** 2


def kernel_diagnostics(K: np.ndarray) -> dict[str, float | bool]:
    """Check the properties the kernel is supposed to have.

    Returns the symmetry defect, the worst deviation of the diagonal from 1,
    the minimum eigenvalue (which must be ``>= 0`` up to round-off by the Schur
    product theorem), and the effective rank at a relative tolerance.
    """
    sym = float(np.abs(K - K.T).max())
    diag = float(np.abs(np.diag(K) - 1.0).max())
    evals = np.linalg.eigvalsh(0.5 * (K + K.T))
    lo = float(evals.min())
    tol = 1e-10 * max(float(evals.max()), 1.0)
    return {
        "symmetry_defect": sym,
        "diagonal_defect": diag,
        "min_eigenvalue": lo,
        "psd": bool(lo > -1e-9 * max(float(evals.max()), 1.0)),
        "effective_rank": int((evals > tol).sum()),
        "n": int(K.shape[0]),
    }


# --------------------------------------------------------------------------
# Classical representer theorem: kernel ridge regression
# --------------------------------------------------------------------------
def kernel_ridge_fit(
    K: np.ndarray, y: np.ndarray, gamma: float = 1e-3
) -> np.ndarray:
    """Solve ``(K + n*gamma I) alpha = y``, the RKHS representer expansion.

    The classical representer theorem guarantees the minimiser of
    ``(1/n) sum_i (f(x_i) - y_i)^2 + gamma ||f||_H^2`` lies in the span of the
    ``n`` kernel sections ``K(., x_i)``; the coefficients are this linear solve.
    Every ``alpha_i`` is generically non-zero -- the expansion is **dense**,
    which is exactly the contrast with the sparse atomic expansion of the
    Banach-space solver.
    """
    n = K.shape[0]
    A = 0.5 * (K + K.T) + n * gamma * np.eye(n)
    return np.linalg.solve(A, y)


def bandwidth_sweep(
    scales: Sequence[float],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    n_qubits: int,
    depth: int = 2,
    gammas: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
) -> list[dict[str, float]]:
    """Demonstrate exponential concentration as a function of encoding bandwidth.

    A quantum feature map with large rotation angles scatters inputs across the
    Hilbert space until distinct states become near-orthogonal.  The off-diagonal
    fidelities then concentrate around the Haar-random value ``2^-n``, the Gram
    matrix approaches the identity, and kernel ridge regression degenerates into
    lookup: it interpolates the training set and predicts nothing elsewhere.
    This is the well-documented *exponential concentration* (or vanishing
    similarity) failure mode of quantum kernels, and the standard mitigation is
    to reduce the encoding **bandwidth** -- the scale multiplying the inputs
    before they become angles.

    Returns, per scale, the mean off-diagonal fidelity, the effective rank, and
    the best achievable test RMSE over ``gammas``.  Reporting this alongside the
    kernel results keeps the choice of ``scale`` an observed phenomenon rather
    than an unexplained constant.
    """
    Xtr = X_train.detach().cpu().numpy()
    Xte = X_test.detach().cpu().numpy()
    ytr = y_train.detach().cpu().numpy()
    yte = y_test.detach().cpu().numpy()

    out: list[dict[str, float]] = []
    for sc in scales:
        fmap = QuantumFeatureMap(n_qubits, depth, float(sc))
        K = quantum_kernel_matrix(fmap, Xtr)
        Kte = quantum_kernel_matrix(fmap, Xte, Xtr)
        off = K[~np.eye(K.shape[0], dtype=bool)]
        evals = np.linalg.eigvalsh(0.5 * (K + K.T))
        rank = int((evals > 1e-10 * max(float(evals.max()), 1.0)).sum())
        best, best_g = float("inf"), None
        for g in gammas:
            alpha = kernel_ridge_fit(K, ytr, float(g))
            rmse = float(np.sqrt(np.mean((Kte @ alpha - yte) ** 2)))
            if rmse < best:
                best, best_g = rmse, float(g)
        out.append(
            {
                "scale": float(sc),
                "offdiag_mean": float(off.mean()),
                "offdiag_std": float(off.std()),
                "effective_rank": rank,
                "n_train": int(K.shape[0]),
                "best_rmse": best,
                "best_gamma": best_g,
                "haar_value": 1.0 / (2**n_qubits),
            }
        )
    return out


def compare_representers(
    fmap: QuantumFeatureMap,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_true_test: torch.Tensor,
    neural_pred_test: torch.Tensor,
    neural_atoms: int,
    gamma: float = 1e-5,
    sparsity_tol: float = 1e-2,
) -> dict[str, float | int]:
    """Hilbert vs Banach on identical data, scored identically.

    Both models are fitted on ``(X_train, y_train)`` -- the same noisy
    observations -- and scored on ``X_test`` against the **noiseless** section
    ``y_true_test``, so the comparison measures generalisation rather than each
    model's ability to reproduce its own noise.

    The two representer theorems then differ in what they charge for that
    accuracy.  The RKHS solution is supported on every training point:
    ``n`` coefficients, and ``n`` kernel evaluations per prediction.  The
    Banach ``F_1`` solution is a sum of ``m`` ReLU atoms.  ``sparsity_ratio``
    is ``n / m``.

    ``kernel_terms`` counts ``alpha_i`` above ``sparsity_tol`` of the largest --
    the honest measure of how dense the kernel expansion really is, since ridge
    regression shrinks coefficients but does not zero them.
    """
    Xtr = X_train.detach().cpu().numpy()
    Xte = X_test.detach().cpu().numpy()
    ytr = y_train.detach().cpu().numpy()
    ytrue = y_true_test.detach().cpu().numpy()
    npred = neural_pred_test.detach().cpu().numpy()

    K = quantum_kernel_matrix(fmap, Xtr)
    alpha = kernel_ridge_fit(K, ytr, gamma)
    Kte = quantum_kernel_matrix(fmap, Xte, Xtr)
    krr_rmse = float(np.sqrt(np.mean((Kte @ alpha - ytrue) ** 2)))
    neural_rmse = float(np.sqrt(np.mean((npred - ytrue) ** 2)))
    kept = int((np.abs(alpha) > sparsity_tol * np.abs(alpha).max()).sum())

    return {
        "quantum_krr_rmse": krr_rmse,
        "kernel_terms": kept,
        "kernel_terms_total": int(alpha.size),
        "neural_rmse": neural_rmse,
        "neural_atoms": int(neural_atoms),
        "sparsity_ratio": float(alpha.size) / max(neural_atoms, 1),
        **kernel_diagnostics(K),
    }

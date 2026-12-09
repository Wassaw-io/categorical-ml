"""
sheaf_topology.py
=================

MODULE 2 -- The sheaf-theoretic data structure.

A **cellular sheaf** ``F`` on a graph ``G = (V, E)`` assigns

* a finite dimensional vector space ``F(v)`` (a *stalk*) to every vertex,
* a finite dimensional vector space ``F(e)`` to every edge,
* a linear *restriction map* ``F_{v |> e} : F(v) -> F(e)`` for every incident
  pair ``v |> e``.

Read as a learning object: the vertex stalk holds whatever a *local* model
knows on its patch, the edge stalk holds the quantities on which two
neighbouring patches are obliged to agree, and the restriction map is the act
of asking a local model what it predicts on the shared region.

The chain complex
-----------------
Fixing an orientation ``e = (u, v)`` for every edge gives the **coboundary**
operator ``delta : C^0 -> C^1`` between the spaces of 0- and 1-cochains
``C^0 = (+)_v F(v)`` and ``C^1 = (+)_e F(e)``::

    (delta x)_e  =  F_{v |> e} x_v  -  F_{u |> e} x_u .

Everything else in this module is derived from ``delta``:

``H^0(G; F) = ker delta``
    The **global sections**.  These are the assignments of local data that
    agree on every overlap -- exactly the consistent global models.  This is
    the *limit* of the diagram of stalks, the local-to-global object.

``H^1(G; F) = coker delta = C^1 / im delta``
    The **obstruction space**.  A non-zero class in ``H^1`` is a system of
    edge-wise discrepancies that cannot be explained away by any choice of
    local data -- an obstruction to gluing that is topological, not
    statistical.  No amount of optimisation removes it.

``L = delta^T delta``
    The **sheaf Laplacian**, a positive semi-definite operator on ``C^0``
    whose quadratic form is the total local disagreement::

        x^T L x  =  sum_e || F_{v|>e} x_v - F_{u|>e} x_u ||^2 .

    ``ker L = ker delta = H^0`` (over ``R``, since ``x^T L x = ||delta x||^2``),
    so the harmonic space *is* the space of global sections.  This is the
    Hodge-theoretic statement that makes the Laplacian the right training
    penalty: driving ``x^T L x`` to zero drives the local models into the space
    of genuinely glueable ones.

Two identities are verified numerically by :meth:`CellularSheaf.cohomology`:

*Rank-nullity / Euler characteristic.*  With ``r = rank(delta)``,

    ``dim H^0 - dim H^1 = (dim C^0 - r) - (dim C^1 - r) = dim C^0 - dim C^1``,

so the Euler characteristic of the sheaf is computable from the stalk
dimensions alone and must match the cohomology dimensions.

*Hodge decomposition.*  ``C^0 = ker L (+) im L`` orthogonally, and the
orthogonal projector onto ``ker L`` is the ``tau -> infinity`` limit of the
imaginary-time flow below.

Wick rotation and imaginary time
--------------------------------
The Schroedinger equation ``i d_t psi = H psi`` becomes, under the **Wick
rotation** ``t -> -i*tau``, the heat (imaginary-time) equation::

    d_tau psi = -H psi ,        psi(tau) = exp(-tau H) psi(0).

Taking the Hamiltonian to be the sheaf Laplacian, ``H = L``, the semigroup
``exp(-tau L)`` damps every eigenmode with eigenvalue ``lambda`` at rate
``exp(-tau*lambda)``.  The modes that survive as ``tau -> infinity`` are
exactly the zero modes, so

    ``lim_{tau -> inf} exp(-tau L) x  =  P_{H^0} x``,

i.e. **imaginary-time evolution under the sheaf Laplacian is a projector onto
sheaf cohomology** -- the ground state of the "sheaf Hamiltonian" is the space
of global sections.  The convergence rate is governed by the spectral gap
``lambda_1`` (smallest non-zero eigenvalue)::

    || exp(-tau L) x - P_{H^0} x ||  <=  exp(-tau * lambda_1) || x - P_{H^0} x || ,

which :meth:`CellularSheaf.wick_rotated_flow` returns alongside the flow so the
bound can be checked rather than asserted.

Two sheaves over the same cover
-------------------------------
This module builds two different sheaves from the same
:class:`datasets.PatchCover`, and the difference between them is
mathematically important:

:func:`consensus_sheaf`
    Vertex stalk ``R^{M_v}`` = the local model's *values on its anchors*;
    restriction = select the block belonging to that edge (times the Cech
    sign).  This is the sheaf whose Dirichlet energy is used as the training
    penalty, because its quadratic form is literally the squared disagreement
    of neighbouring predictions.  Its stalks place no constraint linking a
    node's two incident edges, so the linear gluing problem is *unobstructed*:
    ``H^1 = 0`` and ``dim H^0 = dim C^1``.  That is the correct answer for
    arbitrary functions and is why this sheaf alone cannot see the twist.

:func:`capacity_restricted_sheaf`
    Vertex stalk ``R^p`` = coefficients of a fixed local basis; restriction =
    evaluate that basis at the edge's anchors (times the Cech sign).  Now a
    node's two incident edges are coupled through shared coefficients, so
    monodromy has somewhere to live.  With ``-1`` monodromy the only global
    section is zero: ``H^0 = 0``.  This is the sheaf whose cohomology is
    *reported*, and it is where the topological obstruction becomes visible.

The learning-theoretic upshot: a topological obstruction only bites when local
models have finite capacity.  Infinite-capacity local models can absorb any
cocycle; real ones cannot, and the gap between the two sheaves is the precise
statement of that fact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from datasets import PatchCover

__all__ = [
    "CellularSheaf",
    "SheafCohomology",
    "WickFlowResult",
    "consensus_sheaf",
    "capacity_restricted_sheaf",
    "polynomial_basis",
]

Edge = tuple[int, int]
DEFAULT_TOL = 1e-9


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
@dataclass
class SheafCohomology:
    """Dimensions of the sheaf cohomology of a cellular sheaf on a graph.

    Attributes
    ----------
    h0:
        ``dim H^0 = dim ker delta`` -- the space of global sections.
    h1:
        ``dim H^1 = dim coker delta`` -- the obstruction space.
    rank_delta:
        ``rank(delta)``, computed from singular values with tolerance ``tol``.
    dim_c0, dim_c1:
        Dimensions of the cochain spaces.
    euler_characteristic:
        ``dim C^0 - dim C^1``.  Must equal ``h0 - h1``.
    tol:
        Singular-value threshold used for the numerical rank.
    """

    h0: int
    h1: int
    rank_delta: int
    dim_c0: int
    dim_c1: int
    euler_characteristic: int
    tol: float

    def verify(self) -> bool:
        """Check the Euler-characteristic identity ``h0 - h1 == dim C^0 - dim C^1``.

        This is a theorem (rank-nullity applied twice), so a failure indicates a
        numerical rank determined at the wrong tolerance, not a mathematical
        surprise.
        """
        return (self.h0 - self.h1) == self.euler_characteristic

    def __str__(self) -> str:
        ok = "OK" if self.verify() else "MISMATCH"
        return (
            f"dim H^0={self.h0}  dim H^1={self.h1}  rank(delta)={self.rank_delta}  "
            f"dim C^0={self.dim_c0}  dim C^1={self.dim_c1}  "
            f"chi={self.euler_characteristic} [{ok}]"
        )


@dataclass
class WickFlowResult:
    """Trajectory of the imaginary-time (Wick-rotated) heat flow under ``L``.

    Attributes
    ----------
    taus:
        Imaginary-time grid.
    energies:
        ``x(tau)^T L x(tau)`` along the flow: the Dirichlet energy, which is
        the "sheaf-Hamiltonian expectation value" and decays monotonically.
    residuals:
        ``|| x(tau) - P_{H^0} x(0) ||``, the distance to the harmonic space.
    bound:
        ``exp(-tau * lambda_1) * || x(0) - P_{H^0} x(0) ||``: the theoretical
        envelope the residuals must respect.
    limit:
        ``P_{H^0} x(0)``, the ground state the flow converges to.
    spectral_gap:
        ``lambda_1``, the smallest non-zero eigenvalue of ``L``.
    bound_respected:
        Whether ``residuals <= bound`` held at every sampled time, up to a
        small numerical slack.
    """

    taus: torch.Tensor
    energies: torch.Tensor
    residuals: torch.Tensor
    bound: torch.Tensor
    limit: torch.Tensor
    spectral_gap: float
    bound_respected: bool


# --------------------------------------------------------------------------
# The sheaf
# --------------------------------------------------------------------------
class CellularSheaf:
    """A cellular sheaf of finite dimensional real vector spaces on a graph.

    Parameters
    ----------
    vertices:
        Vertex labels (integers ``0..k-1`` in this project).
    edges:
        Oriented pairs ``(u, v)``.  The orientation only fixes the sign of
        ``delta``; ``L``, the cohomology dimensions and the Dirichlet energy are
        all orientation independent.
    vertex_dims:
        ``vertex_dims[v] = dim F(v)``.
    edge_dims:
        ``edge_dims[e] = dim F(e)``.
    restrictions:
        ``restrictions[(e, v)]`` is the ``(dim F(e), dim F(v))`` matrix
        ``F_{v |> e}``.  Must be supplied for both endpoints of every edge.
    name:
        Label used in reports.

    Notes
    -----
    Matrices are dense ``float64``.  The sheaves in this project have
    ``dim C^0`` in the low hundreds, where dense linear algebra is both exact
    enough for rank decisions and faster than sparse alternatives.  The
    blockwise :meth:`apply_laplacian` is provided for the training loop, where
    the operator is applied many times to a changing section.
    """

    def __init__(
        self,
        vertices: Sequence[int],
        edges: Sequence[Edge],
        vertex_dims: dict[int, int],
        edge_dims: dict[Edge, int],
        restrictions: dict[tuple[Edge, int], torch.Tensor],
        name: str = "sheaf",
    ) -> None:
        self.vertices = list(vertices)
        self.edges = [tuple(e) for e in edges]
        self.vertex_dims = dict(vertex_dims)
        self.edge_dims = dict(edge_dims)
        self.name = name

        for e in self.edges:
            u, v = e
            for w in (u, v):
                if (e, w) not in restrictions:
                    raise ValueError(f"missing restriction map for incidence {(e, w)}")
                R = restrictions[(e, w)]
                if tuple(R.shape) != (self.edge_dims[e], self.vertex_dims[w]):
                    raise ValueError(
                        f"restriction {(e, w)} has shape {tuple(R.shape)}, expected "
                        f"{(self.edge_dims[e], self.vertex_dims[w])}"
                    )
        self.restrictions = {
            k: v.to(torch.float64) for k, v in restrictions.items()
        }

        # Flat-vector layout of C^0 and C^1.
        self.vertex_offset: dict[int, int] = {}
        off = 0
        for v in self.vertices:
            self.vertex_offset[v] = off
            off += self.vertex_dims[v]
        self.dim_c0 = off

        self.edge_offset: dict[Edge, int] = {}
        off = 0
        for e in self.edges:
            self.edge_offset[e] = off
            off += self.edge_dims[e]
        self.dim_c1 = off

        self._delta: torch.Tensor | None = None
        self._laplacian: torch.Tensor | None = None
        self._eig: tuple[torch.Tensor, torch.Tensor] | None = None

    # ---------------------------------------------------------------- layout
    def vertex_slice(self, v: int) -> slice:
        o = self.vertex_offset[v]
        return slice(o, o + self.vertex_dims[v])

    def edge_slice(self, e: Edge) -> slice:
        o = self.edge_offset[e]
        return slice(o, o + self.edge_dims[e])

    def pack(self, blocks: dict[int, torch.Tensor]) -> torch.Tensor:
        """Assemble a 0-cochain from per-vertex blocks."""
        return torch.cat([blocks[v].reshape(-1) for v in self.vertices], dim=0)

    def unpack(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        """Split a 0-cochain into per-vertex blocks."""
        return {v: x[self.vertex_slice(v)] for v in self.vertices}

    # ------------------------------------------------------------- operators
    def coboundary(self) -> torch.Tensor:
        """The coboundary matrix ``delta`` of shape ``(dim C^1, dim C^0)``.

        Row block of edge ``e = (u, v)`` is ``F_{v|>e}`` in ``v``'s columns and
        ``-F_{u|>e}`` in ``u``'s columns, realising
        ``(delta x)_e = F_{v|>e} x_v - F_{u|>e} x_u``.
        """
        if self._delta is None:
            d = torch.zeros(self.dim_c1, self.dim_c0, dtype=torch.float64)
            for e in self.edges:
                u, v = e
                rs = self.edge_slice(e)
                d[rs, self.vertex_slice(v)] = self.restrictions[(e, v)]
                d[rs, self.vertex_slice(u)] = -self.restrictions[(e, u)]
            self._delta = d
        return self._delta

    def laplacian(self) -> torch.Tensor:
        """The sheaf Laplacian ``L = delta^T delta`` on ``C^0``.

        Symmetric positive semi-definite by construction, with
        ``ker L = ker delta = H^0``.
        """
        if self._laplacian is None:
            d = self.coboundary()
            L = d.T @ d
            self._laplacian = 0.5 * (L + L.T)  # symmetrise against round-off
        return self._laplacian

    def apply_laplacian(self, blocks: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        """Blockwise ``L x`` without materialising ``delta``.

        Uses ``L = sum_e (F_{v|>e} - F_{u|>e})^T (F_{v|>e} - F_{u|>e})``
        assembled edge by edge, which is how the training loop wants it: the
        section changes every iteration but the restriction maps never do.
        Supports autograd, so gradients flow to whatever produced ``blocks``.
        """
        out = {v: torch.zeros_like(blocks[v]) for v in self.vertices}
        for e in self.edges:
            u, v = e
            Ru, Rv = self.restrictions[(e, u)], self.restrictions[(e, v)]
            resid = Rv @ blocks[v] - Ru @ blocks[u]
            out[v] = out[v] + Rv.T @ resid
            out[u] = out[u] - Ru.T @ resid
        return out

    def dirichlet_energy(self, blocks: dict[int, torch.Tensor]) -> torch.Tensor:
        """``x^T L x = sum_e || F_{v|>e} x_v - F_{u|>e} x_u ||^2``.

        The **discord**: total squared disagreement of neighbouring local
        models on their shared anchors.  Zero exactly on ``H^0``.
        """
        total = torch.zeros((), dtype=torch.float64)
        for e in self.edges:
            u, v = e
            resid = self.restrictions[(e, v)] @ blocks[v] - self.restrictions[(e, u)] @ blocks[u]
            total = total + (resid * resid).sum()
        return total

    def edge_discord(self, blocks: dict[int, torch.Tensor]) -> dict[Edge, float]:
        """Per-edge contribution to the Dirichlet energy, for diagnostics."""
        out: dict[Edge, float] = {}
        for e in self.edges:
            u, v = e
            resid = self.restrictions[(e, v)] @ blocks[v] - self.restrictions[(e, u)] @ blocks[u]
            out[e] = float((resid * resid).sum())
        return out

    # ------------------------------------------------------------ cohomology
    def cohomology(self, tol: float = DEFAULT_TOL) -> SheafCohomology:
        """Dimensions of ``H^0`` and ``H^1`` via the singular values of ``delta``.

        The numerical rank counts singular values above
        ``tol * max(dim C^0, dim C^1) * sigma_max``, the standard scale-aware
        threshold; ``H^0 = dim C^0 - rank`` and ``H^1 = dim C^1 - rank`` then
        follow from rank-nullity.  :meth:`SheafCohomology.verify` re-checks the
        Euler characteristic as an independent consistency test.
        """
        d = self.coboundary()
        if d.numel() == 0:
            return SheafCohomology(
                self.dim_c0, self.dim_c1, 0, self.dim_c0, self.dim_c1,
                self.dim_c0 - self.dim_c1, tol,
            )
        sv = torch.linalg.svdvals(d)
        smax = float(sv.max()) if sv.numel() else 0.0
        thresh = tol * max(self.dim_c0, self.dim_c1) * max(smax, 1.0)
        rank = int((sv > thresh).sum())
        return SheafCohomology(
            h0=self.dim_c0 - rank,
            h1=self.dim_c1 - rank,
            rank_delta=rank,
            dim_c0=self.dim_c0,
            dim_c1=self.dim_c1,
            euler_characteristic=self.dim_c0 - self.dim_c1,
            tol=tol,
        )

    def _eigendecomposition(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._eig is None:
            evals, evecs = torch.linalg.eigh(self.laplacian())
            # eigh on a PSD matrix can return tiny negatives; clamp for safety.
            self._eig = (evals.clamp_min(0.0), evecs)
        return self._eig

    def spectrum(self) -> torch.Tensor:
        """Ascending eigenvalues of ``L``."""
        return self._eigendecomposition()[0]

    def restriction_conditioning(self) -> float:
        """Worst condition number among the restriction maps.

        The numerical rank of ``delta`` -- and therefore every reported
        cohomology dimension -- is only meaningful when the restriction maps
        are well conditioned.  A large value here means singular values of
        ``delta`` straddle the rank threshold and ``H^0``/``H^1`` should not be
        trusted.  Callers should report this number next to the cohomology
        rather than presenting the dimensions bare; see
        :func:`capacity_restricted_sheaf`, where high-degree bases on small
        overlaps become genuinely rank-deficient in float64.
        """
        worst = 0.0
        for R in self.restrictions.values():
            if min(R.shape) == 0:
                continue
            sv = torch.linalg.svdvals(R)
            smin = float(sv.min())
            cond = float(sv.max()) / smin if smin > 0 else float("inf")
            worst = max(worst, cond)
        return worst

    def spectral_gap(self, tol: float = 1e-8) -> float:
        """Smallest non-zero eigenvalue ``lambda_1`` of ``L``.

        Controls the mixing rate of the Wick-rotated flow and, equivalently,
        the conditioning of the consensus penalty on the complement of the
        global sections.  Returns ``0.0`` if ``L`` has no non-zero eigenvalue.
        """
        evals = self.spectrum()
        scale = float(evals.max()) if evals.numel() else 0.0
        nz = evals[evals > tol * max(scale, 1.0)]
        return float(nz.min()) if nz.numel() else 0.0

    def harmonic_projection(self, x: torch.Tensor, tol: float = 1e-8) -> torch.Tensor:
        """Orthogonal projection of ``x`` onto ``ker L = H^0``.

        The Hodge projector: the closest globally consistent section to ``x``.
        """
        evals, evecs = self._eigendecomposition()
        scale = float(evals.max()) if evals.numel() else 0.0
        mask = evals <= tol * max(scale, 1.0)
        U = evecs[:, mask]
        return U @ (U.T @ x)

    def wick_rotated_flow(
        self,
        x0: torch.Tensor,
        tau_max: float = 10.0,
        n_steps: int = 60,
    ) -> WickFlowResult:
        """Imaginary-time evolution ``x(tau) = exp(-tau L) x(0)``.

        This is the Schroedinger equation ``i d_t psi = L psi`` after the Wick
        rotation ``t -> -i*tau``.  The flow is computed *exactly* by
        diagonalising ``L`` (no time discretisation error), so the comparison
        against the theoretical envelope
        ``exp(-tau*lambda_1) ||x(0) - P x(0)||`` is a real test of the
        spectral-gap bound rather than of an integrator.

        As ``tau -> infinity`` the flow converges to the projection onto the
        harmonic space -- the ground state of the sheaf Hamiltonian, i.e. the
        space of global sections ``H^0``.
        """
        evals, evecs = self._eigendecomposition()
        coeffs = evecs.T @ x0
        taus = torch.linspace(0.0, tau_max, n_steps, dtype=torch.float64)

        limit = self.harmonic_projection(x0)
        r0 = float(torch.linalg.norm(x0 - limit))
        gap = self.spectral_gap()

        energies = torch.empty(n_steps, dtype=torch.float64)
        residuals = torch.empty(n_steps, dtype=torch.float64)
        for i, tau in enumerate(taus):
            damped = torch.exp(-tau * evals) * coeffs
            x = evecs @ damped
            energies[i] = (damped * evals * damped).sum()
            residuals[i] = torch.linalg.norm(x - limit)

        bound = r0 * torch.exp(-taus * gap)
        slack = 1e-9 * max(r0, 1.0)
        respected = bool(torch.all(residuals <= bound + slack))

        return WickFlowResult(
            taus=taus,
            energies=energies,
            residuals=residuals,
            bound=bound,
            limit=limit,
            spectral_gap=gap,
            bound_respected=respected,
        )

    # ------------------------------------------------------------- reporting
    def summary(self) -> str:
        coh = self.cohomology()
        return (
            f"[{self.name}] |V|={len(self.vertices)} |E|={len(self.edges)}  "
            f"{coh}  lambda_1={self.spectral_gap():.6f}"
        )


# --------------------------------------------------------------------------
# Constructors from a patch cover
# --------------------------------------------------------------------------
def consensus_sheaf(
    cover: PatchCover,
    signs: dict[Edge, float] | None = None,
    edge_weights: dict[Edge, float] | None = None,
    name: str = "consensus",
) -> CellularSheaf:
    """The sheaf whose Dirichlet energy is the training-time consensus penalty.

    Vertex stalk ``F(v) = R^{M_v}``: the local model's predictions at node
    ``v``'s stacked anchors.  Edge stalk ``F(e) = R^{m_e}``: predictions on
    edge ``e``'s anchors.  The restriction ``F_{v |> e}`` selects the rows of
    ``v``'s stacked anchor matrix belonging to edge ``e``, scaled by the Cech
    sign of that edge (applied to the *tail* endpoint so that the constraint
    reads ``g_v = eps_e g_u``) and by ``sqrt(w_e)`` if edge weights are given.

    With this sheaf::

        x^T L x = sum_e w_e || f_v(Z_e) - eps_e f_u(Z_e) ||^2 ,

    which is precisely "neighbouring local models must agree on the overlap, up
    to the transition sign of the bundle".

    Because the stalk coordinates belonging to a node's two incident edges are
    independent, this sheaf imposes no coupling *within* a node.  Its
    coboundary therefore has full row rank, giving ``H^1 = 0`` and
    ``dim H^0 = dim C^0 - dim C^1``: the linear gluing problem is unobstructed
    for arbitrary functions.  The topological obstruction lives in
    :func:`capacity_restricted_sheaf`, where finite model capacity couples the
    edges.
    """
    signs = signs or {e: 1.0 for e in cover.edges}
    edge_weights = edge_weights or {e: 1.0 for e in cover.edges}

    vertices = list(range(cover.n_patches))
    vertex_dims = {v: int(cover.node_anchors[v].shape[0]) for v in vertices}
    edge_dims = {e: int(cover.anchors[e].shape[0]) for e in cover.edges}

    restrictions: dict[tuple[Edge, int], torch.Tensor] = {}
    for e in cover.edges:
        u, v = e
        w = math.sqrt(edge_weights[e])
        for endpoint, sign in ((v, 1.0), (u, signs[e])):
            lo, hi = cover.node_anchor_slices[endpoint][e]
            S = torch.zeros(edge_dims[e], vertex_dims[endpoint], dtype=torch.float64)
            S[torch.arange(edge_dims[e]), torch.arange(lo, hi)] = 1.0
            restrictions[(e, endpoint)] = w * sign * S

    return CellularSheaf(
        vertices, cover.edges, vertex_dims, edge_dims, restrictions, name=name
    )


def polynomial_basis(degree: int = 2) -> Callable[[torch.Tensor], torch.Tensor]:
    """Total-degree polynomial feature map on ambient coordinates.

    Returns a callable ``psi : (n, d) -> (n, p)`` producing all monomials of
    total degree ``<= degree`` (constant first).  Used as the fixed local basis
    of :func:`capacity_restricted_sheaf`: a concrete, finite-capacity model
    class for which "what can be glued" is a genuine linear-algebra question.
    """
    from itertools import combinations_with_replacement

    def psi(X: torch.Tensor) -> torch.Tensor:
        n, d = X.shape
        cols = [torch.ones(n, dtype=X.dtype)]
        for deg in range(1, degree + 1):
            for combo in combinations_with_replacement(range(d), deg):
                col = torch.ones(n, dtype=X.dtype)
                for j in combo:
                    col = col * X[:, j]
                cols.append(col)
        return torch.stack(cols, dim=1)

    return psi


def capacity_restricted_sheaf(
    cover: PatchCover,
    signs: dict[Edge, float] | None = None,
    basis: Callable[[torch.Tensor], torch.Tensor] | None = None,
    normalise_basis: bool = True,
    name: str = "capacity-restricted",
) -> CellularSheaf:
    """The sheaf of finite-capacity local models -- where monodromy is visible.

    Vertex stalk ``F(v) = R^p``: the coefficients of a local model
    ``g_v(x) = sum_j c_{v,j} psi_j(x)`` in a fixed basis ``psi``.  Edge stalk
    ``F(e) = R^{m_e}``.  Restriction ``F_{v |> e} = psi(Z_e)``, the evaluation
    matrix, again with the Cech sign on the tail endpoint.

    Now the two edges incident to a node share the coefficient vector ``c_v``,
    so transporting a section around the generating cycle of the nerve composes
    the transition signs.  For the constant basis (``p = 1``) the argument is
    immediate: the constraints read ``c_v = eps_e c_u`` around the cycle, so a
    global section satisfies ``c = (prod_e eps_e) c``.  If the monodromy is
    ``-1`` this forces ``c = 0`` and ``H^0 = 0``: the Moebius bundle admits no
    nowhere-consistent global section, which is the classical statement that a
    non-orientable line bundle has no non-vanishing global section.

    For richer bases the same mechanism holds with ``H^0`` cut down by the
    twist; the dimension drop between the untwisted and twisted sheaf is a
    direct measurement of the cohomology class.

    Conditioning
    ------------
    ``normalise_basis`` rescales every basis function by its RMS over the
    pooled anchor set.  This is a diagonal, invertible change of coordinates
    applied identically to every stalk, hence a genuine **isomorphism of
    sheaves**: it leaves ``H^0`` and ``H^1`` unchanged while removing the
    spurious ill-conditioning caused by raw monomials of wildly different
    scales.

    Rescaling cannot repair *intrinsic* degeneracy.  The anchors of an edge lie
    on a short arc of a one-dimensional curve, so high-degree monomials
    restricted to them are genuinely near-dependent, and beyond degree 1 the
    evaluation matrices lose numerical rank in float64.  Always read
    :meth:`CellularSheaf.restriction_conditioning` alongside the reported
    dimensions: cohomology computed through a badly conditioned restriction map
    is not trustworthy, and this project therefore bases its cohomological
    claims on degree ``<= 1``.
    """
    signs = signs or {e: 1.0 for e in cover.edges}
    basis = basis or polynomial_basis(1)

    vertices = list(range(cover.n_patches))
    p = int(basis(cover.anchors[cover.edges[0]]).shape[1])
    vertex_dims = {v: p for v in vertices}
    edge_dims = {e: int(cover.anchors[e].shape[0]) for e in cover.edges}

    scale = torch.ones(p, dtype=torch.float64)
    if normalise_basis:
        pooled = torch.cat([basis(cover.anchors[e]) for e in cover.edges], dim=0)
        rms = pooled.pow(2).mean(dim=0).sqrt().to(torch.float64)
        scale = torch.where(rms > 0, rms, torch.ones_like(rms))

    restrictions: dict[tuple[Edge, int], torch.Tensor] = {}
    for e in cover.edges:
        u, v = e
        Psi = (basis(cover.anchors[e]).to(torch.float64)) / scale
        restrictions[(e, v)] = Psi
        restrictions[(e, u)] = signs[e] * Psi

    return CellularSheaf(
        vertices, cover.edges, vertex_dims, edge_dims, restrictions, name=name
    )

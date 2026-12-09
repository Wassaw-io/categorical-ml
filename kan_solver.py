"""
kan_solver.py
=============

MODULE 3 -- The direct Kan solver: continuous Frank-Wolfe over a cellular sheaf.

This module solves, *directly in an infinite dimensional Banach space*, the
variational problem whose solution is the left Kan extension of the local data
functors along the inclusion of the cover -- and it does so simultaneously on
every node of the sheaf, coupled by the sheaf Laplacian.

--------------------------------------------------------------------------
1. The Banach space and the Neural Representer Theorem
--------------------------------------------------------------------------
Fix the compact parameter space of **extreme points** (atoms)

    Theta = S^{d-1} x [-B, B],      phi_theta(x) = relu(<w, x> + b),

and let ``M(Theta)`` be the Banach space of finite signed Radon measures on
``Theta`` with the total-variation norm.  The associated function space is

    F  =  { f = integral phi_theta dmu(theta) : mu in M(Theta) },

normed by the **variation norm** (the gauge / Minkowski functional of the
symmetric convex hull of the atoms)

    ||f||_V  =  inf { |mu|(Theta) : f = integral phi_theta dmu }.

``(F, ||.||_V)`` is the Banach space usually written ``F_1`` -- the natural
home of infinite-width ReLU networks, strictly larger than any RKHS.

The **Neural Representer Theorem** (Banach-space representer theorems for
neural networks; Fisher-Jerome / Bach / Parhi-Nowak) states that the
variational problem

    min_{f in F}  Loss(f)  +  lambda ||f||_V

admits a solution that is a *finite* sum of at most ``n`` atoms,

    f*(x) = sum_{j=1}^{m} c_j relu(<w_j, x> + b_j),      m <= n,

with ``n`` the number of data constraints.  In other words: the solution of an
infinite dimensional problem is a finite, sparse neural network, and the
sparsity is not a regulariser we impose but a *theorem* about where the extreme
points of the TV ball sit.  This module never parametrises a fixed-width
network; it grows one, and the representer theorem is what guarantees the
growth terminates.

--------------------------------------------------------------------------
2. Why this computes a left Kan extension
--------------------------------------------------------------------------
Let ``K : A -> B`` be the inclusion of the sampled points into the whole input
domain, and ``F : A -> C`` the observed data.  The **left Kan extension**
``Lan_K F`` is the universal (initial) extension of ``F`` along ``K``.  Two of
its standard characterisations drive the design here:

*Adjointness.*  ``Lan_K -| K^*``: left Kan extension is left adjoint to
restriction, ``Hom(Lan_K F, G) = Hom(F, G K)``.  Being a left adjoint,
``Lan_K F`` is the *free* -- least committed -- extension: it adds no structure
beyond what the data forces.  Its analytic shadow is minimality in the
variation norm: among all ``f`` compatible with the data, take the one of
smallest ``||f||_V``.  Minimal norm is exactly "no unnecessary structure".

*Colimit formula.*  Pointwise, ``(Lan_K F)(b) = colim over the comma category
(K | b)``, equivalently the coend ``integral^{a} B(K a, b) . F(a)``.  A colimit
is a *quotient of a coproduct*: take everything, then glue along the relations.
The numerical counterpart is the atomic decomposition ``f = sum_j c_j
phi_{theta_j}`` -- a coproduct over spawned atoms -- with the sheaf constraints
imposing the gluing relations.  Growing atoms builds the coproduct; the
Laplacian penalty enforces the quotient.

The adjunction and the colimit formula are *verified symbolically and
numerically* on finite categories in :mod:`symbolic_proof`, before any of the
optimisation here is run.

--------------------------------------------------------------------------
3. The coupled objective and its convexity
--------------------------------------------------------------------------
One measure ``mu_v`` per patch, so one local model ``f_v = int phi dmu_v``.
Write ``x_v = f_v(A_v)`` for the local model's values on node ``v``'s anchors;
``x = (x_v)_v`` is a 0-cochain of the consensus sheaf.  The objective is

    J(mu)  =  sum_v  (1/2n_v) || f_v(X_v) - y_v ||^2   +   (lambda/2) x^T L x

    subject to   ||mu_v||_TV <= tau   for every v.

**Convexity (the reason any of this has guarantees).**  ``f_v`` is *linear* in
``mu_v``; the section ``x`` is linear in ``mu``; the data term is a convex
quadratic of a linear map; ``L`` is positive semi-definite so ``x^T L x`` is
convex.  Hence ``J`` is a convex functional on

    C = product_v { ||mu_v||_TV <= tau },

a convex, weak-* compact set.  Frank-Wolfe therefore applies with its full
theory, even though the individual atoms are a wildly non-convex family.

--------------------------------------------------------------------------
4. Frank-Wolfe: the algorithm and its certificate
--------------------------------------------------------------------------
The Frechet derivative of ``J`` with respect to ``f_v`` is supported on the
data points and the anchors:

    grad_v  =  (1/n_v)(f_v(X_v) - y_v)   on X_v,        lambda (L x)_v   on A_v.

*Linear minimisation oracle (atom spawning).*  The extreme points of the
``tau``-ball are ``+-tau phi_theta``, so minimising the linearisation over
``C`` decouples across nodes and reduces to finding the atom most correlated
with the gradient:

    s_v(theta) = (1/n_v) sum_i r_{v,i} phi_theta(x_i)
                 + lambda sum_a (Lx)_{v,a} phi_theta(a_a),
    theta*_v   = argmax_theta | s_v(theta) |,
    S_v        = -tau sign(s_v(theta*_v)) phi_{theta*_v}.

This is the *only* non-convex step, and it is exactly "spawn the ReLU neuron
that best explains what the current model gets wrong".  It is solved by
**particle gradient ascent**: many candidate atoms are initialised with hinges
on data points, then ascend ``s(theta)^2`` by projected gradient on
``S^{d-1} x [-B, B]``; the best particle wins.

*Duality gap -- a real optimality certificate.*  Convexity gives, for the
current iterate and any minimiser ``f*``,

    J(f) - J(f*)  <=  g  :=  sum_v [ <grad_v, f_v> + tau |s_v(theta*_v)| ].

``g`` is computed every iteration and reported.  It is a genuine upper bound on
suboptimality (exact to the extent the LMO is solved exactly -- an approximate
LMO can only *under*-estimate ``g``, which the reports state plainly rather
than presenting ``g`` as exact).

*Fully corrective step.*  After a new atom joins node ``v``'s active set, all
coefficients are re-optimised over the product of ``l1`` balls
``{ ||c_v||_1 <= tau }`` -- the exact finite dimensional face of ``C`` spanned
by the active atoms.  Because that feasible set contains the vanilla
Frank-Wolfe line-search point, fully corrective Frank-Wolfe decreases ``J`` at
least as much per step, and inherits the classical rate

    J(f_t) - J*  <=  2 C_J / (t + 2),

``C_J`` the curvature constant of ``J`` over ``C``.  The corrective sub-problem
is a convex QP, solved by FISTA with the exact Lipschitz constant and exact
Euclidean projection onto the ``l1`` ball (Duchi et al., 2008).

--------------------------------------------------------------------------
5. Wick rotation: what the sheaf penalty is doing
--------------------------------------------------------------------------
The penalty ``(lambda/2) x^T L x`` and the imaginary-time flow of
:mod:`sheaf_topology` are two approximations of the *same* projector.  For a
quadratic data term the penalised solution is the resolvent
``(I + lambda L)^{-1} x_0`` (the **Yosida approximation** of ``L``), while the
Wick-rotated Schroedinger flow is the semigroup ``exp(-tau L) x_0``.  Both
converge, as ``lambda -> inf`` and ``tau -> inf`` respectively, to the same
limit: the orthogonal projection onto ``ker L = H^0``, the space of global
sections.

So raising ``lambda`` during training *is* running the sheaf Hamiltonian in
imaginary time: the model is annealed towards the ground state, which is the
topologically consistent gluing.  :func:`resolvent_vs_semigroup` checks the two
against each other numerically, and :class:`KanSolverConfig` exposes the
annealing schedule that implements it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import torch

from datasets import LocalSections, ManifoldData, PatchCover
from sheaf_topology import CellularSheaf

__all__ = [
    "KanSolverConfig",
    "FrankWolfeTrace",
    "SheafKanExtension",
    "project_l1_ball",
    "resolvent_vs_semigroup",
]

Edge = tuple[int, int]


# --------------------------------------------------------------------------
# Convex geometry primitives
# --------------------------------------------------------------------------
def project_l1_ball(v: torch.Tensor, tau: float) -> torch.Tensor:
    """Exact Euclidean projection onto ``{c : ||c||_1 <= tau}``.

    Implements the sort-based algorithm of Duchi, Shalev-Shwartz, Singer and
    Chandra (2008): project ``|v|`` onto the simplex of radius ``tau`` by
    finding the soft-threshold ``psi`` such that ``sum_j max(|v_j| - psi, 0) =
    tau``, then restore signs.  Exact in ``O(m log m)``, not an approximation.

    Projection onto this ball is what keeps every Frank-Wolfe iterate feasible,
    i.e. inside the TV ball of radius ``tau``; and because soft-thresholding
    sets coordinates exactly to zero, it is also what lets spawned atoms *die*
    when they stop earning their place.
    """
    if tau <= 0:
        return torch.zeros_like(v)
    absv = v.abs()
    if float(absv.sum()) <= tau:
        return v.clone()
    u, _ = torch.sort(absv, descending=True)
    css = torch.cumsum(u, dim=0)
    idx = torch.arange(1, u.numel() + 1, dtype=v.dtype, device=v.device)
    cond = u - (css - tau) / idx > 0
    rho = int(cond.nonzero().max()) + 1
    psi = (css[rho - 1] - tau) / rho
    return torch.sign(v) * torch.clamp(absv - psi, min=0.0)


def _relu_features(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Design matrix ``Phi[i, j] = relu(<w_j, x_i> + b_j)``.

    Each column is one extreme point ``phi_theta`` of the TV ball, sampled at
    the given points.  Shape ``(n, m)`` for ``X: (n, d)``, ``W: (m, d)``.
    """
    if W.numel() == 0:
        return torch.zeros(X.shape[0], 0, dtype=X.dtype)
    return torch.relu(X @ W.T + b)


# --------------------------------------------------------------------------
# Configuration and traces
# --------------------------------------------------------------------------
@dataclass
class KanSolverConfig:
    """Hyper-parameters of the sheaf-coupled continuous Frank-Wolfe solver.

    Attributes
    ----------
    tau:
        Radius of the total-variation ball.  This is the Banach-space
        constraint ``||mu_v||_TV <= tau``; it plays the role of the
        regularisation strength and sets the scale of the FW vertices.
    lam_sheaf:
        Weight ``lambda`` of the sheaf Dirichlet energy.  ``0`` decouples the
        nodes entirely (independent local Kan extensions -- the ablation);
        large values force local-to-global agreement.
    lam_anneal:
        If not ``None``, ``lambda`` is ramped geometrically from
        ``lam_sheaf * lam_anneal`` up to ``lam_sheaf`` over the run.  This is
        the imaginary-time annealing described in the module docstring: larger
        ``lambda`` is longer Wick time, pushing the iterate towards ``H^0``.
    bias_range:
        Half-width ``B`` of the bias interval, making ``Theta`` compact -- a
        hypothesis of the representer theorem, not a convenience.
    n_particles:
        Number of candidate atoms in the particle gradient ascent solving the
        LMO.
    lmo_steps, lmo_lr:
        Steps and learning rate of the particle ascent.
    fc_steps, fc_tol:
        Iteration cap and relative tolerance of the FISTA fully-corrective QP.
    dedup_cos:
        Cosine-similarity threshold in ``(w, b)`` space above which a newly
        spawned atom is treated as a duplicate of an existing one and not
        added.  Prevents the active set from filling with near-copies; the
        corrective step simply re-weights the incumbent instead.
    seed:
        RNG seed for particle initialisation.
    """

    tau: float = 6.0
    lam_sheaf: float = 1.0
    lam_anneal: float | None = 0.05
    bias_range: float = 3.0
    n_particles: int = 96
    lmo_steps: int = 60
    lmo_lr: float = 0.08
    fc_steps: int = 400
    fc_tol: float = 1e-11
    dedup_cos: float = 0.9995
    seed: int = 0


@dataclass
class FrankWolfeTrace:
    """Per-iteration diagnostics of the Frank-Wolfe run.

    ``fw_gap`` is the certified suboptimality bound ``J(f_t) - J* <= g_t``;
    ``n_atoms`` is the size of the active dictionary (the width of the grown
    network); ``n_active`` counts atoms with a non-zero coefficient, i.e. the
    effective sparsity the Neural Representer Theorem predicts.
    """

    objective: list[float] = field(default_factory=list)
    data_loss: list[float] = field(default_factory=list)
    sheaf_energy: list[float] = field(default_factory=list)
    fw_gap: list[float] = field(default_factory=list)
    n_atoms: list[int] = field(default_factory=list)
    n_active: list[int] = field(default_factory=list)
    support: list[int] = field(default_factory=list)
    lam: list[float] = field(default_factory=list)
    tv_norm: list[float] = field(default_factory=list)
    per_node_atoms: list[list[int]] = field(default_factory=list)

    def as_dict(self) -> dict[str, list]:
        return {
            "objective": self.objective,
            "data_loss": self.data_loss,
            "sheaf_energy": self.sheaf_energy,
            "fw_gap": self.fw_gap,
            "n_atoms": self.n_atoms,
            "n_active": self.n_active,
            "support": self.support,
            "lam": self.lam,
            "tv_norm": self.tv_norm,
        }


# --------------------------------------------------------------------------
# The solver
# --------------------------------------------------------------------------
class SheafKanExtension:
    """Continuous Frank-Wolfe computing local Kan colimits glued by a sheaf.

    One measure ``mu_v`` -- represented by its atoms ``(W_v, b_v)`` and
    coefficients ``c_v`` -- lives on each node of the nerve.  Each iteration:

    1. evaluate the Frechet gradient of ``J`` at the current iterate;
    2. solve the LMO on every node by particle gradient ascent, spawning the
       ReLU extreme point most aligned with that gradient;
    3. accumulate the Frank-Wolfe duality gap (the optimality certificate);
    4. re-optimise *all* coefficients over the product of ``l1`` balls
       (fully corrective step) by FISTA.

    Parameters
    ----------
    data:
        The ambient samples.
    cover:
        The patch cover and its nerve.
    sheaf:
        The consensus sheaf whose Dirichlet energy couples the nodes.  Must be
        built on the same cover, so its vertex stalks match the node anchor
        counts.
    sections:
        Per-patch targets in local trivialisations, plus the Cech cocycle.
    config:
        Solver hyper-parameters.
    """

    def __init__(
        self,
        data: ManifoldData,
        cover: PatchCover,
        sheaf: CellularSheaf,
        sections: LocalSections,
        config: KanSolverConfig | None = None,
    ) -> None:
        self.data = data
        self.cover = cover
        self.sheaf = sheaf
        self.sections = sections
        self.cfg = config or KanSolverConfig()
        self.nodes = list(range(cover.n_patches))
        self.dim = data.ambient_dim
        self.gen = torch.Generator().manual_seed(self.cfg.seed)

        for v in self.nodes:
            if sheaf.vertex_dims[v] != int(cover.node_anchors[v].shape[0]):
                raise ValueError(
                    f"sheaf stalk dim {sheaf.vertex_dims[v]} at node {v} does not "
                    f"match the cover's anchor count "
                    f"{int(cover.node_anchors[v].shape[0])}"
                )

        # Per-node data, targets and anchors.  A ``train_mask`` (from
        # ``datasets.degrade_patches``) starves selected patches of training
        # signal; their anchors are left intact, so consensus remains the only
        # channel through which such a patch can learn.
        self.X: dict[int, torch.Tensor] = {}
        self.y: dict[int, torch.Tensor] = {}
        self.A: dict[int, torch.Tensor] = {}
        for v in self.nodes:
            idx = cover.patch_indices[v]
            Xv, yv = data.X[idx], sections.targets[v]
            if sections.train_mask is not None:
                m = sections.train_mask[v]
                Xv, yv = Xv[m], yv[m]
            if yv.numel() == 0:
                raise ValueError(f"patch {v} has no training samples after masking")
            self.X[v], self.y[v] = Xv, yv
            self.A[v] = cover.node_anchors[v]

        # Atom dictionaries, initially empty: the network is grown, not sized.
        self.W: dict[int, torch.Tensor] = {
            v: torch.zeros(0, self.dim, dtype=torch.float64) for v in self.nodes
        }
        self.b: dict[int, torch.Tensor] = {
            v: torch.zeros(0, dtype=torch.float64) for v in self.nodes
        }
        self.c: dict[int, torch.Tensor] = {
            v: torch.zeros(0, dtype=torch.float64) for v in self.nodes
        }
        self.trace = FrankWolfeTrace()

    # ------------------------------------------------------------ evaluation
    def _design(self, v: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Design matrices of node ``v`` on its data points and its anchors."""
        return (
            _relu_features(self.X[v], self.W[v], self.b[v]),
            _relu_features(self.A[v], self.W[v], self.b[v]),
        )

    def predict(self, v: int, X: torch.Tensor) -> torch.Tensor:
        """Evaluate the local model ``f_v`` at arbitrary ambient points."""
        return _relu_features(X, self.W[v], self.b[v]) @ self.c[v]

    def section(self) -> dict[int, torch.Tensor]:
        """The 0-cochain ``x_v = f_v(A_v)`` induced by the current models."""
        return {v: self._design(v)[1] @ self.c[v] for v in self.nodes}

    def objective_terms(self, lam: float) -> tuple[float, float, float]:
        """``(J, data_loss, sheaf_energy)`` at the current iterate."""
        data_loss = 0.0
        for v in self.nodes:
            Phi, _ = self._design(v)
            r = Phi @ self.c[v] - self.y[v]
            data_loss += float((r * r).sum()) / (2.0 * r.numel())
        energy = float(self.sheaf.dirichlet_energy(self.section()))
        return data_loss + 0.5 * lam * energy, data_loss, energy

    def tv_norm(self) -> float:
        """Total variation ``sum_v ||mu_v||_TV = sum_v ||c_v||_1``.

        Finite because the atoms are normalised (``||w|| = 1``), so each
        ``|c_j|`` is exactly the mass the measure places on that extreme point.
        """
        return float(sum(float(self.c[v].abs().sum()) for v in self.nodes))

    def support_size(self, rel_tol: float = 1e-2) -> int:
        """Effective width: atoms whose coefficient exceeds ``rel_tol`` of the
        node's largest.

        The Neural Representer Theorem bounds the *needed* width by the number
        of data constraints; this measures the width actually used.  The gap
        between the two is the practical payoff of solving in the Banach space
        rather than in an RKHS, where the classical representer theorem yields
        a dense expansion in all ``n`` kernel terms.
        """
        total = 0
        for v in self.nodes:
            cv = self.c[v].abs()
            if cv.numel():
                total += int((cv > rel_tol * float(cv.max())).sum())
        return total

    def constraint_active(self, tol: float = 1e-6) -> int:
        """How many nodes sit on the boundary of their TV ball.

        When ``||c_v||_1 < tau`` the Banach constraint is slack and the
        corrective step reduces to unconstrained least squares on the active
        atoms -- no soft-thresholding, hence no exact zeros.  Sparsity is a
        property of the *binding* regime, so this diagnostic belongs next to
        any sparsity claim.
        """
        return sum(
            1 for v in self.nodes if float(self.c[v].abs().sum()) > self.cfg.tau - tol
        )

    def anchor_rmse(self, nodes: list[int] | None = None) -> float:
        """RMSE of the local models against the *true* section on the anchors.

        Measured on consensus probes rather than training points, so a starved
        patch is still evaluated everywhere its neighbours can see it.
        """
        nodes = self.nodes if nodes is None else nodes
        se, n = 0.0, 0
        for v in nodes:
            tgt = self.sections.anchor_targets[v]
            se += float(((self.predict(v, self.A[v]) - tgt) ** 2).sum())
            n += int(tgt.numel())
        return math.sqrt(se / max(n, 1))

    # ------------------------------------------------------------- gradients
    def _gradients(self, lam: float) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        """Frechet gradient of ``J``, split into its data and anchor parts.

        Returns ``(r, q)`` where ``r[v] = (f_v(X_v) - y_v)/n_v`` is the gradient
        density on data points and ``q[v] = lambda (L x)_v`` is its density on
        anchors.  Together they define the linear functional against which the
        LMO maximises.
        """
        r: dict[int, torch.Tensor] = {}
        for v in self.nodes:
            Phi, _ = self._design(v)
            resid = Phi @ self.c[v] - self.y[v]
            r[v] = resid / resid.numel()
        Lx = self.sheaf.apply_laplacian(self.section())
        q = {v: lam * Lx[v] for v in self.nodes}
        return r, q

    # ------------------------------------------------------------------- LMO
    def _lmo(
        self, v: int, r_v: torch.Tensor, q_v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Solve the linear minimisation oracle on node ``v`` by particle ascent.

        Maximises ``s(theta)^2`` where

            s(theta) = <r_v, phi_theta(X_v)> + <q_v, phi_theta(A_v)>,

        over ``theta = (w, b) in S^{d-1} x [-B, B]``.  Squaring removes the kink
        of ``|s|`` without moving the argmax.

        Particles are initialised with ``w`` uniform on the sphere and the
        hinge placed on a randomly chosen data point (``b = -<w, x_j>``), so
        every candidate starts active on part of the sample rather than in a
        dead region where the ReLU gradient vanishes.  Ascent is projected:
        ``w`` is renormalised to the sphere and ``b`` clamped to ``[-B, B]``
        after every step, keeping iterates in ``Theta``.

        Returns the best ``(w, b)`` and its score ``s(theta*)``.
        """
        cfg = self.cfg
        P, d = cfg.n_particles, self.dim
        Xv, Av = self.X[v], self.A[v]

        W = torch.randn(P, d, generator=self.gen, dtype=torch.float64)
        W = W / W.norm(dim=1, keepdim=True).clamp_min(1e-12)
        pick = torch.randint(0, Xv.shape[0], (P,), generator=self.gen)
        b = -(W * Xv[pick]).sum(dim=1)
        b = b.clamp(-cfg.bias_range, cfg.bias_range)

        W = W.clone().requires_grad_(True)
        b = b.clone().requires_grad_(True)
        opt = torch.optim.Adam([W, b], lr=cfg.lmo_lr)
        for _ in range(cfg.lmo_steps):
            opt.zero_grad(set_to_none=True)
            s = torch.relu(Xv @ W.T + b).T @ r_v + torch.relu(Av @ W.T + b).T @ q_v
            (-(s * s).sum()).backward()
            opt.step()
            with torch.no_grad():
                W.data /= W.data.norm(dim=1, keepdim=True).clamp_min(1e-12)
                b.data.clamp_(-cfg.bias_range, cfg.bias_range)

        with torch.no_grad():
            s = torch.relu(Xv @ W.T + b).T @ r_v + torch.relu(Av @ W.T + b).T @ q_v
            j = int(torch.argmax(s.abs()))
            return W[j].detach().clone(), b[j].detach().clone(), float(s[j])

    def _is_duplicate(self, v: int, w: torch.Tensor, b: torch.Tensor) -> bool:
        """Whether ``(w, b)`` duplicates an atom already in node ``v``'s set."""
        if self.W[v].shape[0] == 0:
            return False
        new = torch.cat([w, b.reshape(1)])
        old = torch.cat([self.W[v], self.b[v].unsqueeze(1)], dim=1)
        cos = (old @ new) / (old.norm(dim=1).clamp_min(1e-12) * new.norm().clamp_min(1e-12))
        return bool(cos.max() > self.cfg.dedup_cos)

    def _add_atom(self, v: int, w: torch.Tensor, b: torch.Tensor, c0: float) -> None:
        self.W[v] = torch.cat([self.W[v], w.reshape(1, -1)], dim=0)
        self.b[v] = torch.cat([self.b[v], b.reshape(1)], dim=0)
        self.c[v] = torch.cat([self.c[v], torch.tensor([c0], dtype=torch.float64)])

    # ------------------------------------------------- fully corrective step
    def _quadratic_model(self, lam: float) -> tuple[torch.Tensor, torch.Tensor, list[slice]]:
        """Assemble the exact Hessian and linear term of the corrective QP.

        With ``c`` the concatenation of all coefficient vectors,

            J(c) = 1/2 c^T H c - g^T c + const,
            H    = blockdiag(Phi_v^T Phi_v / n_v)  +  lambda Psi^T L Psi,
            g_v  = Phi_v^T y_v / n_v,

        where ``Psi = blockdiag(Psi_v)`` maps coefficients to the sheaf
        0-cochain.  ``H`` is symmetric PSD, so the corrective problem is a
        convex QP over a product of ``l1`` balls.
        """
        slices: list[slice] = []
        blocks_phi, blocks_psi, gs = [], [], []
        off = 0
        for v in self.nodes:
            Phi, Psi = self._design(v)
            m = Phi.shape[1]
            slices.append(slice(off, off + m))
            off += m
            n = Phi.shape[0]
            blocks_phi.append(Phi.T @ Phi / n)
            blocks_psi.append(Psi)
            gs.append(Phi.T @ self.y[v] / n)

        total = off
        H = torch.zeros(total, total, dtype=torch.float64)
        for sl, blk in zip(slices, blocks_phi):
            H[sl, sl] = blk

        # Psi as a block-diagonal map C_coeff -> C^0, then lambda Psi^T L Psi.
        Psi_full = torch.zeros(self.sheaf.dim_c0, total, dtype=torch.float64)
        for v, sl, Psi in zip(self.nodes, slices, blocks_psi):
            Psi_full[self.sheaf.vertex_slice(v), sl] = Psi
        L = self.sheaf.laplacian()
        H = H + lam * (Psi_full.T @ (L @ Psi_full))
        H = 0.5 * (H + H.T)
        return H, torch.cat(gs), slices

    def _fully_corrective(self, lam: float) -> None:
        """Re-optimise all coefficients over ``product_v { ||c_v||_1 <= tau }``.

        FISTA (Nesterov-accelerated projected gradient) on the convex QP, with
        step ``1 / lambda_max(H)`` -- the exact Lipschitz constant of the
        gradient, obtained from the assembled Hessian rather than estimated --
        and exact projection onto each node's ``l1`` ball.  Converges at
        ``O(1/k^2)``.

        Because this minimises over the whole face of the feasible set spanned
        by the active atoms, and that face contains the vanilla Frank-Wolfe
        line-search point, the fully corrective variant decreases ``J`` by at
        least as much per iteration and so inherits the ``O(1/t)`` rate.
        """
        H, g, slices = self._quadratic_model(lam)
        if H.shape[0] == 0:
            return
        lmax = float(torch.linalg.eigvalsh(H).max())
        if not math.isfinite(lmax) or lmax <= 0:
            return
        step = 1.0 / lmax

        c = torch.cat([self.c[v] for v in self.nodes])
        z, t_k = c.clone(), 1.0
        prev = 0.5 * c @ (H @ c) - g @ c
        for _ in range(self.cfg.fc_steps):
            grad = H @ z - g
            c_new = z - step * grad
            for sl in slices:
                c_new[sl] = project_l1_ball(c_new[sl], self.cfg.tau)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            z = c_new + ((t_k - 1.0) / t_next) * (c_new - c)
            c, t_k = c_new, t_next
            cur = 0.5 * c @ (H @ c) - g @ c
            if abs(float(prev - cur)) <= self.cfg.fc_tol * max(1.0, abs(float(cur))):
                prev = cur
                break
            prev = cur

        for v, sl in zip(self.nodes, slices):
            self.c[v] = c[sl].clone()

    # ------------------------------------------------------------------- fit
    def _lam_at(self, it: int, n_iter: int) -> float:
        """Annealed sheaf weight -- the imaginary-time schedule.

        Ramps ``lambda`` geometrically from ``lam_sheaf * lam_anneal`` to
        ``lam_sheaf``.  Early iterations let each node fit its own data (build
        the coproduct); later iterations enforce the gluing (impose the
        quotient), which is the resolvent counterpart of running the sheaf
        Hamiltonian for longer imaginary time.
        """
        if self.cfg.lam_anneal is None or n_iter <= 1:
            return self.cfg.lam_sheaf
        lo = self.cfg.lam_sheaf * self.cfg.lam_anneal
        if lo <= 0:
            return self.cfg.lam_sheaf
        frac = it / (n_iter - 1)
        return float(lo * (self.cfg.lam_sheaf / lo) ** frac)

    def fit(self, n_iter: int = 60, verbose: bool = False) -> FrankWolfeTrace:
        """Run continuous Frank-Wolfe, growing the network one atom per node.

        Returns the :class:`FrankWolfeTrace` of per-iteration diagnostics.  The
        recorded ``fw_gap`` is the certified bound ``J(f_t) - J* <= g_t``.

        Note on annealing
        -----------------
        When ``lam_anneal`` is set, ``trace.objective[t]`` is ``J`` evaluated at
        that iteration's ``lambda_t``, so it is a *different functional* each
        step and may increase as ``lambda`` grows.  The gap is computed at the
        same ``lambda_t``, so the certificate remains valid iteration by
        iteration, but the objective sequence is not a single descent history.
        With ``lam_anneal=None`` the objective is fixed and the fully corrective
        step makes it monotonically non-increasing (asserted in the tests).
        """
        for it in range(n_iter):
            lam = self._lam_at(it, n_iter)
            r, q = self._gradients(lam)

            gap = 0.0
            for v in self.nodes:
                Phi, Psi = self._design(v)
                # <grad_v, f_v>: the linear functional applied to the iterate.
                lin_self = float(r[v] @ (Phi @ self.c[v]) + q[v] @ (Psi @ self.c[v]))
                w, b, score = self._lmo(v, r[v], q[v])
                gap += lin_self + self.cfg.tau * abs(score)
                if not self._is_duplicate(v, w, b):
                    self._add_atom(v, w, b, 0.0)

            self._fully_corrective(lam)

            J, dl, en = self.objective_terms(lam)
            n_atoms = int(sum(self.W[v].shape[0] for v in self.nodes))
            n_active = int(sum(int((self.c[v].abs() > 1e-10).sum()) for v in self.nodes))
            self.trace.objective.append(J)
            self.trace.data_loss.append(dl)
            self.trace.sheaf_energy.append(en)
            self.trace.fw_gap.append(gap)
            self.trace.n_atoms.append(n_atoms)
            self.trace.n_active.append(n_active)
            self.trace.support.append(self.support_size())
            self.trace.lam.append(lam)
            self.trace.tv_norm.append(self.tv_norm())
            self.trace.per_node_atoms.append(
                [int(self.W[v].shape[0]) for v in self.nodes]
            )
            if verbose and (it % 10 == 0 or it == n_iter - 1):
                print(
                    f"  it {it:3d}  J={J:.6f}  data={dl:.6f}  discord={en:.6e}  "
                    f"gap={gap:.4e}  atoms={n_atoms}({n_active} active)  lam={lam:.3g}"
                )
        return self.trace

    # ------------------------------------------------------------- reporting
    def glued_prediction(self, t_query: torch.Tensor, X_query: torch.Tensor) -> torch.Tensor:
        """Partition-of-unity gluing of the local models into a global one.

        The sheaf guarantees the ``f_v`` agree on overlaps; turning them into a
        single function still requires a choice of partition of unity
        subordinate to the cover.  A smooth bump ``rho_v(t) = max(0, 1 -
        (d_v/w)^2)^2`` on the geodesic distance to the patch centre is used,
        normalised so ``sum_v rho_v = 1``.

        Note this returns the section in each patch's *own* trivialisation
        blended together; for a twisted bundle no single-valued global function
        exists, and the blend is only meaningful patch-locally.  That is the
        obstruction, not a defect of the code.
        """
        k = self.cover.n_patches
        w = self.cover.half_width
        rho = torch.zeros(k, t_query.shape[0], dtype=torch.float64)
        for v in range(k):
            cvt = float(self.cover.centers[v])
            dist = torch.abs(t_query - cvt)
            dist = torch.minimum(dist, 2.0 * math.pi - dist)
            bump = torch.clamp(1.0 - (dist / w) ** 2, min=0.0) ** 2
            rho[v] = bump
        rho = rho / rho.sum(dim=0, keepdim=True).clamp_min(1e-12)
        out = torch.zeros(t_query.shape[0], dtype=torch.float64)
        for v in range(k):
            out = out + rho[v] * self.predict(v, X_query)
        return out


# --------------------------------------------------------------------------
# Wick-rotation consistency check
# --------------------------------------------------------------------------
def resolvent_vs_semigroup(
    sheaf: CellularSheaf,
    x0: torch.Tensor,
    lam: float,
    tau: float,
) -> dict[str, float]:
    """Compare the penalty's resolvent with the Wick-rotated semigroup.

    The sheaf penalty solves ``min_x 1/2||x - x0||^2 + (lambda/2) x^T L x``,
    whose solution is the **Yosida approximation** ``(I + lambda L)^{-1} x0``.
    The imaginary-time Schroedinger flow gives ``exp(-tau L) x0``.  Both are
    approximations of the orthogonal projector onto ``ker L = H^0``, and both
    converge to it as their parameter grows.

    Returns the distance of each to the harmonic projection, and to each other,
    so the claim can be checked rather than asserted.
    """
    n = sheaf.dim_c0
    L = sheaf.laplacian()
    resolvent = torch.linalg.solve(torch.eye(n, dtype=torch.float64) + lam * L, x0)
    evals, evecs = torch.linalg.eigh(L)
    semigroup = evecs @ (torch.exp(-tau * evals.clamp_min(0.0)) * (evecs.T @ x0))
    proj = sheaf.harmonic_projection(x0)
    return {
        "resolvent_to_projection": float(torch.linalg.norm(resolvent - proj)),
        "semigroup_to_projection": float(torch.linalg.norm(semigroup - proj)),
        "resolvent_to_semigroup": float(torch.linalg.norm(resolvent - semigroup)),
        "projection_norm": float(torch.linalg.norm(proj)),
    }

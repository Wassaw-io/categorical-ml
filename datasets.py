"""
datasets.py
===========

Synthetic data on topologically non-trivial manifolds, together with the *open
cover* whose nerve becomes the base space of the cellular sheaf used in
:mod:`sheaf_topology`, and the *local trivialisations* that turn a section of a
possibly non-orientable line bundle into honest per-patch training targets.

Mathematical background
-----------------------
The framework is organised around a single categorical idea: we are given data
on a manifold ``M`` which we cannot see globally, only through a cover
``U = {U_1, ..., U_k}``.  Learning a global model is then literally a *left Kan
extension* problem -- we extend locally defined models along the inclusion of
the cover into the whole space, and the extension is characterised by a colimit
(a universal gluing).

The obstruction to that gluing is measured by sheaf cohomology.  To make the
obstruction non-vacuous we need a base space with non-trivial topology, so we
use the **trefoil knot** ``K`` in ``R^3``, the standard non-trivial embedding of
the circle ``S^1``::

    gamma(t) = ( sin t + 2 sin 2t,  cos t - 2 cos 2t,  -sin 3t ),   t in [0, 2*pi).

Two facts make this a good test bed:

1. ``gamma`` is an *embedding* of ``S^1`` into ``R^3``, so the data is
   intrinsically one dimensional but sits non-linearly in a three dimensional
   ambient space.  A learner that sees only ambient coordinates has to
   discover the intrinsic circle.
2. The **nerve** of a good cover of ``S^1`` by ``k`` overlapping arcs is the
   cycle graph ``C_k``, whose first Betti number is ``b_1(C_k) = 1``.  That
   single independent cycle is what allows a sheaf over the cover to carry
   non-trivial *monodromy*, hence a genuine cohomological obstruction.

Line bundles, trivialisations and the Cech cocycle
--------------------------------------------------
A real line bundle over ``S^1`` is classified by ``H^1(S^1; Z/2) = Z/2``: there
are exactly two, the trivial (cylinder) bundle and the Moebius bundle.  A
*section* of such a bundle is **not** a single global function.  It is a family
of local functions ``g_v : U_v -> R``, one per patch, together with transition
signs ``eps_{uv} in {+1, -1}`` such that on every overlap::

    g_v = eps_{uv} * g_u        on  U_u & U_v.

The family ``(eps_{uv})`` is a Cech 1-cocycle; the bundle is Moebius exactly
when the product of ``eps`` around the generating cycle equals ``-1``.

This distinction is the whole reason :func:`localize_section` exists.  Naively
sampling an anti-periodic function such as ``cos(t/2)`` on ``[0, 2*pi)`` and
calling it "the target" puts the sign conflict *inside* the single patch that
straddles the branch cut ``t = 0``, where no sheaf can see it and no local
model can fit it.  Placing each patch's target in that patch's own
trivialisation moves the conflict onto the *edges of the nerve*, which is
precisely where sheaf cohomology is designed to detect it.

The two experiments this enables
--------------------------------
* **Correct cocycle.**  Moebius data + sheaf carrying ``eps = -1`` on the
  wrap-around edge: the consensus constraint is satisfiable and the sheaf
  discord can be driven to zero.
* **Wrong cocycle.**  Moebius data + untwisted sheaf (``eps == +1``): going
  around the cycle forces ``g = -g``, so the discord is bounded away from zero
  by a non-trivial cohomology class.

Detecting that gap is the framework demonstrating that it *sees* topology,
rather than averaging it away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import torch

__all__ = [
    "ManifoldData",
    "PatchCover",
    "LocalSections",
    "trefoil_knot",
    "embed",
    "build_arc_cover",
    "make_dataset",
    "localize_section",
    "degrade_patches",
]

# Reference statistics for the trefoil, used so that data points and anchor
# points undergo *the same* affine ambient normalisation.  Computed from a dense
# sweep of the curve rather than from a finite sample, so the map is a fixed
# property of the manifold and not of the particular draw.
_TREFOIL_REF_T = torch.linspace(0.0, 2.0 * math.pi, 20001, dtype=torch.float64)[:-1]

TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------
# Containers
# --------------------------------------------------------------------------
@dataclass
class ManifoldData:
    """Samples drawn from a curve embedded in ``R^d``.

    Attributes
    ----------
    X:
        ``(N, d)`` ambient coordinates -- what the learner actually sees.
    y:
        ``(N,)`` targets read off the *principal branch* ``t in [0, 2*pi)``.
        For the trivial bundle this is the honest global section.  For the
        Moebius bundle no global section exists, so this array is only a
        branch: use :func:`localize_section` to obtain per-patch targets.
    t:
        ``(N,)`` intrinsic coordinate on ``S^1`` in ``[0, 2*pi)``.  Used *only*
        to build the cover and for plotting -- never fed to the model, which
        must recover the intrinsic structure from ``X`` alone.
    section:
        The lifted section ``F : R -> R``.  Periodic for the trivial bundle,
        anti-periodic (``F(s + 2*pi) = -F(s)``) for the Moebius bundle.
    anti_periodic:
        ``True`` when ``section`` is anti-periodic, i.e. the bundle is Moebius.
    """

    X: torch.Tensor
    y: torch.Tensor
    t: torch.Tensor
    name: str
    section: Callable[[torch.Tensor], torch.Tensor]
    anti_periodic: bool = False
    noise: float = 0.0

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def ambient_dim(self) -> int:
        return int(self.X.shape[1])


@dataclass
class PatchCover:
    """An open cover of ``S^1`` by arcs, plus its nerve and anchor sets.

    The nerve ``N(U)`` has one vertex per patch and one edge per non-empty
    pairwise intersection.  Restricting attention to pairwise intersections
    gives a graph, which is exactly the 1-skeleton needed for a *cellular*
    sheaf (stalks on vertices and edges only).

    Attributes
    ----------
    patch_indices:
        ``patch_indices[v]`` is a LongTensor of sample indices lying in
        ``U_v``.  Patches overlap, so these index sets are not disjoint.
    edges:
        Ordered pairs ``(u, v)`` forming the cycle.  The chosen orientation
        fixes the sign convention of the coboundary operator.
    anchors:
        ``anchors[(u, v)]`` is an ``(m, d)`` tensor of ambient points sampled
        from ``U_u & U_v``: the *consensus probes* at which neighbouring local
        models are required to agree.
    anchor_t:
        Intrinsic coordinates of the anchors, in ``[0, 2*pi)``.
    node_anchors:
        ``node_anchors[v]`` is the ``(M_v, d)`` stacked anchor matrix for node
        ``v``: the concatenation over incident edges of that edge's anchors.
    node_anchor_slices:
        ``node_anchor_slices[v][e]`` gives the row range occupied by edge
        ``e``'s anchors inside node ``v``'s stacked matrix.  Selecting that
        block *is* the concrete realisation of the restriction map
        ``F_{v |> e}``.
    centers, half_width:
        Arc geometry, retained for trivialisation bookkeeping and plotting.
    """

    patch_indices: dict[int, torch.Tensor]
    edges: list[tuple[int, int]]
    anchors: dict[tuple[int, int], torch.Tensor]
    anchor_t: dict[tuple[int, int], torch.Tensor]
    node_anchors: dict[int, torch.Tensor]
    node_anchor_slices: dict[int, dict[tuple[int, int], tuple[int, int]]] = field(
        default_factory=dict
    )
    centers: np.ndarray = field(default_factory=lambda: np.zeros(0))
    half_width: float = 0.0

    @property
    def n_patches(self) -> int:
        return len(self.patch_indices)

    def incident_edges(self, v: int) -> list[tuple[int, int]]:
        """Edges of the nerve incident to patch ``v``."""
        return [e for e in self.edges if v in e]

    def betti_numbers(self) -> tuple[int, int]:
        """Betti numbers ``(b_0, b_1)`` of the nerve graph.

        For a graph, ``b_0`` is the number of connected components and
        ``b_1 = |E| - |V| + b_0`` is the cycle rank.  For a good cover of
        ``S^1`` by ``k >= 3`` arcs the nerve is the cycle ``C_k``, so
        ``(b_0, b_1) = (1, 1)``: the nerve recovers the homotopy type of the
        circle, which is the content of the **Nerve Lemma**.
        """
        n_v = self.n_patches
        parent = list(range(n_v))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for u, v in self.edges:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
        b0 = len({find(i) for i in range(n_v)})
        b1 = len(self.edges) - n_v + b0
        return b0, b1

    def lift(self, v: int, t: torch.Tensor) -> torch.Tensor:
        """Lift intrinsic coordinates into patch ``v``'s trivialisation.

        Patch ``v`` is the arc of half-width ``half_width`` around
        ``c_v = centers[v]``.  Its trivialising chart is the *interval*
        ``[c_v - w, c_v + w]`` in ``R`` (not wrapped), and the lift sends a
        circle coordinate ``t`` to the unique representative of ``t`` in that
        interval::

            lift_v(t) = c_v + wrap_pi(t - c_v)

        where ``wrap_pi`` maps into ``(-pi, pi]``.  This is a genuine local
        homeomorphism ``U_v -> R``, i.e. a chart, and it is what makes the
        transition signs of :func:`localize_section` well defined.
        """
        c = float(self.centers[v])
        delta = torch.remainder(t - c + math.pi, TWO_PI) - math.pi
        return c + delta


@dataclass
class LocalSections:
    """Per-patch targets in local trivialisations, plus the Cech cocycle.

    Attributes
    ----------
    targets:
        ``targets[v]`` are the training targets for the samples
        ``cover.patch_indices[v]``, expressed in patch ``v``'s trivialisation.
    anchor_targets:
        ``anchor_targets[v]`` are the true section values at ``v``'s stacked
        anchors, again in ``v``'s trivialisation.  Used to report how far the
        learnt section sits from the truth on the consensus probes.
    signs:
        ``signs[e]`` is the transition sign ``eps_e in {+1, -1}`` for edge
        ``e``.  This is the Cech 1-cocycle representing the bundle.
    monodromy:
        Product of ``signs`` around the generating cycle.  ``+1`` for the
        trivial bundle, ``-1`` for the Moebius bundle.  This single number is
        the image of the bundle in ``H^1(S^1; Z/2) = Z/2``.
    """

    targets: dict[int, torch.Tensor]
    anchor_targets: dict[int, torch.Tensor]
    signs: dict[tuple[int, int], float]
    monodromy: float
    train_mask: dict[int, torch.Tensor] | None = None
    starved: frozenset[int] = frozenset()

    @property
    def is_twisted(self) -> bool:
        return self.monodromy < 0.0


# --------------------------------------------------------------------------
# Manifold
# --------------------------------------------------------------------------
def trefoil_knot(t: torch.Tensor) -> torch.Tensor:
    """Standard parametrisation of the trefoil knot ``K``.

    Returns ``(N, 3)`` ambient coordinates.  The curve is a non-trivial knot,
    hence a genuine embedding ``S^1 -> R^3`` not ambient-isotopic to the round
    circle.
    """
    x = torch.sin(t) + 2.0 * torch.sin(2.0 * t)
    y = torch.cos(t) - 2.0 * torch.cos(2.0 * t)
    z = -torch.sin(3.0 * t)
    return torch.stack([x, y, z], dim=1)


def _ambient_normaliser() -> tuple[torch.Tensor, torch.Tensor]:
    raw = trefoil_knot(_TREFOIL_REF_T)
    return raw.mean(dim=0, keepdim=True), raw.std(dim=0, keepdim=True)


_MU, _SD = _ambient_normaliser()


def embed(t: torch.Tensor, normalise: bool = True) -> torch.Tensor:
    """Embed intrinsic coordinates into normalised ambient space.

    Data points and anchor points must share one embedding, otherwise the
    restriction maps would compare models evaluated in different coordinate
    systems and the sheaf structure would be meaningless.
    """
    pts = trefoil_knot(t)
    if normalise:
        pts = (pts - _MU) / _SD
    return pts.to(torch.float64)


def _section_periodic(s: torch.Tensor) -> torch.Tensor:
    """A ``2*pi``-periodic section of the *trivial* line bundle."""
    return torch.sin(2.0 * s) + 0.5 * torch.sin(5.0 * s + 0.7)


def _section_mobius(s: torch.Tensor) -> torch.Tensor:
    """An anti-periodic section of the *Moebius* line bundle.

    ``F(s) = cos(s/2) * (1 + 0.25 sin(3s))`` satisfies ``F(s + 2*pi) = -F(s)``
    because ``cos((s + 2*pi)/2) = -cos(s/2)`` and the second factor is
    ``2*pi``-periodic.  Crucially ``F`` does **not** vanish at the branch cut
    (``F(0) = 1``, ``F(2*pi) = -1``), so the twist is a genuine discontinuity
    of magnitude 2 for any observer who insists on a single global branch --
    exactly the obstruction we want the sheaf to detect.
    """
    return torch.cos(0.5 * s) * (1.0 + 0.25 * torch.sin(3.0 * s))


def make_dataset(
    n_samples: int = 900,
    noise: float = 0.03,
    twisted: bool = False,
    seed: int = 0,
    normalise: bool = True,
) -> ManifoldData:
    """Sample the trefoil knot with a scalar target.

    Parameters
    ----------
    n_samples:
        Number of points drawn.  Sampling is stratified then jittered inside
        each cell, so every arc of the cover receives a comparable number of
        samples and the per-patch empirical risks stay on the same scale.
    noise:
        Standard deviation of additive Gaussian observation noise.
    twisted:
        If ``True`` the section is the anti-periodic (Moebius) one.
    normalise:
        Standardise ambient coordinates.  This matters for the Frank-Wolfe atom
        family, whose parameter space is ``S^{d-1} x [-B, B]``; unscaled
        coordinates would leave the bias range ``B`` ill-calibrated.
    """
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(n_samples, dtype=torch.float64) / n_samples
    jitter = (torch.rand(n_samples, generator=g, dtype=torch.float64) - 0.5) / n_samples
    t = TWO_PI * torch.remainder(base + jitter, 1.0)
    t, _ = torch.sort(t)

    section = _section_mobius if twisted else _section_periodic
    X = embed(t, normalise=normalise)
    y = section(t) + noise * torch.randn(n_samples, generator=g, dtype=torch.float64)

    return ManifoldData(
        X=X,
        y=y.to(torch.float64),
        t=t.to(torch.float64),
        name="trefoil-mobius" if twisted else "trefoil",
        section=section,
        anti_periodic=twisted,
        noise=noise,
    )


# --------------------------------------------------------------------------
# Cover construction
# --------------------------------------------------------------------------
def _circular_contains(
    t: torch.Tensor, center: float, half_width: float
) -> torch.Tensor:
    """Arc membership under the geodesic metric ``min(|a-b|, 2*pi - |a-b|)``."""
    d = torch.abs(t - center)
    d = torch.minimum(d, TWO_PI - d)
    return d <= half_width


def build_arc_cover(
    data: ManifoldData,
    n_patches: int = 6,
    overlap: float = 0.45,
    n_anchors_per_edge: int = 12,
) -> PatchCover:
    """Build a good cover of ``S^1`` by arcs and its nerve.

    Each patch ``U_v`` is the arc centred at ``2*pi*v/k`` with half-width
    ``(pi/k)*(1 + overlap)``.  Consecutive arcs intersect and, for
    ``overlap < 1``, only consecutive ones do, so the nerve is the cycle graph
    ``C_k``.

    The **anchors** on edge ``e = (u,v)`` are points sampled from the geometric
    overlap ``U_u & U_v``.  They are the finite probe set at which the two
    local models are compared: the edge stalk is ``F(e) = R^{m_e}`` with
    ``m_e`` the number of anchors, and the restriction map is
    evaluation-at-anchors.

    Raises
    ------
    ValueError
        If ``overlap`` is outside ``(0, 1)``, which would either leave gaps in
        the cover or make next-nearest patches intersect, adding chords and
        destroying the cycle structure of the nerve.
    """
    if n_patches < 3:
        raise ValueError("need at least 3 patches for a cycle nerve")
    if not (0.0 < overlap < 1.0):
        raise ValueError(
            "overlap must lie strictly in (0, 1): <= 0 leaves gaps in the "
            "cover, >= 1 makes next-nearest patches intersect so the nerve is "
            "no longer a cycle"
        )

    k = n_patches
    step = TWO_PI / k
    half_width = 0.5 * step * (1.0 + overlap)
    centers = np.array([i * step for i in range(k)], dtype=np.float64)

    patch_indices: dict[int, torch.Tensor] = {}
    for v in range(k):
        mask = _circular_contains(data.t, float(centers[v]), half_width)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            raise ValueError(f"patch {v} is empty; increase n_samples")
        patch_indices[v] = idx

    # Nerve edges: the cycle v -> v+1 (mod k).  Orientation fixed here; it sets
    # the sign convention of the coboundary operator delta.
    edges: list[tuple[int, int]] = [(v, (v + 1) % k) for v in range(k)]

    ov_half = half_width - 0.5 * step  # half-width of a consecutive overlap
    if ov_half <= 0:
        raise ValueError("overlap too small: consecutive patches do not meet")

    anchors: dict[tuple[int, int], torch.Tensor] = {}
    anchor_t: dict[tuple[int, int], torch.Tensor] = {}
    for (u, w) in edges:
        mid = centers[u] + 0.5 * step
        ts = torch.linspace(
            mid - ov_half, mid + ov_half, n_anchors_per_edge, dtype=torch.float64
        )
        ts = torch.remainder(ts, TWO_PI)
        anchors[(u, w)] = embed(ts)
        anchor_t[(u, w)] = ts

    node_anchors: dict[int, torch.Tensor] = {}
    node_anchor_slices: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}
    for v in range(k):
        blocks: list[torch.Tensor] = []
        slices: dict[tuple[int, int], tuple[int, int]] = {}
        cursor = 0
        for e in edges:
            if v in e:
                a = anchors[e]
                blocks.append(a)
                slices[e] = (cursor, cursor + a.shape[0])
                cursor += a.shape[0]
        node_anchors[v] = torch.cat(blocks, dim=0)
        node_anchor_slices[v] = slices

    return PatchCover(
        patch_indices=patch_indices,
        edges=edges,
        anchors=anchors,
        anchor_t=anchor_t,
        node_anchors=node_anchors,
        node_anchor_slices=node_anchor_slices,
        centers=centers,
        half_width=half_width,
    )


# --------------------------------------------------------------------------
# Local trivialisations and the Cech cocycle
# --------------------------------------------------------------------------
def localize_section(
    data: ManifoldData, cover: PatchCover, noise: float | None = None, seed: int = 1234
) -> LocalSections:
    """Express the section in each patch's trivialisation and extract the cocycle.

    For every patch ``v`` the training targets are ``F(lift_v(t))``, where
    ``lift_v`` is patch ``v``'s chart (see :meth:`PatchCover.lift`) and ``F``
    is the lifted section on ``R``.  Because ``lift_v`` and ``lift_u`` differ by
    a constant multiple of ``2*pi`` on a connected overlap::

        lift_v(t) - lift_u(t) = 2*pi*n_e     (constant on U_u & U_v)

    and ``F`` is either periodic or anti-periodic, the two local targets are
    related by a *sign*::

        g_v = eps_e * g_u,      eps_e = (+1)          if F is periodic,
                                eps_e = (-1)**n_e     if F is anti-periodic.

    Those ``eps_e`` form the Cech 1-cocycle of the bundle.  Their product
    around the generating cycle -- the **monodromy** -- is ``+1`` for the
    cylinder and ``-1`` for the Moebius band, and is precisely the class in
    ``H^1(S^1; Z/2) = Z/2``.

    For the standard arc cover only the wrap-around edge ``(k-1, 0)`` has
    ``n_e != 0``, so the twist is carried by a single edge, as expected for a
    cover with ``b_1 = 1``.

    Parameters
    ----------
    noise:
        Observation-noise level for the per-patch targets.  Defaults to the
        level used when the dataset was drawn.  Noise is drawn *per patch*, so
        two patches observing the same sample see independent noise -- this is
        the realistic "separately instrumented sensors" regime and prevents the
        consensus term from being trivially satisfiable.

    Returns
    -------
    LocalSections
    """
    if noise is None:
        noise = data.noise
    g = torch.Generator().manual_seed(seed)
    F = data.section

    targets: dict[int, torch.Tensor] = {}
    anchor_targets: dict[int, torch.Tensor] = {}
    for v in range(cover.n_patches):
        idx = cover.patch_indices[v]
        s = cover.lift(v, data.t[idx])
        clean = F(s)
        targets[v] = clean + noise * torch.randn(
            clean.shape, generator=g, dtype=torch.float64
        )
        # Anchor targets stay noise-free: they represent the *true* section
        # against which consensus quality is measured.
        blocks = []
        for e in cover.edges:
            if v in e:
                blocks.append(F(cover.lift(v, cover.anchor_t[e])))
        anchor_targets[v] = torch.cat(blocks, dim=0)

    signs: dict[tuple[int, int], float] = {}
    for e in cover.edges:
        u, w = e
        t_ov = cover.anchor_t[e]
        shift = cover.lift(w, t_ov) - cover.lift(u, t_ov)
        n_e = torch.round(shift / TWO_PI)
        if not torch.allclose(n_e, n_e[0].expand_as(n_e)):
            raise ValueError(
                f"overlap on edge {e} is not connected; the transition index "
                "is not constant and no Cech cocycle exists"
            )
        n = int(n_e[0].item())
        signs[e] = float((-1.0) ** n) if data.anti_periodic else 1.0

    monodromy = 1.0
    for e in cover.edges:
        monodromy *= signs[e]

    return LocalSections(
        targets=targets,
        anchor_targets=anchor_targets,
        signs=signs,
        monodromy=monodromy,
    )


def degrade_patches(
    cover: PatchCover,
    sections: LocalSections,
    patches: Iterable[int],
    keep_fraction: float = 0.06,
    seed: int = 7,
) -> LocalSections:
    """Starve selected patches of training data.

    Returns a copy of ``sections`` carrying a boolean ``train_mask`` that keeps
    only a fraction of each starved patch's samples.  Anchors are untouched:
    they are geometric consensus probes, not observations, so the *evaluation*
    of a starved patch stays fully informative even though its *training* signal
    is nearly gone.

    Why this matters
    ----------------
    With every patch richly sampled, each local Kan extension already fits its
    own data and the sheaf term is redundant -- consensus can only trade data
    fit for agreement.  The regime where local-to-global structure genuinely
    carries information is the one where some patches are under-determined.
    There the sheaf Laplacian acts as a conduit: a starved patch is pinned,
    through the shared anchors, by the extensions its well-observed neighbours
    have computed.  This is the practical content of the colimit -- the global
    object is assembled from local pieces *and* the relations between them, and
    the relations are what rescue the impoverished pieces.

    Parameters
    ----------
    keep_fraction:
        Fraction of each starved patch's samples retained (at least 4).
    """
    g = torch.Generator().manual_seed(seed)
    starved = frozenset(int(p) for p in patches)
    mask: dict[int, torch.Tensor] = {}
    for v in range(cover.n_patches):
        n = int(cover.patch_indices[v].numel())
        m = torch.ones(n, dtype=torch.bool)
        if v in starved:
            keep = max(4, int(round(keep_fraction * n)))
            sel = torch.randperm(n, generator=g)[:keep]
            m = torch.zeros(n, dtype=torch.bool)
            m[sel] = True
        mask[v] = m
    return LocalSections(
        targets=sections.targets,
        anchor_targets=sections.anchor_targets,
        signs=sections.signs,
        monodromy=sections.monodromy,
        train_mask=mask,
        starved=starved,
    )

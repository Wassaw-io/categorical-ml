"""
symbolic_proof.py
=================

MODULE 1 -- The categorical prover.

Everything the numerical machinery later assumes is established here *first*,
either symbolically (via :mod:`discopy` string diagrams and normal forms) or by
exhaustive computation on finite categories.  Nothing in this module is
decorative: each section ends in an assertion that could fail.

What is actually proved
-----------------------
1. **The rigid monoidal structure is coherent.**  Cups and caps satisfy the
   snake (zig-zag) equations, checked twice over: symbolically, by reducing the
   snake diagram to the identity with ``normal_form()``, and numerically, by
   pushing it through a ``tensor.Functor`` into matrices.  This is the
   triangle-identity half of the adjunction ``x -| x^r`` that legitimises the
   whole diagrammatic calculus.

2. **The quantum feature map is a well-formed morphism of the category of
   circuits**, and its diagram composes with its own dagger to give the kernel
   overlap ``<0| U(y)^dag U(x) |0>`` as a *scalar* -- a morphism ``I -> I`` in
   the monoidal category, which is what a number is diagrammatically.

3. **The categorical and numerical semantics agree.**  The amplitude computed
   by contracting the discopy string diagram is compared against the
   independent statevector simulator of :mod:`quantum_kernel`.  Agreement to
   machine precision means the diagrams are not a picture *of* the computation,
   they *are* the computation.

4. **The pure-state to classical-measurement transition is a functor.**  The
   CPM / doubling construction sends the pure state ``|phi(x)>`` to the
   classical distribution ``|<b|phi(x)>|^2``.  Applying discopy's ``Measure``
   channel and comparing against the Born rule verifies that the functor
   ``Q -> C`` from quantum types to classical types does what it must.

5. **The left Kan extension exists, is computed by the colimit formula, and is
   left adjoint to restriction.**  On finite categories the comma-category
   colimit is built explicitly (a coproduct followed by a quotient), and the
   defining adjunction

       Nat(Lan_K F, G)  ~=  Nat(F, G . K)

   is verified by *enumerating both hom-sets* and exhibiting the bijection
   induced by the unit.  This is the universal property that justifies calling
   the Frank-Wolfe solution in :mod:`kan_solver` a Kan extension at all.

Why this runs before any optimisation
-------------------------------------
The solver minimises a variation norm and calls the result a left Kan
extension.  That name is only earned if the universal property holds in the
finite, checkable case.  Establishing it here -- symbolically, with no floating
point in sight for the categorical part -- is the sense in which the
"categorical logic of the Neural Representer Theorem holds before any numerical
optimisation occurs".
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import numpy as np

from discopy import rigid, tensor
from discopy.drawing import Equation
from discopy.quantum import Bra, Controlled, H, Ket, Measure, Rz
from discopy.rigid import Box, Cap, Cup, Id, Ty
from discopy.tensor import Dim

from quantum_kernel import QuantumFeatureMap

__all__ = [
    "FreeCategory",
    "CatFunctor",
    "SetFunctor",
    "LeftKanExtension",
    "left_kan_extension",
    "enumerate_natural_transformations",
    "verify_kan_adjunction",
    "verify_rigid_coherence",
    "feature_map_diagram",
    "kernel_overlap_diagram",
    "verify_diagram_semantics",
    "verify_born_rule_functor",
    "ProofReport",
    "run_all",
]

TWO_PI = 2.0 * np.pi

# A morphism of a free category is a path: a tuple of generator names, read
# left to right from source to target.  The empty tuple is the identity.
Path = tuple[str, ...]


# ==========================================================================
# Part I -- finite categories, functors, and the left Kan extension
# ==========================================================================
@dataclass(frozen=True)
class FreeCategory:
    """The free category on a finite directed acyclic graph.

    Objects are the graph's vertices; morphisms ``x -> y`` are directed paths
    from ``x`` to ``y``, with composition given by concatenation and identities
    by empty paths.  Acyclicity is required and checked: a cycle would make
    hom-sets infinite and the colimit formula uncomputable.

    Freeness matters: a functor out of a free category is determined by
    arbitrary choices on the generators, with no relations to respect.  That is
    what lets :class:`CatFunctor` and :class:`SetFunctor` be specified by their
    action on generators alone.
    """

    objects: tuple[str, ...]
    generators: tuple[tuple[str, str, str], ...]  # (name, source, target)
    name: str = "C"

    def __post_init__(self) -> None:
        names = [g[0] for g in self.generators]
        if len(set(names)) != len(names):
            raise ValueError("generator names must be distinct")
        for _, s, t in self.generators:
            if s not in self.objects or t not in self.objects:
                raise ValueError("generator endpoints must be objects")
        if self._has_cycle():
            raise ValueError(
                "the generating graph has a cycle; the free category would "
                "have infinite hom-sets"
            )

    def _has_cycle(self) -> bool:
        colour: dict[str, int] = {o: 0 for o in self.objects}

        def visit(x: str) -> bool:
            colour[x] = 1
            for _, s, t in self.generators:
                if s == x:
                    if colour[t] == 1 or (colour[t] == 0 and visit(t)):
                        return True
            colour[x] = 2
            return False

        return any(colour[o] == 0 and visit(o) for o in self.objects)

    def source(self, g: str) -> str:
        return next(s for n, s, _ in self.generators if n == g)

    def target(self, g: str) -> str:
        return next(t for n, _, t in self.generators if n == g)

    def path_source(self, p: Path, default: str) -> str:
        return self.source(p[0]) if p else default

    def path_target(self, p: Path, default: str) -> str:
        return self.target(p[-1]) if p else default

    def hom(self, x: str, y: str) -> list[Path]:
        """All morphisms ``x -> y``, i.e. all directed paths, identity included."""
        out: list[Path] = []

        def walk(cur: str, acc: Path) -> None:
            if cur == y:
                out.append(acc)
            for n, s, t in self.generators:
                if s == cur:
                    walk(t, acc + (n,))

        walk(x, ())
        return out

    def compose(self, p: Path, q: Path) -> Path:
        """``q . p`` in the usual notation: do ``p`` first, then ``q``."""
        return p + q


@dataclass(frozen=True)
class CatFunctor:
    """A functor between free categories, given by its action on generators.

    ``ob`` maps objects to objects; ``ar`` maps each generator to a *path* in
    the target category.  Extension to all morphisms is concatenation, which is
    functorial precisely because the source category is free.
    """

    dom: FreeCategory
    cod: FreeCategory
    ob: dict[str, str]
    ar: dict[str, Path]
    name: str = "K"

    def __post_init__(self) -> None:
        for o in self.dom.objects:
            if self.ob[o] not in self.cod.objects:
                raise ValueError(f"functor sends {o} outside the target objects")
        for g, s, t in self.dom.generators:
            p = self.ar[g]
            src = self.cod.path_source(p, self.ob[s])
            tgt = self.cod.path_target(p, self.ob[t])
            if src != self.ob[s] or tgt != self.ob[t]:
                raise ValueError(
                    f"functor is not well typed on generator {g}: image runs "
                    f"{src} -> {tgt}, expected {self.ob[s]} -> {self.ob[t]}"
                )

    def on_path(self, p: Path) -> Path:
        out: Path = ()
        for g in p:
            out = out + self.ar[g]
        return out


@dataclass
class SetFunctor:
    """A ``Set``-valued functor on a free category.

    ``sets[x]`` is the cardinality of ``F(x)`` (elements are ``0..n-1``) and
    ``maps[g]`` is ``F(g)`` as a tuple, ``maps[g][s]`` being the image of ``s``.
    """

    cat: FreeCategory
    sets: dict[str, int]
    maps: dict[str, tuple[int, ...]]
    name: str = "F"

    def __post_init__(self) -> None:
        for g, s, t in self.cat.generators:
            f = self.maps[g]
            if len(f) != self.sets[s]:
                raise ValueError(f"F({g}) has wrong domain size")
            if any(not (0 <= i < self.sets[t]) for i in f):
                raise ValueError(f"F({g}) lands outside its codomain")

    def on_path(self, p: Path, s: int) -> int:
        for g in p:
            s = self.maps[g][s]
        return s

    def precompose(self, K: CatFunctor) -> "SetFunctor":
        """The restriction ``F . K``, i.e. ``K^*(F)``.

        This is the right adjoint of the Kan extension; the adjunction verified
        in :func:`verify_kan_adjunction` is exactly ``Lan_K -| K^*``.
        """
        sets = {a: self.sets[K.ob[a]] for a in K.dom.objects}
        maps = {}
        for g, s, _t in K.dom.generators:
            img = K.ar[g]
            maps[g] = tuple(
                self.on_path(img, i) for i in range(self.sets[K.ob[s]])
            )
        return SetFunctor(K.dom, sets, maps, name=f"{self.name}.{K.name}")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


@dataclass
class LeftKanExtension:
    """The left Kan extension ``Lan_K F : B -> Set``, plus its unit.

    Attributes
    ----------
    functor:
        The extension itself, as a :class:`SetFunctor` on ``B``.
    classes:
        ``classes[b]`` maps each triple ``(a, u, s)`` -- an element of the
        coproduct ``sum_a B(Ka, b) x F(a)`` -- to its index in the quotient.
    unit:
        ``unit[a][s]`` is ``eta_a(s) = [(a, id, s)]`` in ``Lan_K F(K a)``.  The
        unit is the comparison map that makes ``Lan_K F`` an *extension* of
        ``F`` rather than an unrelated functor.
    """

    functor: SetFunctor
    classes: dict[str, dict[tuple[str, Path, int], int]]
    unit: dict[str, tuple[int, ...]]


def left_kan_extension(
    K: CatFunctor, F: SetFunctor, name: str = "Lan_K F"
) -> LeftKanExtension:
    """Compute ``Lan_K F`` by the pointwise colimit formula.

    For each object ``b`` of ``B``,

        (Lan_K F)(b)  =  colim_{(a, u) in (K | b)} F(a)
                      =  ( sum_{a in A} B(K a, b) x F(a) ) / ~ ,

    the coend ``integral^{a} B(K a, b) . F(a)``.  The equivalence is generated
    by, for every ``h : a -> a'`` in ``A`` and every ``u' : K a' -> b``,

        (a, u' . K(h), s)  ~  (a', u', F(h)(s)) .

    Operationally this is a **coproduct followed by a quotient**: build the
    disjoint union of all triples, then fuse whatever the relations force,
    using union-find.  That is precisely what a colimit is -- take everything,
    then glue -- and it is the finite shadow of what the Frank-Wolfe solver does
    when it spawns atoms (the coproduct) and imposes sheaf consistency (the
    quotient).

    The action on a morphism ``beta : b -> b'`` is ``[(a, u, s)] |-> [(a, beta
    . u, s)]``, which is well defined on classes because the relations are
    stable under post-composition.
    """
    A, B = K.dom, K.cod

    triples: dict[str, list[tuple[str, Path, int]]] = {}
    index: dict[str, dict[tuple[str, Path, int], int]] = {}
    for b in B.objects:
        items: list[tuple[str, Path, int]] = []
        for a in A.objects:
            for u in B.hom(K.ob[a], b):
                for s in range(F.sets[a]):
                    items.append((a, u, s))
        triples[b] = items
        index[b] = {tr: i for i, tr in enumerate(items)}

    classes: dict[str, dict[tuple[str, Path, int], int]] = {}
    reps: dict[str, dict[int, int]] = {}
    sizes: dict[str, int] = {}
    for b in B.objects:
        uf = _UnionFind(len(triples[b]))
        for h, a, a2 in A.generators:
            for u2 in B.hom(K.ob[a2], b):
                for s in range(F.sets[a]):
                    left = (a, B.compose(K.ar[h], u2), s)
                    right = (a2, u2, F.maps[h][s])
                    uf.union(index[b][left], index[b][right])
        # Canonical, deterministic numbering of the quotient.
        root_to_id: dict[int, int] = {}
        cls: dict[tuple[str, Path, int], int] = {}
        for tr, i in index[b].items():
            r = uf.find(i)
            if r not in root_to_id:
                root_to_id[r] = len(root_to_id)
            cls[tr] = root_to_id[r]
        classes[b] = cls
        reps[b] = root_to_id
        sizes[b] = len(root_to_id)

    maps: dict[str, tuple[int, ...]] = {}
    for beta, b, b2 in B.generators:
        img = [0] * sizes[b]
        seen = [False] * sizes[b]
        for (a, u, s), cid in classes[b].items():
            if seen[cid]:
                continue
            target = classes[b2][(a, B.compose(u, (beta,)), s)]
            img[cid] = target
            seen[cid] = True
        maps[beta] = tuple(img)

    lan = SetFunctor(B, sizes, maps, name=name)
    unit = {
        a: tuple(classes[K.ob[a]][(a, (), s)] for s in range(F.sets[a]))
        for a in A.objects
    }
    return LeftKanExtension(functor=lan, classes=classes, unit=unit)


def enumerate_natural_transformations(
    F: SetFunctor, G: SetFunctor
) -> list[dict[str, tuple[int, ...]]]:
    """All natural transformations ``F => G`` between ``Set``-valued functors.

    A natural transformation is a family of functions ``alpha_x : F(x) ->
    G(x)`` satisfying ``alpha_y . F(h) = G(h) . alpha_x`` for every morphism
    ``h``.  On a *free* category it suffices to check the generators, since
    naturality squares paste along composition.

    The enumeration is exhaustive by design: the point is to compute the
    cardinality of a hom-set of functors, which is what the adjunction test
    compares.
    """
    if F.cat is not G.cat and F.cat != G.cat:
        raise ValueError("functors must share a domain category")
    cat = F.cat
    objs = list(cat.objects)
    choices = [
        list(itertools.product(range(G.sets[x]), repeat=F.sets[x])) for x in objs
    ]
    out: list[dict[str, tuple[int, ...]]] = []
    for combo in itertools.product(*choices):
        alpha = dict(zip(objs, combo))
        ok = True
        for h, x, y in cat.generators:
            for s in range(F.sets[x]):
                if alpha[y][F.maps[h][s]] != G.maps[h][alpha[x][s]]:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(alpha)
    return out


@dataclass
class KanAdjunctionCheck:
    """Result of verifying ``Nat(Lan_K F, G) ~= Nat(F, G . K)``."""

    n_left: int
    n_right: int
    bijective: bool
    lan_sizes: dict[str, int]
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.n_left == self.n_right and self.bijective


def verify_kan_adjunction(
    K: CatFunctor, F: SetFunctor, G: SetFunctor
) -> KanAdjunctionCheck:
    """Verify the defining adjunction of the left Kan extension.

    ``Lan_K`` is left adjoint to restriction ``K^*``, so for every ``G : B ->
    Set`` there must be a natural bijection

        Nat(Lan_K F, G)  ~=  Nat(F, G . K).

    The bijection is induced by the unit: ``alpha |-> (alpha_{K a} . eta_a)_a``.
    This function enumerates *both* hom-sets, applies that map, and checks it is
    injective -- which with equal finite cardinalities makes it a bijection.

    This is the universal property, and it is what entitles the variational
    solution in :mod:`kan_solver` to the name "left Kan extension": the free,
    least-committed extension of the data along the inclusion of the samples.
    """
    lan = left_kan_extension(K, F)
    left = enumerate_natural_transformations(lan.functor, G)
    right = enumerate_natural_transformations(F, G.precompose(K))

    images = set()
    for alpha in left:
        transported = tuple(
            tuple(alpha[K.ob[a]][lan.unit[a][s]] for s in range(F.sets[a]))
            for a in K.dom.objects
        )
        images.add(transported)
    injective = len(images) == len(left)

    # Every transported family must actually be natural for F => G.K.
    right_set = {tuple(r[a] for a in K.dom.objects) for r in right}
    lands_in_right = images <= right_set

    return KanAdjunctionCheck(
        n_left=len(left),
        n_right=len(right),
        bijective=injective and lands_in_right,
        lan_sizes=dict(lan.functor.sets),
        detail=(
            f"|Nat(Lan_K F, G)|={len(left)}  |Nat(F, G.K)|={len(right)}  "
            f"unit map injective={injective}  image natural={lands_in_right}"
        ),
    )


# ==========================================================================
# Part II -- the rigid monoidal category and its coherence
# ==========================================================================
def verify_rigid_coherence(outdir: str | None = None) -> dict[str, bool]:
    """Check the snake equations in the rigid monoidal category.

    In a rigid category every object ``x`` has a right dual ``x^r`` with unit
    ``cap : I -> x (x) x^r`` and counit ``cup : x^r (x) x -> I`` obeying the
    **triangle (zig-zag) identities**::

        (id_x (x) cup) . (cap (x) id_x)  =  id_x ,
        (cup (x) id_{x^r}) . (id_{x^r} (x) cap)  =  id_{x^r} .

    Diagrammatically: a wire that snakes can be pulled straight.  This is the
    coherence that makes string diagrams a sound calculus, so it is checked
    two independent ways -- symbolically via ``normal_form()``, and numerically
    by transporting the diagram through a ``tensor.Functor`` into matrices,
    where the snake must become an identity matrix.
    """
    x = Ty("x")
    left_snake = Id(x) @ Cap(x.r, x) >> Cup(x, x.r) @ Id(x)
    right_snake = Cap(x.r, x) @ Id(x.r) >> Id(x.r) @ Cup(x, x.r)

    sym_left = left_snake.normal_form() == Id(x)
    sym_right = right_snake.normal_form() == Id(x.r)

    Fn = tensor.Functor(
        ob={x: Dim(3)}, ar={}, dom=rigid.Category(), dtype=complex
    )
    num_left = np.allclose(np.asarray(Fn(left_snake).array), np.eye(3))
    num_right = np.allclose(np.asarray(Fn(right_snake).array), np.eye(3))

    if outdir:
        Equation(left_snake, Id(x), symbol="=").draw(
            path=os.path.join(outdir, "01_snake_equation.png"),
            figsize=(6, 2.6),
            draw_type_labels=True,
        )
    return {
        "snake_left_symbolic": bool(sym_left),
        "snake_right_symbolic": bool(sym_right),
        "snake_left_numeric": bool(num_left),
        "snake_right_numeric": bool(num_right),
    }


# ==========================================================================
# Part III -- the quantum feature map as a string diagram
# ==========================================================================
def feature_map_diagram(
    z: Sequence[float], fmap: QuantumFeatureMap, digits: int | None = None
):
    """Build ``U(z)`` as a morphism of discopy's category of circuits.

    Mirrors :meth:`quantum_kernel.QuantumFeatureMap.states` gate for gate.  The
    only translation is the angle convention: discopy parametrises ``Rz`` in
    *turns*, ``Rz_discopy(p) = diag(e^{-i pi p}, e^{i pi p})``, while the
    simulator uses radians, ``Rz(theta) = diag(e^{-i theta/2}, e^{i theta/2})``.
    Hence ``p = theta / (2 pi)``, applied here so the two agree exactly rather
    than up to convention.

    ``digits`` rounds the displayed rotation parameters.  It exists purely for
    rendering -- a diagram labelled with sixteen significant figures is
    unreadable -- and must be left at ``None`` whenever the diagram is going to
    be evaluated, since rounding the angles changes the morphism.
    """
    def _p(theta: float) -> float:
        turns = float(theta) / TWO_PI
        return round(turns, digits) if digits is not None else turns

    n = fmap.n_qubits
    Z = np.asarray(z, dtype=np.float64).reshape(1, -1)
    single, pair = fmap.angles(Z)

    def rz_layer(thetas: np.ndarray):
        circ = None
        for q in range(n):
            g = Rz(_p(thetas[q]))
            circ = g if circ is None else circ @ g
        return circ

    def h_layer():
        circ = None
        for _ in range(n):
            circ = H if circ is None else circ @ H
        return circ

    from discopy.quantum import Id as QId, qubit

    diagram = QId(qubit**n)
    for _ in range(fmap.depth):
        diagram = diagram >> h_layer()
        diagram = diagram >> rz_layer(single[0])
        for (j, k), theta in pair.items():
            cx = _cx_on(n, j, k)
            diagram = diagram >> cx
            diagram = diagram >> _rz_on(n, k, _p(theta[0]))
            diagram = diagram >> cx
    return diagram


def _rz_on(n: int, q: int, turns: float):
    """``Rz`` on wire ``q`` of ``n``, padded with identities."""
    from discopy.quantum import Id as QId, qubit

    return QId(qubit**q) @ Rz(turns) @ QId(qubit ** (n - q - 1))


def _autosize(diagram, width: float = 9.0, per_layer: float = 0.62) -> tuple[float, float]:
    """Figure size scaled to the diagram's depth.

    discopy lays boxes out one layer per row, so a fixed ``figsize`` crops deep
    circuits and wastes space on shallow ones.  Deriving the height from
    ``len(diagram)`` keeps every rendered diagram complete and evenly spaced.
    """
    return (width, max(3.0, per_layer * max(len(diagram), 1)))


def _cx_on(n: int, control: int, target: int):
    """``CX`` between arbitrary wires of an ``n``-qubit register.

    discopy's ``Controlled(X, distance=d)`` spans ``|d| + 1`` wires with the
    control on the left for ``d > 0`` and on the right for ``d < 0``, so a
    long-range CX needs no explicit swap network -- which keeps the rendered
    diagram readable and, more importantly, keeps the morphism identical to the
    permutation applied by the statevector simulator (asserted in the tests).
    """
    from discopy.quantum import Id as QId, X as XGate, qubit

    if control == target:
        raise ValueError("control and target must differ")
    lo = min(control, target)
    span = abs(target - control) + 1
    gate = Controlled(XGate, distance=target - control)
    return QId(qubit**lo) @ gate @ QId(qubit ** (n - lo - span))


def kernel_overlap_diagram(
    x: Sequence[float],
    y: Sequence[float],
    fmap: QuantumFeatureMap,
    digits: int | None = None,
):
    """The scalar diagram ``<0| U(y)^dag U(x) |0>``.

    Its domain and codomain are both the monoidal unit, so it is a *scalar* in
    the categorical sense -- a morphism ``I -> I``.  Its squared modulus is the
    quantum kernel ``K(x, y)``.  Building the kernel this way makes the
    "prepare, evolve, un-evolve, post-select" structure of a fidelity estimate a
    literal composition of diagrams.
    """
    n = fmap.n_qubits
    prep = Ket(*([0] * n))
    return (
        prep
        >> feature_map_diagram(x, fmap, digits)
        >> feature_map_diagram(y, fmap, digits).dagger()
        >> Bra(*([0] * n))
    )


def verify_diagram_semantics(
    fmap: QuantumFeatureMap, X: np.ndarray, n_pairs: int = 6
) -> dict[str, float | bool]:
    """Cross-validate the string diagram against the statevector simulator.

    Contracts the discopy diagram for ``<0|U(y)^dag U(x)|0>`` and compares its
    squared modulus with the kernel entry produced by the independent numerical
    simulator.  Agreement to machine precision is the statement that the
    categorical semantics and the operational semantics are the same map.
    """
    from quantum_kernel import quantum_kernel_matrix

    K = quantum_kernel_matrix(fmap, X)
    worst = 0.0
    for i in range(min(n_pairs, X.shape[0])):
        for j in range(min(n_pairs, X.shape[0])):
            amp = complex(np.asarray(kernel_overlap_diagram(X[i], X[j], fmap).eval().array))
            worst = max(worst, abs(abs(amp) ** 2 - K[i, j]))
    return {
        "max_abs_deviation": float(worst),
        "agrees": bool(worst < 1e-9),
        "pairs_checked": int(min(n_pairs, X.shape[0]) ** 2),
    }


def verify_born_rule_functor(
    fmap: QuantumFeatureMap,
    z: Sequence[float],
    outdir: str | None = None,
    draw_map: QuantumFeatureMap | None = None,
) -> dict[str, float | bool]:
    """Check that measurement is the functor from pure states to distributions.

    The CPM (doubling) construction sends the category of pure quantum maps to
    the category of channels; on a pure state it produces the Born
    distribution.  Composing the feature-map diagram with discopy's ``Measure``
    and comparing against ``|<b|phi(z)>|^2`` verifies that the transition from
    the quantum type ``Q`` to the classical type ``C`` is the functor it claims
    to be -- and, as a corollary, that the output is a genuine probability
    vector (non-negative, normalised).
    """
    n = fmap.n_qubits
    pure = Ket(*([0] * n)) >> feature_map_diagram(z, fmap)
    psi = np.asarray(pure.eval().array).reshape(-1)
    measured = np.asarray((pure >> Measure(n)).eval().array).reshape(-1).real

    born = np.abs(psi) ** 2
    if outdir:
        dm = draw_map or fmap
        shown = Ket(*([0] * n)) >> feature_map_diagram(z, dm, digits=3) >> Measure(n)
        shown.draw(
            path=os.path.join(outdir, "03_measurement_functor.png"),
            figsize=_autosize(shown),
        )
    return {
        "max_deviation_from_born": float(np.abs(measured - born).max()),
        "agrees": bool(np.allclose(measured, born, atol=1e-12)),
        "normalised": bool(abs(measured.sum() - 1.0) < 1e-10),
        "non_negative": bool(measured.min() > -1e-12),
    }


# ==========================================================================
# Part IV -- drawing the colimit
# ==========================================================================
def draw_kan_colimit(outdir: str) -> str:
    """Render the coequaliser presentation of the left Kan extension colimit.

    The pointwise formula ``(Lan_K F)(b) = colim_{(K | b)} F`` is a coproduct
    followed by a quotient, i.e. a coequaliser::

        sum_{h : a -> a'} B(K a', b) x F(a)  ==>  sum_a B(K a, b) x F(a)  ->  Lan_K F(b)

    the two parallel arrows being "act on the index" ``(h, u', s) |-> (u'.Kh,
    s)`` and "act on the value" ``(h, u', s) |-> (u', F(h)s)``.  The drawing
    shows those two composites side by side: the colimit is exactly the
    universal place where they become equal.
    """
    S = Ty("S")  # the indexing coproduct  sum_h B(Ka',b) x F(a)
    C = Ty("C")  # the coproduct           sum_a  B(Ka,b) x F(a)
    Lan = Ty("Lan")

    act_index = Box("u'.K(h)", S, C)
    act_value = Box("F(h)", S, C)
    coeq = Box("coeq", C, Lan)

    Equation(act_index >> coeq, act_value >> coeq, symbol="=").draw(
        path=os.path.join(outdir, "04_kan_colimit_coequaliser.png"),
        figsize=(7, 3.2),
        draw_type_labels=True,
    )
    return os.path.join(outdir, "04_kan_colimit_coequaliser.png")


# ==========================================================================
# Part V -- the orchestrated proof run
# ==========================================================================
@dataclass
class ProofReport:
    """Everything the prover established, plus the diagrams it wrote."""

    rigid: dict[str, bool] = field(default_factory=dict)
    adjunction: list[KanAdjunctionCheck] = field(default_factory=list)
    semantics: dict[str, float | bool] = field(default_factory=dict)
    born: dict[str, float | bool] = field(default_factory=dict)
    diagrams: list[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return (
            all(self.rigid.values())
            and all(c.ok for c in self.adjunction)
            and bool(self.semantics.get("agrees", False))
            and bool(self.born.get("agrees", False))
        )

    def render(self) -> str:
        lines = ["CATEGORICAL PROVER", "-" * 74]
        lines.append("  Rigid monoidal coherence (snake / triangle identities):")
        for k, v in self.rigid.items():
            lines.append(f"    {k:<28s} {'PASS' if v else 'FAIL'}")
        lines.append("  Left Kan extension adjunction  Nat(Lan_K F, G) = Nat(F, G.K):")
        for i, c in enumerate(self.adjunction):
            lines.append(
                f"    case {i}: |LHS|={c.n_left:<4d} |RHS|={c.n_right:<4d} "
                f"Lan sizes={c.lan_sizes}  {'PASS' if c.ok else 'FAIL'}"
            )
        lines.append("  Diagram semantics vs statevector simulator:")
        lines.append(
            f"    max |diagram - simulator| = {self.semantics.get('max_abs_deviation', float('nan')):.3e} "
            f"over {self.semantics.get('pairs_checked', 0)} pairs  "
            f"{'PASS' if self.semantics.get('agrees') else 'FAIL'}"
        )
        lines.append("  Measurement functor (pure state -> Born distribution):")
        lines.append(
            f"    max |Measure - |psi|^2| = {self.born.get('max_deviation_from_born', float('nan')):.3e}  "
            f"normalised={self.born.get('normalised')}  "
            f"{'PASS' if self.born.get('agrees') else 'FAIL'}"
        )
        lines.append(f"  Diagrams written: {len(self.diagrams)}")
        for p in self.diagrams:
            lines.append(f"    {p}")
        return "\n".join(lines)


def _example_categories() -> list[tuple[CatFunctor, SetFunctor, SetFunctor]]:
    """Small but non-degenerate test cases for the adjunction.

    Case 0 is a plain inclusion of a two-object chain into a longer chain --
    the shape of "extend along the inclusion of the samples into the domain".
    Case 1 has a functor that is not injective on objects, so the colimit
    genuinely fuses distinct pieces of data rather than merely relabelling them.
    """
    A = FreeCategory(("a0", "a1"), (("h", "a0", "a1"),), name="A")
    B = FreeCategory(
        ("b0", "b1", "b2"), (("g", "b0", "b1"), ("k", "b1", "b2")), name="B"
    )
    K0 = CatFunctor(A, B, {"a0": "b0", "a1": "b1"}, {"h": ("g",)}, name="K0")
    F0 = SetFunctor(A, {"a0": 2, "a1": 1}, {"h": (0, 0)}, name="F0")
    G0 = SetFunctor(B, {"b0": 2, "b1": 2, "b2": 2}, {"g": (0, 1), "k": (1, 0)}, name="G0")

    K1 = CatFunctor(A, B, {"a0": "b0", "a1": "b2"}, {"h": ("g", "k")}, name="K1")
    F1 = SetFunctor(A, {"a0": 2, "a1": 2}, {"h": (1, 0)}, name="F1")
    G1 = SetFunctor(B, {"b0": 2, "b1": 1, "b2": 2}, {"g": (0, 0), "k": (1,)}, name="G1")

    A2 = FreeCategory(("a0", "a1"), (), name="A2")
    K2 = CatFunctor(A2, B, {"a0": "b0", "a1": "b0"}, {}, name="K2")
    F2 = SetFunctor(A2, {"a0": 1, "a1": 2}, {}, name="F2")
    G2 = SetFunctor(B, {"b0": 3, "b1": 2, "b2": 1}, {"g": (0, 1, 1), "k": (0, 0)}, name="G2")

    return [(K0, F0, G0), (K1, F1, G1), (K2, F2, G2)]


def run_all(outdir: str = "outputs/diagrams", verbose: bool = True) -> ProofReport:
    """Run every symbolic check and render every diagram.

    Called by :mod:`main` *before* the numerical pipeline, so that the
    categorical scaffolding is validated before anything is optimised.
    """
    os.makedirs(outdir, exist_ok=True)
    report = ProofReport()

    report.rigid = verify_rigid_coherence(outdir)
    report.diagrams.append(os.path.join(outdir, "01_snake_equation.png"))

    for K, F, G in _example_categories():
        report.adjunction.append(verify_kan_adjunction(K, F, G))

    fmap = QuantumFeatureMap(n_qubits=3, depth=2, scale=0.9)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 3))

    # Rendering uses a depth-1 circuit with rounded angles: the point of the
    # figure is the *structure* (prepare, evolve, un-evolve, post-select), which
    # a depth-2 diagram labelled to sixteen digits obscures completely.  All
    # numerical checks below use the full-depth, unrounded map.
    shallow = QuantumFeatureMap(n_qubits=fmap.n_qubits, depth=1, scale=fmap.scale)
    fm_diag = feature_map_diagram(X[0], shallow, digits=3)
    fm_diag.draw(
        path=os.path.join(outdir, "02a_feature_map.png"), figsize=_autosize(fm_diag)
    )
    ov_diag = kernel_overlap_diagram(X[0], X[1], shallow, digits=3)
    ov_diag.draw(
        path=os.path.join(outdir, "02b_kernel_overlap.png"),
        figsize=_autosize(ov_diag, width=10.0, per_layer=0.42),
    )
    report.diagrams.append(os.path.join(outdir, "02a_feature_map.png"))
    report.diagrams.append(os.path.join(outdir, "02b_kernel_overlap.png"))

    report.semantics = verify_diagram_semantics(fmap, X, n_pairs=4)
    report.born = verify_born_rule_functor(fmap, X[0], outdir, shallow)
    report.diagrams.append(os.path.join(outdir, "03_measurement_functor.png"))
    report.diagrams.append(draw_kan_colimit(outdir))

    if verbose:
        print(report.render())
    return report

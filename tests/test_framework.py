"""
tests/test_framework.py
=======================

Verification suite for the categorical machine-learning framework.

These are *theorem checks*, not smoke tests.  Each one asserts a mathematical
statement the framework relies on, so a regression in the numerics shows up as
a violated identity rather than as a quietly worse plot:

* rigid-monoidal coherence (snake / triangle identities), symbolically and
  numerically;
* the left Kan extension adjunction ``Nat(Lan_K F, G) = Nat(F, G.K)``, by
  exhaustive enumeration, including a case computed by hand;
* Hodge theory for cellular sheaves: ``ker L = ker delta``,
  ``x^T L x = ||delta x||^2``, and the Euler-characteristic identity;
* the topological content: the nerve recovers ``S^1``, the Cech cocycle has the
  right monodromy, and the Moebius bundle has no non-zero global section;
* Wick rotation: ``exp(-tau L) -> P_{H^0}`` under the spectral-gap envelope, and
  its agreement with the resolvent (Yosida) approximation;
* convex optimisation: exact ``l1``-ball projection, and the Frank-Wolfe duality
  gap as a valid certificate ``J(f_t) - J* <= g_t``;
* quantum: kernel PSD-ness via the Schur product theorem, and exact agreement
  between the discopy string-diagram semantics and the statevector simulator.

Run with ``python -m pytest tests -q`` from the project root.
"""

from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import datasets as D
import kan_solver as KS
import quantum_kernel as QK
import sheaf_topology as ST
import symbolic_proof as SP

TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def trivial_setup():
    data = D.make_dataset(300, noise=0.02, twisted=False, seed=3)
    cover = D.build_arc_cover(data, 6, 0.45, 8)
    sec = D.localize_section(data, cover)
    sheaf = ST.consensus_sheaf(cover, sec.signs)
    return data, cover, sec, sheaf


@pytest.fixture(scope="module")
def mobius_setup():
    data = D.make_dataset(300, noise=0.02, twisted=True, seed=3)
    cover = D.build_arc_cover(data, 6, 0.45, 8)
    sec = D.localize_section(data, cover)
    return data, cover, sec


# ==========================================================================
# Part I -- the categorical prover
# ==========================================================================
class TestRigidCoherence:
    def test_snake_equations(self):
        """Both triangle identities hold symbolically and numerically."""
        res = SP.verify_rigid_coherence()
        assert all(res.values()), res


class TestKanExtension:
    def test_hand_computed_colimit(self):
        """The colimit formula matches a case worked out by hand.

        ``A = (a0 -h-> a1)``, ``B = (b0 -g-> b1 -k-> b2)``, ``K`` the inclusion
        with ``K(h) = g``, and ``F(a0) = {0,1}``, ``F(a1) = {0}``,
        ``F(h) = const 0``.  Then:

        * ``Lan(b0)``: no morphism ``b1 -> b0`` exists, so no relation applies
          and the two elements of ``F(a0)`` survive  =>  size 2.
        * ``Lan(b1)``: ``h`` relates both ``(a0, g, s)`` to ``(a1, id, 0)``, so
          all three triples collapse  =>  size 1.
        * ``Lan(b2)``: same collapse after post-composing with ``k``  =>  size 1.
        """
        A = SP.FreeCategory(("a0", "a1"), (("h", "a0", "a1"),))
        B = SP.FreeCategory(("b0", "b1", "b2"), (("g", "b0", "b1"), ("k", "b1", "b2")))
        K = SP.CatFunctor(A, B, {"a0": "b0", "a1": "b1"}, {"h": ("g",)})
        F = SP.SetFunctor(A, {"a0": 2, "a1": 1}, {"h": (0, 0)})
        lan = SP.left_kan_extension(K, F)
        assert lan.functor.sets == {"b0": 2, "b1": 1, "b2": 1}

    def test_unit_is_well_defined(self):
        """The unit ``eta_a : F(a) -> Lan_K F(K a)`` lands in the right stalk."""
        A = SP.FreeCategory(("a0", "a1"), (("h", "a0", "a1"),))
        B = SP.FreeCategory(("b0", "b1", "b2"), (("g", "b0", "b1"), ("k", "b1", "b2")))
        K = SP.CatFunctor(A, B, {"a0": "b0", "a1": "b1"}, {"h": ("g",)})
        F = SP.SetFunctor(A, {"a0": 2, "a1": 1}, {"h": (0, 0)})
        lan = SP.left_kan_extension(K, F)
        for a in A.objects:
            assert len(lan.unit[a]) == F.sets[a]
            for s in lan.unit[a]:
                assert 0 <= s < lan.functor.sets[K.ob[a]]

    def test_lan_is_a_functor(self):
        """``Lan_K F`` preserves identities and composition on all of ``B``."""
        for K, F, _G in SP._example_categories():
            lan = SP.left_kan_extension(K, F).functor
            B = K.cod
            for x in B.objects:
                # Identity: the empty path acts trivially.
                for s in range(lan.sets[x]):
                    assert lan.on_path((), s) == s
                for y in B.objects:
                    for p in B.hom(x, y):
                        # Well typed: images land in the right stalk.
                        for s in range(lan.sets[x]):
                            assert 0 <= lan.on_path(p, s) < lan.sets[y]
                        # Composition: Lan(q . p) = Lan(q) . Lan(p).
                        for z in B.objects:
                            for q in B.hom(y, z):
                                comp = B.compose(p, q)
                                for s in range(lan.sets[x]):
                                    assert lan.on_path(comp, s) == lan.on_path(
                                        q, lan.on_path(p, s)
                                    )

    def test_adjunction(self):
        """``Nat(Lan_K F, G) = Nat(F, G.K)`` for every prepared example."""
        for K, F, G in SP._example_categories():
            chk = SP.verify_kan_adjunction(K, F, G)
            assert chk.n_left == chk.n_right, chk.detail
            assert chk.bijective, chk.detail

    def test_adjunction_randomised(self):
        """The adjunction holds for randomly generated small functors."""
        rng = np.random.default_rng(11)
        A = SP.FreeCategory(("a0", "a1"), (("h", "a0", "a1"),))
        B = SP.FreeCategory(("b0", "b1"), (("g", "b0", "b1"),))
        K = SP.CatFunctor(A, B, {"a0": "b0", "a1": "b1"}, {"h": ("g",)})
        for _ in range(12):
            fa0, fa1 = int(rng.integers(1, 3)), int(rng.integers(1, 3))
            F = SP.SetFunctor(
                A, {"a0": fa0, "a1": fa1},
                {"h": tuple(int(rng.integers(0, fa1)) for _ in range(fa0))},
            )
            gb0, gb1 = int(rng.integers(1, 3)), int(rng.integers(1, 3))
            G = SP.SetFunctor(
                B, {"b0": gb0, "b1": gb1},
                {"g": tuple(int(rng.integers(0, gb1)) for _ in range(gb0))},
            )
            chk = SP.verify_kan_adjunction(K, F, G)
            assert chk.ok, chk.detail

    def test_cyclic_graph_rejected(self):
        """A cyclic generating graph has infinite hom-sets and must be refused."""
        with pytest.raises(ValueError, match="cycle"):
            SP.FreeCategory(("x", "y"), (("f", "x", "y"), ("g", "y", "x")))


class TestQuantumSemantics:
    def test_diagram_matches_simulator(self):
        """String-diagram contraction equals the statevector simulator."""
        fmap = QK.QuantumFeatureMap(3, 2, 0.7)
        rng = np.random.default_rng(5)
        X = rng.normal(size=(4, 3))
        res = SP.verify_diagram_semantics(fmap, X, n_pairs=4)
        assert res["agrees"], res

    def test_cx_matches_permutation(self):
        """discopy's long-range ``CX`` equals the simulator's permutation."""
        for n in (2, 3, 4):
            for c, t in itertools.permutations(range(n), 2):
                M = np.asarray(SP._cx_on(n, c, t).eval().array).reshape(2**n, 2**n).real
                perm = QK._cx_permutation(n, c, t)
                E = np.zeros((2**n, 2**n))
                E[perm, np.arange(2**n)] = 1.0
                assert np.allclose(M, E), (n, c, t)

    def test_born_rule_functor(self):
        """``Measure`` sends the pure state to ``|psi|^2``: the CPM functor."""
        fmap = QK.QuantumFeatureMap(3, 2, 0.7)
        res = SP.verify_born_rule_functor(fmap, np.array([0.3, -0.2, 0.5]))
        assert res["agrees"] and res["normalised"] and res["non_negative"], res


# ==========================================================================
# Part II -- topology and sheaves
# ==========================================================================
class TestTopology:
    def test_nerve_recovers_the_circle(self, trivial_setup):
        """Nerve Lemma: a good cover of ``S^1`` has ``(b_0, b_1) = (1, 1)``."""
        _, cover, _, _ = trivial_setup
        assert cover.betti_numbers() == (1, 1)
        assert len(cover.edges) == cover.n_patches

    def test_cover_actually_covers(self, trivial_setup):
        """Every sample lies in at least one patch."""
        data, cover, _, _ = trivial_setup
        seen = torch.zeros(data.n_samples, dtype=torch.long)
        for idx in cover.patch_indices.values():
            seen[idx] += 1
        assert int(seen.min()) >= 1

    def test_bad_overlap_rejected(self, trivial_setup):
        """Overlap outside ``(0,1)`` breaks the cover or the cycle structure."""
        data, _, _, _ = trivial_setup
        for bad in (0.0, 1.0, 1.5, -0.2):
            with pytest.raises(ValueError):
                D.build_arc_cover(data, 6, bad, 8)

    def test_monodromy(self, trivial_setup, mobius_setup):
        """The Cech cocycle detects which line bundle the data lives on."""
        _, _, sec, _ = trivial_setup
        _, _, sec_tw = mobius_setup
        assert sec.monodromy == pytest.approx(1.0)
        assert sec_tw.monodromy == pytest.approx(-1.0)
        assert sum(1 for v in sec_tw.signs.values() if v < 0) == 1

    def test_cocycle_relation_holds(self, mobius_setup):
        """``g_v = eps_e g_u`` on every overlap, to machine precision."""
        data, cover, sec = mobius_setup
        for e in cover.edges:
            u, v = e
            gu = data.section(cover.lift(u, cover.anchor_t[e]))
            gv = data.section(cover.lift(v, cover.anchor_t[e]))
            assert torch.allclose(gv, sec.signs[e] * gu, atol=1e-12)

    def test_section_antiperiodicity(self, mobius_setup):
        """The Moebius section satisfies ``F(s + 2pi) = -F(s)``."""
        data, _, _ = mobius_setup
        s = torch.linspace(-2.0, 4.0, 25, dtype=torch.float64)
        assert torch.allclose(data.section(s + TWO_PI), -data.section(s), atol=1e-12)


class TestSheafHodgeTheory:
    def test_laplacian_is_psd_and_symmetric(self, trivial_setup):
        _, _, _, sheaf = trivial_setup
        L = sheaf.laplacian()
        assert torch.allclose(L, L.T)
        assert float(torch.linalg.eigvalsh(L).min()) > -1e-10

    def test_quadratic_form(self, trivial_setup):
        """``x^T L x = ||delta x||^2``, so ``ker L = ker delta = H^0``."""
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(0)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        L, delta = sheaf.laplacian(), sheaf.coboundary()
        assert torch.allclose(x @ L @ x, (delta @ x).pow(2).sum())
        assert torch.allclose(sheaf.dirichlet_energy(sheaf.unpack(x)), x @ L @ x)

    def test_blockwise_laplacian_matches_matrix(self, trivial_setup):
        """The training-loop operator equals the assembled matrix."""
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(1)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        got = sheaf.pack(sheaf.apply_laplacian(sheaf.unpack(x)))
        assert torch.allclose(got, sheaf.laplacian() @ x)

    def test_euler_characteristic(self, trivial_setup):
        """``dim H^0 - dim H^1 = dim C^0 - dim C^1`` (rank-nullity, twice)."""
        _, _, _, sheaf = trivial_setup
        coh = sheaf.cohomology()
        assert coh.verify()
        assert coh.h0 - coh.h1 == coh.dim_c0 - coh.dim_c1

    def test_consensus_sheaf_is_unobstructed(self, trivial_setup):
        """Unconstrained stalks give ``H^1 = 0``: arbitrary functions always glue."""
        _, _, _, sheaf = trivial_setup
        coh = sheaf.cohomology()
        assert coh.h1 == 0
        assert coh.h0 == coh.dim_c0 - coh.dim_c1

    def test_harmonic_projection_is_a_projection(self, trivial_setup):
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(2)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        P1 = sheaf.harmonic_projection(x)
        assert torch.allclose(sheaf.harmonic_projection(P1), P1, atol=1e-10)
        assert float((sheaf.laplacian() @ P1).abs().max()) < 1e-9
        # Orthogonality of the Hodge decomposition.
        assert abs(float((x - P1) @ P1)) < 1e-9

    def test_mobius_kills_global_sections(self, trivial_setup, mobius_setup):
        """The central topological claim.

        For finite-capacity local models the twisted sheaf has ``H^0 = 0``: a
        non-orientable line bundle admits no non-zero global section, while the
        untwisted one has ``H^0`` of full basis dimension.
        """
        _, cover, sec, _ = trivial_setup
        _, cover_tw, sec_tw = mobius_setup
        for degree, expect in ((0, 1), (1, 4)):
            basis = ST.polynomial_basis(degree)
            untw = ST.capacity_restricted_sheaf(cover, sec.signs, basis=basis)
            twisted = ST.capacity_restricted_sheaf(cover_tw, sec_tw.signs, basis=basis)
            assert untw.cohomology().h0 == expect
            assert twisted.cohomology().h0 == 0

    def test_conditioning_is_reported(self, trivial_setup):
        """High-degree bases on short arcs are ill-conditioned, and say so.

        Degree-2 monomials restricted to a short arc of a 1-dimensional curve
        are genuinely near-dependent, so the numerical rank -- and any
        cohomology read off it -- is untrustworthy.  The framework must surface
        that rather than reporting a confident wrong dimension.
        """
        _, cover, sec, _ = trivial_setup
        good = ST.capacity_restricted_sheaf(cover, sec.signs, basis=ST.polynomial_basis(0))
        bad = ST.capacity_restricted_sheaf(cover, sec.signs, basis=ST.polynomial_basis(2))
        assert good.restriction_conditioning() < 10.0
        assert bad.restriction_conditioning() > 1e6


class TestWickRotation:
    def test_flow_converges_to_harmonic_space(self, trivial_setup):
        """``exp(-tau L) x -> P_{H^0} x``: imaginary time projects onto ``H^0``."""
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(4)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        flow = sheaf.wick_rotated_flow(x, tau_max=12.0, n_steps=50)
        assert torch.allclose(flow.limit, sheaf.harmonic_projection(x))
        assert float(flow.residuals[-1]) < 1e-8

    def test_energy_decreases_monotonically(self, trivial_setup):
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(5)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        flow = sheaf.wick_rotated_flow(x, tau_max=8.0, n_steps=40)
        assert bool(torch.all(flow.energies[1:] <= flow.energies[:-1] + 1e-12))

    def test_spectral_gap_bound(self, trivial_setup):
        """The decay respects ``exp(-tau*lambda_1)``."""
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(6)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        flow = sheaf.wick_rotated_flow(x, tau_max=8.0, n_steps=40)
        assert flow.bound_respected

    def test_resolvent_and_semigroup_share_a_limit(self, trivial_setup):
        """Yosida resolvent and Wick semigroup both converge to ``P_{H^0}``."""
        _, _, _, sheaf = trivial_setup
        g = torch.Generator().manual_seed(7)
        x = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
        r = KS.resolvent_vs_semigroup(sheaf, x, lam=1e8, tau=80.0)
        assert r["resolvent_to_projection"] < 1e-6
        assert r["semigroup_to_projection"] < 1e-6
        assert r["resolvent_to_semigroup"] < 1e-6


# ==========================================================================
# Part III -- convex optimisation and the Kan solver
# ==========================================================================
class TestL1Projection:
    def test_feasible_and_idempotent(self):
        g = torch.Generator().manual_seed(8)
        for _ in range(100):
            m = int(torch.randint(1, 15, (1,), generator=g))
            v = torch.randn(m, generator=g, dtype=torch.float64) * 4.0
            tau = float(torch.rand(1, generator=g)) * 3.0 + 1e-3
            p = KS.project_l1_ball(v, tau)
            assert float(p.abs().sum()) <= tau + 1e-9
            assert torch.allclose(KS.project_l1_ball(p, tau), p, atol=1e-12)

    def test_passthrough_when_feasible(self):
        v = torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64)
        assert torch.allclose(KS.project_l1_ball(v, 5.0), v)

    def test_is_the_nearest_feasible_point(self):
        """No feasible point is closer than the projection (sampled check)."""
        g = torch.Generator().manual_seed(9)
        for _ in range(30):
            m = 6
            v = torch.randn(m, generator=g, dtype=torch.float64) * 3.0
            tau = 1.0
            p = KS.project_l1_ball(v, tau)
            best = float((p - v).pow(2).sum())
            for _ in range(400):
                z = torch.randn(m, generator=g, dtype=torch.float64)
                z = KS.project_l1_ball(z, tau) * float(torch.rand(1, generator=g))
                assert float((z - v).pow(2).sum()) >= best - 1e-9


class TestKanSolver:
    @staticmethod
    @pytest.fixture(scope="class")
    def fitted():
        data = D.make_dataset(300, noise=0.02, seed=3)
        cover = D.build_arc_cover(data, 6, 0.45, 8)
        sec = D.localize_section(data, cover)
        sheaf = ST.consensus_sheaf(cover, sec.signs)
        torch.manual_seed(0)
        cfg = KS.KanSolverConfig(
            tau=2.0, lam_sheaf=1.0, lam_anneal=None, n_particles=24, lmo_steps=15, seed=0
        )
        solver = KS.SheafKanExtension(data, cover, sheaf, sec, cfg)
        trace = solver.fit(12)
        return solver, trace

    def test_quadratic_model_matches_direct_objective(self, fitted):
        """The assembled Hessian reproduces the objective exactly."""
        solver, _ = fitted
        lam = 1.0
        H, g, slices = solver._quadratic_model(lam)
        c = torch.cat([solver.c[v] for v in solver.nodes])
        const = sum(
            float((solver.y[v] ** 2).sum()) / (2.0 * solver.y[v].numel())
            for v in solver.nodes
        )
        j_quad = float(0.5 * c @ (H @ c) - g @ c + const)
        j_direct, _, _ = solver.objective_terms(lam)
        assert j_quad == pytest.approx(j_direct, abs=1e-9)
        assert torch.allclose(H, H.T)
        assert float(torch.linalg.eigvalsh(H).min()) > -1e-9

    def test_objective_decreases(self, fitted):
        _, trace = fitted
        J = np.array(trace.objective)
        assert np.all(np.diff(J) <= 1e-9), "fully corrective FW must be monotone"

    def test_duality_gap_is_a_valid_certificate(self, fitted):
        """``J(f_t) - J* <= g_t`` at every iteration.

        ``J*`` is unknown, so the best observed objective is used as a lower
        proxy: the certificate must hold against it.
        """
        _, trace = fitted
        J = np.array(trace.objective)
        G = np.array(trace.fw_gap)
        assert np.all(G >= -1e-12)
        assert np.all((J - J.min()) - G <= 1e-9)

    def test_iterates_stay_in_the_tv_ball(self, fitted):
        """Every ``||mu_v||_TV = ||c_v||_1`` respects the Banach constraint."""
        solver, _ = fitted
        for v in solver.nodes:
            assert float(solver.c[v].abs().sum()) <= solver.cfg.tau + 1e-9

    def test_representer_bound(self, fitted):
        """Atoms per node stay below the number of data constraints."""
        solver, _ = fitted
        for v in solver.nodes:
            assert solver.W[v].shape[0] <= solver.X[v].shape[0]

    def test_atoms_are_normalised(self, fitted):
        """Atom directions live on the sphere, so ``|c_j|`` is the TV mass."""
        solver, _ = fitted
        for v in solver.nodes:
            if solver.W[v].numel():
                norms = solver.W[v].norm(dim=1)
                assert torch.allclose(norms, torch.ones_like(norms), atol=1e-9)
                assert float(solver.b[v].abs().max()) <= solver.cfg.bias_range + 1e-9

    def test_sheaf_coupling_reduces_discord(self):
        """Turning the sheaf on must reduce disagreement on overlaps."""
        data = D.make_dataset(300, noise=0.02, seed=3)
        cover = D.build_arc_cover(data, 6, 0.45, 8)
        sec = D.localize_section(data, cover)
        sheaf = ST.consensus_sheaf(cover, sec.signs)
        energies = {}
        for lam in (0.0, 2.0):
            torch.manual_seed(0)
            cfg = KS.KanSolverConfig(
                tau=2.0, lam_sheaf=lam, lam_anneal=None, n_particles=24,
                lmo_steps=15, seed=0,
            )
            s = KS.SheafKanExtension(data, cover, sheaf, sec, cfg)
            energies[lam] = s.fit(12).sheaf_energy[-1]
        assert energies[2.0] < 0.1 * energies[0.0]

    def test_mismatched_sheaf_rejected(self, trivial_setup):
        """A sheaf built on a different cover must not be silently accepted."""
        data, cover, sec, _ = trivial_setup
        other = D.build_arc_cover(data, 6, 0.45, 5)  # different anchor count
        bad = ST.consensus_sheaf(other, sec.signs)
        with pytest.raises(ValueError, match="stalk dim"):
            KS.SheafKanExtension(data, cover, bad, sec, KS.KanSolverConfig())

    def test_starved_patch_masking(self, trivial_setup):
        """``degrade_patches`` really removes training rows, not anchors."""
        data, cover, sec, sheaf = trivial_setup
        deg = D.degrade_patches(cover, sec, {1}, keep_fraction=0.1)
        s = KS.SheafKanExtension(data, cover, sheaf, deg, KS.KanSolverConfig())
        assert s.X[1].shape[0] < int(cover.patch_indices[1].numel())
        assert s.X[0].shape[0] == int(cover.patch_indices[0].numel())
        assert s.A[1].shape[0] == int(cover.node_anchors[1].shape[0])


class TestObstructionIsMeasurable:
    def test_wrong_cocycle_cannot_reach_consensus(self):
        """The headline experiment, as an assertion.

        Identical Moebius data and identical solver; only the restriction-map
        signs differ.  The sheaf carrying the wrong Cech cocycle demands
        ``g = -g`` around the generating cycle, so its discord is bounded away
        from what the correct cocycle achieves.
        """
        data = D.make_dataset(300, noise=0.02, twisted=True, seed=3)
        cover = D.build_arc_cover(data, 6, 0.45, 8)
        sec = D.localize_section(data, cover)
        results = {}
        for label, signs in (
            ("correct", sec.signs),
            ("wrong", {e: 1.0 for e in cover.edges}),
        ):
            sheaf = ST.consensus_sheaf(cover, signs)
            torch.manual_seed(0)
            cfg = KS.KanSolverConfig(
                tau=2.0, lam_sheaf=1.0, lam_anneal=None, n_particles=24,
                lmo_steps=15, seed=0,
            )
            s = KS.SheafKanExtension(data, cover, sheaf, sec, cfg)
            results[label] = s.fit(14).sheaf_energy[-1]
        assert results["wrong"] > 20.0 * results["correct"]


# ==========================================================================
# Part IV -- the quantum kernel
# ==========================================================================
class TestQuantumKernel:
    @staticmethod
    @pytest.fixture(scope="class")
    def kernel():
        data = D.make_dataset(120, seed=3)
        fmap = QK.QuantumFeatureMap(3, 2, 0.25)
        return fmap, data, QK.quantum_kernel_matrix(fmap, data.X[:80])

    def test_states_are_normalised(self, kernel):
        fmap, data, _ = kernel
        psi = fmap.states(data.X[:40])
        assert np.allclose(np.linalg.norm(psi, axis=1), 1.0)

    def test_kernel_properties(self, kernel):
        """Symmetric, unit diagonal, PSD -- the last by the Schur product theorem."""
        _, _, K = kernel
        d = QK.kernel_diagnostics(K)
        assert d["symmetry_defect"] < 1e-12
        assert d["diagonal_defect"] < 1e-12
        assert d["psd"], d

    def test_schur_product_identity(self, kernel):
        """``K = G o conj(G)`` for the PSD Gram ``G`` of encoded states."""
        fmap, data, _ = kernel
        psi = fmap.states(data.X[:40])
        G = psi @ psi.conj().T
        assert np.allclose(np.abs(G) ** 2, (G * G.conj()).real)
        assert float(np.linalg.eigvalsh(G).min()) > -1e-9

    def test_rank_is_bounded_by_density_matrix_dimension(self, kernel):
        """The fidelity kernel's feature space is the space of density matrices.

        Its dimension is ``4^n``, so the Gram matrix rank cannot exceed that
        however many samples are supplied.
        """
        fmap, data, _ = kernel
        K = QK.quantum_kernel_matrix(fmap, data.X[:120])
        assert QK.kernel_diagnostics(K)["effective_rank"] <= 4**fmap.n_qubits

    def test_wrong_input_dimension_rejected(self, kernel):
        fmap, _, _ = kernel
        with pytest.raises(ValueError, match="qubits"):
            fmap.states(np.zeros((3, 5)))

    def test_exponential_concentration(self):
        """Large bandwidth concentrates off-diagonals and destroys generalisation.

        This is the documented failure mode of fidelity kernels, and the reason
        the pipeline uses a small encoding scale.  The test asserts the
        *direction* of the effect, which is what the science says.
        """
        data = D.make_dataset(200, seed=3)
        X, y = data.X, data.y
        tr, te = torch.arange(0, 200, 2), torch.arange(1, 200, 2)
        rows = QK.bandwidth_sweep(
            (0.25, 1.5), X[tr], y[tr], X[te], data.section(data.t[te]), 3, 2
        )
        narrow, wide = rows[0], rows[1]
        assert wide["offdiag_mean"] < narrow["offdiag_mean"]
        assert wide["best_rmse"] > narrow["best_rmse"]

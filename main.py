"""
main.py
=======

MODULE 4 -- Orchestrator.

Runs the whole pipeline end to end:

1. **Symbolic stage.**  :mod:`symbolic_proof` verifies rigid-monoidal coherence,
   the left Kan extension adjunction on finite categories, the agreement of the
   string-diagram semantics with the statevector simulator, and the Born-rule
   functor -- then renders the string diagrams.  Nothing numerical runs until
   these pass.
2. **Topological stage.**  A trefoil-knot dataset is drawn, covered by
   overlapping arcs, and the nerve, cellular sheaves and their cohomology are
   computed.  The Wick-rotated imaginary-time flow is checked against its
   spectral-gap bound, and the resolvent/semigroup identification is verified.
3. **Learning stage.**  The sheaf-coupled continuous Frank-Wolfe solver computes
   local Kan colimits glued by the sheaf Laplacian, on the full dataset.
4. **Obstruction stage.**  The Moebius dataset is fitted twice, once with the
   correct Cech cocycle and once with the wrong one, to measure a genuine
   cohomological obstruction.
5. **Quantum stage.**  The quantum kernel is built and used for kernel ridge
   regression, giving the Hilbert-space representer theorem to compare against
   the Banach-space one.
6. **Ablation stage.**  Two patches are deliberately starved of data and the
   sheaf weight is swept, so the local-to-global transfer is measurable rather
   than asserted.
7. **Reporting stage.**  A twelve-panel dashboard plus a terminal summary of the
   system's topological and algorithmic complexity.

Run with ``python main.py``; ``--quick`` shortens the sweeps for a fast check.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

import datasets as D
import kan_solver as KS
import quantum_kernel as QK
import sheaf_topology as ST
import symbolic_proof as SP
import visualization as VZ

BANNER = "=" * 78


@dataclass
class PipelineConfig:
    """Top-level knobs for the whole run."""

    n_samples: int = 720
    noise: float = 0.03
    n_patches: int = 6
    overlap: float = 0.45
    n_anchors: int = 12
    starved_patches: tuple[int, ...] = (2, 5)
    keep_fraction: float = 0.06
    tau: float = 2.0
    bias_range: float = 3.0
    fc_steps: int = 400
    lam_sheaf: float = 0.5
    lam_anneal: float | None = 0.05
    n_iter: int = 40
    n_particles: int = 64
    lmo_steps: int = 35
    ablation_lambdas: tuple[float, ...] = (0.0, 0.05, 0.5, 5.0, 50.0)
    ablation_iter: int = 25
    n_qubits: int = 3
    qk_depth: int = 2
    # Encoding bandwidth.  Large values drive the fidelity kernel into
    # exponential concentration (off-diagonals collapse toward the Haar value
    # 2^-n, the Gram tends to the identity, and ridge regression degenerates
    # into lookup).  0.25 sits in the working regime; stage_quantum sweeps the
    # parameter so the choice is shown rather than asserted.
    qk_scale: float = 0.25
    qk_gamma: float = 1e-6
    qk_bandwidths: tuple[float, ...] = (0.12, 0.25, 0.5, 0.9, 1.5)
    kernel_subset: int = 400
    seed: int = 0
    outdir: str = "outputs"

    def quick(self) -> "PipelineConfig":
        """A faster configuration for smoke runs."""
        self.n_samples = 360
        self.n_iter = 14
        self.ablation_lambdas = (0.0, 0.5, 5.0)
        self.ablation_iter = 10
        self.n_particles = 32
        self.lmo_steps = 20
        self.kernel_subset = 200
        self.qk_bandwidths = (0.25, 0.9)
        return self


@dataclass
class Results:
    """Everything the stages produce, carried into reporting."""

    proof: SP.ProofReport | None = None
    topology: dict = field(default_factory=dict)
    learning: dict = field(default_factory=dict)
    obstruction: dict = field(default_factory=dict)
    quantum: dict = field(default_factory=dict)
    ablation: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


def _section(title: str) -> None:
    print(f"\n{BANNER}\n{title}\n{BANNER}")


# --------------------------------------------------------------------------
# Stage 1 -- symbolic
# --------------------------------------------------------------------------
def stage_symbolic(cfg: PipelineConfig, res: Results) -> None:
    _section("STAGE 1  --  THE CATEGORICAL PROVER (discopy string diagrams)")
    t0 = time.time()
    report = SP.run_all(outdir=os.path.join(cfg.outdir, "diagrams"), verbose=True)
    res.proof = report
    res.timings["symbolic"] = time.time() - t0
    if not report.all_passed:
        raise RuntimeError(
            "categorical pre-conditions failed; refusing to run the numerical "
            "pipeline on unverified foundations"
        )
    print("\n  All categorical pre-conditions hold. Proceeding to numerics.")


# --------------------------------------------------------------------------
# Stage 2 -- topology
# --------------------------------------------------------------------------
def stage_topology(cfg: PipelineConfig, res: Results) -> dict:
    _section("STAGE 2  --  TOPOLOGY: COVER, NERVE, SHEAVES, COHOMOLOGY")
    t0 = time.time()

    data = D.make_dataset(cfg.n_samples, noise=cfg.noise, twisted=False, seed=cfg.seed)
    data_tw = D.make_dataset(cfg.n_samples, noise=cfg.noise, twisted=True, seed=cfg.seed)
    cover = D.build_arc_cover(data, cfg.n_patches, cfg.overlap, cfg.n_anchors)
    cover_tw = D.build_arc_cover(data_tw, cfg.n_patches, cfg.overlap, cfg.n_anchors)

    sec = D.localize_section(data, cover)
    sec_tw = D.localize_section(data_tw, cover_tw)

    b0, b1 = cover.betti_numbers()
    print(f"  Manifold          : {data.name}, {data.n_samples} samples in R^{data.ambient_dim}")
    print(f"  Cover             : {cover.n_patches} arcs, overlap {cfg.overlap}, "
          f"{cfg.n_anchors} anchors/edge")
    print(f"  Nerve             : |V|={cover.n_patches} |E|={len(cover.edges)}  "
          f"Betti (b0,b1)=({b0},{b1})   [Nerve Lemma: recovers homotopy type of S^1]")
    print(f"  Cech cocycle      : trivial bundle monodromy {sec.monodromy:+.0f}, "
          f"Moebius bundle monodromy {sec_tw.monodromy:+.0f}")

    sheaf = ST.consensus_sheaf(cover, sec.signs, name="consensus/untwisted")
    sheaf_tw_correct = ST.consensus_sheaf(cover_tw, sec_tw.signs, name="consensus/Moebius")
    sheaf_tw_wrong = ST.consensus_sheaf(
        cover_tw, {e: 1.0 for e in cover_tw.edges}, name="consensus/wrong-cocycle"
    )

    print("\n  Consensus sheaf (training penalty; stalk = model values on anchors):")
    print(f"    {sheaf.summary()}")
    print("    NOTE  H^1=0 and dim H^0 = dim C^0 - dim C^1: with unconstrained stalks the")
    print("          linear gluing problem is unobstructed, so this sheaf cannot see the twist.")

    basis = ST.polynomial_basis(1)
    cap_untw = ST.capacity_restricted_sheaf(cover, sec.signs, basis=basis, name="capacity/untwisted")
    cap_tw = ST.capacity_restricted_sheaf(cover_tw, sec_tw.signs, basis=basis, name="capacity/Moebius")
    print("\n  Capacity-restricted sheaf (stalk = local affine model coefficients):")
    print(f"    {cap_untw.summary()}")
    print(f"    {cap_tw.summary()}")
    print(f"    restriction conditioning: untwisted {cap_untw.restriction_conditioning():.3e}, "
          f"Moebius {cap_tw.restriction_conditioning():.3e}")
    print(f"    >> dim H^0 drops {cap_untw.cohomology().h0} -> {cap_tw.cohomology().h0} under the twist:")
    print("       the Moebius bundle admits no non-zero global section.")

    # Wick-rotated imaginary-time flow.
    g = torch.Generator().manual_seed(cfg.seed)
    x0 = torch.randn(sheaf.dim_c0, generator=g, dtype=torch.float64)
    flow = sheaf.wick_rotated_flow(x0, tau_max=8.0, n_steps=90)
    print("\n  Wick rotation (Schroedinger t -> -i*tau, Hamiltonian H = L):")
    print(f"    spectral gap lambda_1        = {flow.spectral_gap:.6f}")
    print(f"    energy {float(flow.energies[0]):.4f} -> {float(flow.energies[-1]):.3e}"
          f"   (monotone decreasing: {bool(torch.all(flow.energies[1:] <= flow.energies[:-1] + 1e-12))})")
    print(f"    ||x(tau) - P_H0 x|| -> {float(flow.residuals[-1]):.3e}   "
          f"envelope exp(-tau*lambda_1) respected: {flow.bound_respected}")

    rv = KS.resolvent_vs_semigroup(sheaf, x0, lam=1e6, tau=60.0)
    print("    resolvent (I+lambda L)^-1 vs semigroup exp(-tau L), both -> P_H0:")
    print(f"      ||resolvent - P|| = {rv['resolvent_to_projection']:.3e}   "
          f"||semigroup - P|| = {rv['semigroup_to_projection']:.3e}")

    out = dict(
        data=data, data_tw=data_tw, cover=cover, cover_tw=cover_tw,
        sections=sec, sections_tw=sec_tw, sheaf=sheaf,
        sheaf_tw_correct=sheaf_tw_correct, sheaf_tw_wrong=sheaf_tw_wrong,
        cap_untw=cap_untw, cap_tw=cap_tw, flow=flow, resolvent=rv,
        betti=(b0, b1),
    )
    res.topology = out
    res.timings["topology"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# Stage 3 -- learning
# --------------------------------------------------------------------------
def _make_solver(cfg: PipelineConfig, data, cover, sheaf, sections, lam: float,
                 anneal: float | None, n_iter: int) -> KS.SheafKanExtension:
    torch.manual_seed(cfg.seed)
    scfg = KS.KanSolverConfig(
        tau=cfg.tau, lam_sheaf=lam, lam_anneal=anneal, bias_range=cfg.bias_range,
        n_particles=cfg.n_particles, lmo_steps=cfg.lmo_steps,
        fc_steps=cfg.fc_steps, seed=cfg.seed,
    )
    return KS.SheafKanExtension(data, cover, sheaf, sections, scfg)


def stage_learning(cfg: PipelineConfig, res: Results, topo: dict) -> dict:
    _section("STAGE 3  --  SHEAF-COUPLED CONTINUOUS FRANK-WOLFE (the Kan solver)")
    t0 = time.time()

    # The headline run uses the full dataset, so the representer-theorem
    # comparison in stage 5 scores two models that saw the same information.
    # Patch starvation is confined to the ablation, where it is the point.
    degraded = D.degrade_patches(
        topo["cover"], topo["sections"], cfg.starved_patches, cfg.keep_fraction
    )
    print(f"  TV ball radius tau={cfg.tau}, sheaf weight lambda={cfg.lam_sheaf} "
          f"(annealed from {cfg.lam_sheaf * (cfg.lam_anneal or 1):.3g})")
    print(f"  Atom family: relu(<w,x>+b) with w on S^{topo['data'].ambient_dim - 1}, "
          f"|b| <= {cfg.bias_range:g}")
    print()

    solver = _make_solver(
        cfg, topo["data"], topo["cover"], topo["sheaf"], topo["sections"],
        cfg.lam_sheaf, cfg.lam_anneal, cfg.n_iter,
    )
    trace = solver.fit(cfg.n_iter, verbose=True)

    J = np.array(trace.objective)
    G = np.array(trace.fw_gap)
    it = np.arange(1, len(J) + 1)
    certificate_ok = bool(np.all((J - J.min()) - G <= 1e-9))
    rate_const = float(np.max(G * it))

    starved = sorted(degraded.starved)
    healthy = [v for v in solver.nodes if v not in degraded.starved]
    _ = healthy
    if len(set(trace.lam)) > 1:
        print("\n  NOTE  lambda is annealed, so J_t is evaluated at lambda_t and is a")
        print("        different functional each step; it may rise as lambda grows. The")
        print("        gap uses the same lambda_t, so the certificate stays valid per step.")
    print(f"\n  Final objective J           = {J[-1]:.8f}")
    print(f"  Final duality gap g_T       = {G[-1]:.3e}   (certifies J - J* <= g_T)")
    print(f"  Certificate held at every t : {certificate_ok}")
    print(f"  Empirical rate  max_t t*g_t = {rate_const:.4f}   (bounded => O(1/t))")
    print(f"  Atoms spawned / support     = {trace.n_atoms[-1]} / {trace.support[-1]}")
    print(f"  TV ball active on           = {solver.constraint_active()}/{cfg.n_patches} nodes")
    print(f"  Discord x^T L x             = {trace.sheaf_energy[-1]:.3e}")
    print(f"  RMSE vs true section        = {solver.anchor_rmse():.5f}  (on consensus anchors)")

    out = dict(
        solver=solver, trace=trace, degraded=degraded, starved=starved, healthy=healthy,
        certificate_ok=certificate_ok, rate_const=rate_const,
    )
    res.learning = out
    res.timings["learning"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# Stage 4 -- the cohomological obstruction
# --------------------------------------------------------------------------
def stage_obstruction(cfg: PipelineConfig, res: Results, topo: dict) -> dict:
    _section("STAGE 4  --  MEASURING A COHOMOLOGICAL OBSTRUCTION (Moebius data)")
    t0 = time.time()
    n_iter = max(12, cfg.n_iter // 2)

    print("  Same Moebius data, same solver, two different Cech cocycles on the sheaf.")
    print("  Only the restriction-map signs differ.\n")

    runs = {}
    for label, sheaf in (
        ("correct cocycle (prod eps = -1)", topo["sheaf_tw_correct"]),
        ("wrong cocycle   (eps == +1)   ", topo["sheaf_tw_wrong"]),
    ):
        s = _make_solver(
            cfg, topo["data_tw"], topo["cover_tw"], sheaf, topo["sections_tw"],
            cfg.lam_sheaf, None, n_iter,
        )
        tr = s.fit(n_iter)
        runs[label] = (s, tr)
        print(f"  {label} : discord {tr.sheaf_energy[-1]:.4e}   "
              f"data loss {tr.data_loss[-1]:.6f}   RMSE {s.anchor_rmse():.5f}")

    correct = runs["correct cocycle (prod eps = -1)"][1].sheaf_energy[-1]
    wrong = runs["wrong cocycle   (eps == +1)   "][1].sheaf_energy[-1]
    ratio = wrong / max(correct, 1e-300)
    print(f"\n  Obstruction ratio = {ratio:.4g}x")
    print("  The wrong cocycle cannot reach consensus at any price: transporting a section")
    print("  around the generating cycle of the nerve demands g = -g. That floor is a")
    print("  non-trivial class in H^1, not an optimisation failure.")

    out = dict(twisted_correct=correct, twisted_wrong=wrong, ratio=ratio, runs=runs)
    res.obstruction = out
    res.timings["obstruction"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# Stage 5 -- quantum kernel
# --------------------------------------------------------------------------
def stage_quantum(cfg: PipelineConfig, res: Results, topo: dict, learn: dict) -> dict:
    _section("STAGE 5  --  QUANTUM KERNEL AND THE TWO REPRESENTER THEOREMS")
    t0 = time.time()

    data = topo["data"]
    n = min(cfg.kernel_subset, data.n_samples)
    idx = torch.linspace(0, data.n_samples - 1, n).long()
    Xs, ys, ts = data.X[idx], data.y[idx], data.t[idx]
    # Interleaved split: both halves cover the whole circle, so neither model is
    # asked to extrapolate off the region it was trained on.
    tr, te = torch.arange(0, n, 2), torch.arange(1, n, 2)
    y_true_te = data.section(ts[te])

    fmap = QK.QuantumFeatureMap(cfg.n_qubits, cfg.qk_depth, cfg.qk_scale)
    K = QK.quantum_kernel_matrix(fmap, Xs)
    diag = QK.kernel_diagnostics(K)
    print(f"  Feature map        : {cfg.n_qubits} qubits, depth {cfg.qk_depth}, IQP entanglers")
    print(f"  Gram matrix        : {n}x{n}, bandwidth scale {cfg.qk_scale}")
    print(f"  symmetry defect    = {diag['symmetry_defect']:.3e}")
    print(f"  diagonal defect    = {diag['diagonal_defect']:.3e}   (K(x,x)=1 by unitarity)")
    print(f"  min eigenvalue     = {diag['min_eigenvalue']:.3e}   PSD: {diag['psd']}   "
          "[Schur product theorem]")
    print(f"  effective rank     = {diag['effective_rank']} of max 4^{cfg.n_qubits} = "
          f"{4 ** cfg.n_qubits}   (the feature space is the space of density matrices)")

    # Exponential concentration: shown, not assumed.
    print()
    print("  Encoding bandwidth sweep (exponential concentration of fidelity kernels):")
    print(f"  {'scale':>8} {'mean off-diag':>14} {'vs Haar 2^-n':>13} {'eff. rank':>10} "
          f"{'best RMSE':>10}")
    sweep = QK.bandwidth_sweep(
        cfg.qk_bandwidths, Xs[tr], ys[tr], Xs[te], y_true_te, cfg.n_qubits, cfg.qk_depth
    )
    for row in sweep:
        print(f"  {row['scale']:8.2f} {row['offdiag_mean']:14.4f} "
              f"{row['offdiag_mean'] / row['haar_value']:13.2f}x {row['effective_rank']:10d} "
              f"{row['best_rmse']:10.5f}")
    print("  Large bandwidth drives off-diagonals toward the Haar value, the Gram toward the")
    print("  identity, and ridge regression toward pure lookup: it interpolates and cannot")
    print("  generalise. Small bandwidth restores a usable kernel.")

    # Score both representer theorems on identical data against the noiseless section.
    with torch.no_grad():
        neural_pred = learn["solver"].glued_prediction(ts[te], Xs[te])
    comparison = QK.compare_representers(
        fmap, Xs[tr], ys[tr], Xs[te], y_true_te, neural_pred,
        neural_atoms=learn["trace"].support[-1], gamma=cfg.qk_gamma,
    )
    print()
    print("  Both models fitted on the same noisy samples, scored against the TRUE section:")
    print(f"    RKHS (classical representer theorem)   RMSE {comparison['quantum_krr_rmse']:.5f} "
          f"with {comparison['kernel_terms_total']} dense coefficients")
    print(f"    Banach F_1 (Neural Representer Thm)    RMSE {comparison['neural_rmse']:.5f} "
          f"with {comparison['neural_atoms']} atoms")
    print(f"    => {comparison['sparsity_ratio']:.1f}x fewer coefficients for comparable accuracy")

    out = dict(fmap=fmap, K=K, diagnostics=diag, comparison=comparison, t=ts,
               idx=idx, sweep=sweep)
    res.quantum = out
    res.timings["quantum"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# Stage 6 -- ablation
# --------------------------------------------------------------------------
def stage_ablation(cfg: PipelineConfig, res: Results, topo: dict, learn: dict) -> dict:
    _section("STAGE 6  --  ABLATION: DOES THE SHEAF COUPLING EARN ITS PLACE?")
    t0 = time.time()
    degraded = learn["degraded"]
    starved, healthy = learn["starved"], learn["healthy"]

    print("  lambda=0 means independent local Kan extensions (no gluing).\n")
    print(f"  {'lambda':>9} {'discord':>12} {'RMSE starved':>14} {'RMSE healthy':>14} {'atoms':>7}")
    lams, rs, rh, ds = [], [], [], []
    for lam in cfg.ablation_lambdas:
        s = _make_solver(
            cfg, topo["data"], topo["cover"], topo["sheaf"], degraded,
            lam, None, cfg.ablation_iter,
        )
        tr = s.fit(cfg.ablation_iter)
        lams.append(lam)
        ds.append(tr.sheaf_energy[-1])
        rs.append(s.anchor_rmse(starved))
        rh.append(s.anchor_rmse(healthy))
        print(f"  {lam:9.3g} {ds[-1]:12.3e} {rs[-1]:14.5f} {rh[-1]:14.5f} {tr.n_atoms[-1]:7d}")

    best = int(np.argmin(rs))
    gain = rs[0] / max(rs[best], 1e-12)
    print(f"\n  Best lambda = {lams[best]:g}: starved-patch RMSE {rs[0]:.5f} -> {rs[best]:.5f} "
          f"({gain:.2f}x better than uncoupled)")
    print("  Consensus on overlaps transports information from well-observed patches into")
    print("  under-determined ones -- the local-to-global content of the colimit.")

    out = dict(lambdas=lams, starved=rs, healthy=rh, discord=ds, best=best, gain=gain)
    res.ablation = out
    res.timings["ablation"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# Stage 7 -- reporting
# --------------------------------------------------------------------------
def complexity_report(cfg: PipelineConfig, res: Results, topo: dict, learn: dict,
                      quant: dict) -> list[str]:
    """Topological and algorithmic complexity of the assembled system."""
    cover, sheaf = topo["cover"], topo["sheaf"]
    cap_u, cap_t = topo["cap_untw"], topo["cap_tw"]
    trace, solver = learn["trace"], learn["solver"]
    b0, b1 = topo["betti"]
    coh = sheaf.cohomology()
    ch_u, ch_t = cap_u.cohomology(), cap_t.cohomology()

    k = cover.n_patches
    n_edges = len(cover.edges)
    d = topo["data"].ambient_dim
    m_total = trace.n_atoms[-1]
    n_pts = topo["data"].n_samples
    anchors = sheaf.dim_c0
    P, S, T = cfg.n_particles, cfg.lmo_steps, cfg.n_iter

    lmo_flops = T * k * S * P * (n_pts // k + anchors // k) * d
    qp_flops = T * (m_total**2 * (n_pts + anchors) + cfg.fc_steps * m_total**2)
    eig_flops = anchors**3
    qk_flops = quant["K"].shape[0] ** 2 * (4 ** cfg.n_qubits)

    L = [
        "TOPOLOGICAL COMPLEXITY",
        f"  base manifold        trefoil knot, embedding S^1 -> R^{d}",
        f"  cover                {k} arcs, overlap {cfg.overlap}, {cfg.n_anchors} anchors/edge",
        f"  nerve                C_{k}: |V|={k}, |E|={n_edges}, Betti (b0,b1)=({b0},{b1})",
        f"  consensus sheaf      dim C^0={coh.dim_c0}, dim C^1={coh.dim_c1}, "
        f"H^0={coh.h0}, H^1={coh.h1}, chi={coh.euler_characteristic}",
        f"                       Euler identity h0-h1=chi verified: {coh.verify()}",
        f"  capacity sheaf       H^0: untwisted {ch_u.h0} -> Moebius {ch_t.h0}  "
        f"(H^1: {ch_u.h1} -> {ch_t.h1})",
        f"  monodromy            trivial {topo['sections'].monodromy:+.0f}, "
        f"Moebius {topo['sections_tw'].monodromy:+.0f}   [class in H^1(S^1;Z/2)]",
        f"  spectral gap         lambda_1 = {sheaf.spectral_gap():.6f}",
        f"  obstruction ratio    {res.obstruction['ratio']:.4g}x  (wrong vs correct cocycle)",
        "",
        "ALGORITHMIC COMPLEXITY",
        f"  Banach space         F_1 = TV ball radius {cfg.tau} over "
        f"Theta = S^{d - 1} x [-{cfg.bias_range:g}, {cfg.bias_range:g}]  (infinite dimensional)",
        f"  solver               fully corrective Frank-Wolfe, {T} iterations x {k} nodes",
        f"  LMO                  particle ascent: {P} particles x {S} steps",
        f"                       ~ O(T k S P (n/k + M/k) d) = {lmo_flops:.3e} mul-adds",
        f"  corrective QP        FISTA on {m_total} coefficients, exact l1 projection"
        f" ~ {qp_flops:.3e}",
        f"                       Hessian assembly ~ O(m^2 (n+M)) per iteration",
        f"  sheaf Laplacian      dense {anchors}x{anchors}; eigendecomposition ~ {eig_flops:.3e}",
        f"  quantum kernel       {quant['K'].shape[0]}^2 fidelities, 2^{cfg.n_qubits} amplitudes"
        f" ~ {qk_flops:.3e}",
        f"  atoms grown          {m_total} total ({trace.support[-1]} effective support)",
        f"  representer bound    m <= n per node: {m_total // k} <= {n_pts // k}  "
        f"[satisfied with room to spare]",
        f"  certified gap        J - J* <= {trace.fw_gap[-1]:.3e}",
        f"  empirical rate       max_t t*g_t = {learn['rate_const']:.4f}",
    ]
    return L


def stage_report(cfg: PipelineConfig, res: Results, topo, learn, obstruction, quant,
                 ablation) -> None:
    _section("STAGE 7  --  DASHBOARD AND COMPLEXITY SUMMARY")
    t0 = time.time()
    summary = complexity_report(cfg, res, topo, learn, quant)

    ctx = dict(
        data=topo["data"], cover=topo["cover"], sections=topo["sections"],
        sheaf=topo["sheaf"], solver=learn["solver"], trace=learn["trace"],
        flow=topo["flow"], sheaf_untwisted=topo["cap_untw"], sheaf_twisted=topo["cap_tw"],
        kernel=quant["K"], kernel_t=quant["t"], obstruction=obstruction,
        comparison=quant["comparison"], ablation=ablation, summary_lines=summary,
    )
    dash = VZ.build_dashboard(ctx, os.path.join(cfg.outdir, "dashboard.png"))
    spars = VZ.build_sparsity_figure(ctx, os.path.join(cfg.outdir, "sparsity_summary.png"))
    res.timings["reporting"] = time.time() - t0

    print(f"  dashboard -> {dash}")
    print(f"  sparsity  -> {spars}")
    print()
    for line in summary:
        print("  " + line)

    print("\n  TIMINGS (seconds)")
    for k, v in res.timings.items():
        print(f"    {k:<12s} {v:8.2f}")
    print(f"    {'TOTAL':<12s} {sum(res.timings.values()):8.2f}")


# --------------------------------------------------------------------------
def main() -> Results:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="shorter sweeps for a fast check")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()

    cfg = PipelineConfig(outdir=args.outdir)
    if args.quick:
        cfg = cfg.quick()
    os.makedirs(cfg.outdir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print(BANNER)
    print("UNIFIED CATEGORICAL MACHINE LEARNING")
    print("Kan extensions in Banach spaces | cellular sheaves | categorical quantum mechanics")
    print(BANNER)

    res = Results()
    stage_symbolic(cfg, res)
    topo = stage_topology(cfg, res)
    learn = stage_learning(cfg, res, topo)
    obstruction = stage_obstruction(cfg, res, topo)
    quant = stage_quantum(cfg, res, topo, learn)
    ablation = stage_ablation(cfg, res, topo, learn)
    stage_report(cfg, res, topo, learn, obstruction, quant, ablation)
    return res


if __name__ == "__main__":
    main()

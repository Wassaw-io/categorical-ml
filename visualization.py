"""
visualization.py
================

MODULE 4a -- the Matplotlib dashboard.

Renders the diagnostics of the whole pipeline as one figure.  The two panels the
brief singles out are :func:`panel_convergence` / :func:`panel_spawning` (the
Kan extension converging while sparse neurons are spawned) and
:func:`panel_discord` (the sheaf Laplacian being driven to zero as local models
reach global agreement); the remaining panels supply the topological and
quantum context that makes those two readable.

Colour policy
-------------
Values are taken from the project's reference data-visualisation palette and
used in their documented roles, rather than picked by eye:

* **Line series** use categorical slots 1-4 (blue ``#2a78d6``, orange
  ``#eb6834``, aqua ``#1baf7a``, yellow ``#eda100``) in fixed order.  These are
  validated for the *adjacent* pairlist, which is what line charts use.
* **Patches** use the sequential blue ramp, not categorical hues.  The six
  patches are indexed around the circle, so they carry a natural order and
  magnitude encoding is the correct form; the ramp also sidesteps the
  all-pairs separation limit that applies to scatter-like forms.  The ordinal
  rule (nothing lighter than step 250 on a light surface) is respected.
* **Status** colours are reserved for pass/fail and obstruction markers and are
  never reused as a series colour; they always ship with a text label.

There are no dual-axis panels anywhere in this dashboard: where two quantities
of different scale matter, they get separate panels.
"""

from __future__ import annotations

import math
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

__all__ = ["PALETTE", "build_dashboard", "apply_style"]

PALETTE = {
    # Categorical slots (fixed order, adjacent-pairlist validated).
    "s1": "#2a78d6",  # blue
    "s2": "#eb6834",  # orange
    "s3": "#1baf7a",  # aqua
    "s4": "#eda100",  # yellow
    "s5": "#e87ba4",  # magenta
    "s7": "#4a3aa7",  # violet
    # Sequential blue ramp (ordinal-safe steps for a light surface).
    "seq": ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#1c5cab"],
    # Status - reserved, always paired with a label.
    "good": "#0ca30c",
    "warning": "#fab219",
    "critical": "#d03b3b",
    # Chrome and ink.
    "surface": "#fcfcfb",
    "plane": "#f9f9f7",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
}


def apply_style() -> None:
    """Recessive grid, hairline axes, ink-coloured text."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["plane"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["axis"],
            "axes.labelcolor": PALETTE["ink2"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.titlesize": 10.5,
            "axes.titleweight": "600",
            "axes.labelsize": 9,
            "axes.linewidth": 0.8,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "text.color": PALETTE["ink"],
            "font.size": 9,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
        }
    )


def _grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _seq_cmap():
    """``Blues`` with the near-white end trimmed.

    A sequential ramp is allowed to recede toward the surface only when the
    lightest step means "near zero".  Here the low end is a real value, so the
    ramp starts at a step that is still visible against ``#fcfcfb``.
    """
    from matplotlib.colors import LinearSegmentedColormap

    base = plt.get_cmap("Blues")
    return LinearSegmentedColormap.from_list("Blues_vis", base(np.linspace(0.20, 1.0, 256)))


def _patch_colour(v: int, k: int) -> str:
    ramp = PALETTE["seq"]
    return ramp[int(round(v * (len(ramp) - 1) / max(k - 1, 1)))]


# --------------------------------------------------------------------------
# Individual panels
# --------------------------------------------------------------------------
def panel_manifold(ax, data, solver) -> None:
    """The trefoil knot in ambient space, coloured by the learnt section.

    Shows what the model has to work with: a one-dimensional manifold knotted
    into ``R^3``, of which each patch sees only an arc.
    """
    X = torch_to_np(data.X)
    with torch.no_grad():
        vals = torch_to_np(solver.glued_prediction(data.t, data.X))
    sc = ax.scatter(
        X[:, 0], X[:, 1], c=vals, cmap=_seq_cmap(), s=9, linewidths=0,
        vmin=vals.min(), vmax=vals.max(),
    )
    ax.set_title("Trefoil $\\mathcal{K}\\subset\\mathbb{R}^3$ (xy projection)\ncoloured by glued section")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal", adjustable="datalim")
    _grid(ax)
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, color=PALETTE["muted"])


def panel_nerve(ax, cover, sheaf, solver) -> None:
    """The nerve of the cover as a cycle graph, edges weighted by final discord.

    The nerve is the base space of the sheaf.  Edge thickness shows where local
    models still disagree, so residual obstruction is visible as geometry.
    """
    k = cover.n_patches
    ang = np.array([2 * math.pi * i / k for i in range(k)])
    px, py = np.cos(ang), np.sin(ang)
    disc = sheaf.edge_discord(solver.section())
    vals = np.array([disc[e] for e in cover.edges])
    vmax = max(float(vals.max()), 1e-30)

    for e, val in zip(cover.edges, vals):
        u, v = e
        w = 0.8 + 5.0 * (val / vmax)
        ax.plot(
            [px[u], px[v]], [py[u], py[v]],
            color=PALETTE["s2"], linewidth=w, alpha=0.85, zorder=1,
            solid_capstyle="round",
        )
        mx, my = 0.5 * (px[u] + px[v]), 0.5 * (py[u] + py[v])
        ax.annotate(
            f"{val:.1e}", (1.16 * mx, 1.16 * my), ha="center", va="center",
            fontsize=7, color=PALETTE["ink2"],
        )
    for v in range(k):
        ax.scatter(
            px[v], py[v], s=380, color=_patch_colour(v, k), zorder=3,
            edgecolors=PALETTE["surface"], linewidths=2,
        )
        ax.annotate(
            f"$U_{v}$", (px[v], py[v]), ha="center", va="center",
            fontsize=9, color="white", zorder=4, weight="bold",
        )
    b0, b1 = cover.betti_numbers()
    ax.set_title(f"Nerve $N(\\mathcal{{U}}) = C_{k}$   ($b_0={b0}$, $b_1={b1}$)\nedge width $=$ residual discord")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")


def panel_section(ax, data, cover, solver) -> None:
    """Learnt local sections against the truth, in each patch's trivialisation.

    Each patch is drawn over its own arc only.  For the Moebius bundle the
    curves cannot be joined into one single-valued function; that failure is the
    obstruction, not a plotting artefact.
    """
    k = cover.n_patches
    with torch.no_grad():
        for v in range(k):
            idx = cover.patch_indices[v]
            tv = torch_to_np(data.t[idx])
            order = np.argsort(tv)
            tv, pred = tv[order], torch_to_np(solver.predict(v, data.X[idx]))[order]
            # The patch centred at t=0 wraps the branch cut, so its samples split
            # into two arcs at opposite ends of [0, 2*pi).  Joining them would
            # draw a chord straight across the plot; a NaN breaks the line there.
            gaps = np.nonzero(np.diff(tv) > 4.0 * cover.half_width)[0]
            if gaps.size:
                tv = np.insert(tv, gaps + 1, np.nan)
                pred = np.insert(pred, gaps + 1, np.nan)
            ax.plot(
                tv, pred, color=_patch_colour(v, k),
                linewidth=1.9, zorder=3, solid_capstyle="round",
            )
    s_dense = np.linspace(0, 2 * math.pi, 900)
    truth = torch_to_np(data.section(torch.tensor(s_dense, dtype=torch.float64)))
    ax.plot(
        s_dense, truth, color=PALETTE["muted"], linewidth=1.4,
        linestyle=(0, (4, 3)), zorder=2, label="true section (principal branch)",
    )
    ax.set_title("Local sections $f_v$ in patch trivialisations")
    ax.set_xlabel("intrinsic coordinate $t$")
    ax.set_ylabel("value")
    ax.set_xlim(0, 2 * math.pi)
    _grid(ax)
    handles = [
        Line2D([], [], color=PALETTE["seq"][3], lw=2, label="local models $f_v$"),
        Line2D([], [], color=PALETTE["muted"], lw=1.4, ls=(0, (4, 3)), label="true section"),
    ]
    ax.legend(handles=handles, loc="upper right")


def panel_convergence(ax, trace) -> None:
    """(a) Frank-Wolfe convergence with its certified duality gap.

    The gap is a genuine upper bound on ``J(f_t) - J*`` by convexity, so the two
    curves together bracket the optimum.  The ``O(1/t)`` reference line is the
    classical Frank-Wolfe rate.  All three quantities are losses on one log
    axis -- no second scale.
    """
    it = np.arange(1, len(trace.objective) + 1)
    J = np.array(trace.objective)
    G = np.array(trace.fw_gap)
    ax.semilogy(it, J, color=PALETTE["s1"], label="objective $J(f_t)$", zorder=3)
    ax.semilogy(it, G, color=PALETTE["s2"], label="FW duality gap $g_t$", zorder=3)
    ref = G[0] / it
    ax.semilogy(
        it, ref, color=PALETTE["muted"], linewidth=1.3, linestyle=(0, (4, 3)),
        label="$O(1/t)$ reference", zorder=2,
    )
    ax.set_title("(a) Kan extension converges\ncertificate: $J(f_t)-J^\\star \\leq g_t$")
    ax.set_xlabel("Frank-Wolfe iteration $t$")
    ax.set_ylabel("value (log)")
    _grid(ax)
    ax.legend(loc="upper right")
    if len(set(trace.lam)) > 1:
        # Under annealing J_t is evaluated at lambda_t, so it is a *different*
        # functional each step and may tick upward as lambda grows.  The gap is
        # computed at the same lambda_t, so the certificate stays valid
        # iteration by iteration -- but the curve is not one descent history.
        ax.annotate(
            "$\\lambda$ annealed: $J_t$ is evaluated at $\\lambda_t$,\n"
            "so the curve is not a single fixed objective",
            (0.02, 0.03), xycoords="axes fraction", ha="left", va="bottom",
            fontsize=7.5, color=PALETTE["muted"],
        )


def panel_spawning(ax, trace) -> None:
    """(a) Sparse neurons being spawned, one extreme point per node per step.

    ``atoms`` is the dictionary the solver has grown; ``support`` counts those
    carrying non-negligible mass.  Both are counts, so they share an axis.  The
    Neural Representer Theorem bounds the needed width by the number of data
    constraints; the realised width sits far below it.
    """
    it = np.arange(1, len(trace.n_atoms) + 1)
    ax.plot(it, trace.n_atoms, color=PALETTE["s1"], label="atoms spawned", zorder=3)
    ax.plot(
        it, trace.support, color=PALETTE["s3"], label="effective support ($>1\\%$)",
        zorder=3,
    )
    ax.fill_between(it, trace.support, trace.n_atoms, color=PALETTE["s1"], alpha=0.10, zorder=1)
    ax.set_title("(a) ReLU extreme points spawned\nTV ball geometry prunes the rest")
    ax.set_xlabel("Frank-Wolfe iteration $t$")
    ax.set_ylabel("number of atoms")
    _grid(ax)
    ax.legend(loc="upper left")


def panel_discord(ax, trace, floor: float | None = None) -> None:
    """(b) The sheaf Laplacian being minimised: local models reaching agreement.

    Plots the Dirichlet energy ``x^T L x``, i.e. the total squared disagreement
    on overlaps.  Zero means the section is a global section -- an element of
    ``H^0``.  The annealed ``lambda`` schedule is *stated in the title* rather
    than drawn on a second axis.
    """
    it = np.arange(1, len(trace.sheaf_energy) + 1)
    E = np.maximum(np.array(trace.sheaf_energy), 1e-300)
    ax.semilogy(it, E, color=PALETTE["s3"], label="discord $x^\\top L x$", zorder=3)
    if floor is not None and floor > 0:
        ax.axhline(
            floor, color=PALETTE["critical"], linewidth=1.5, linestyle=(0, (5, 3)), zorder=2,
        )
        ax.annotate(
            "cohomological floor (wrong cocycle)", (0.98, floor), xycoords=("axes fraction", "data"),
            ha="right", va="bottom", fontsize=7.5, color=PALETTE["critical"],
        )
    lam0, lam1 = trace.lam[0], trace.lam[-1]
    ax.set_title(
        "(b) Sheaf Laplacian minimised\n"
        f"$\\lambda$ annealed ${lam0:.3g}\\rightarrow{lam1:.3g}$ (imaginary time)"
    )
    ax.set_xlabel("Frank-Wolfe iteration $t$")
    ax.set_ylabel("Dirichlet energy (log)")
    _grid(ax)
    ax.legend(loc="upper right")


def panel_wick(ax, flow) -> None:
    """Imaginary-time flow ``exp(-tau L)`` converging to the harmonic space.

    The measured distance to ``P_{H^0} x`` must sit under the spectral-gap
    envelope ``exp(-tau*lambda_1)||x - Px||``; the panel shows both so the
    bound is visibly respected rather than merely claimed.
    """
    taus = torch_to_np(flow.taus)
    res = np.maximum(torch_to_np(flow.residuals), 1e-300)
    bnd = np.maximum(torch_to_np(flow.bound), 1e-300)
    # The envelope is drawn first and thick: the consensus sheaf has spectrum
    # {0, lambda_1}, so every non-harmonic mode decays at exactly lambda_1 and
    # the bound is *attained*.  The two curves then coincide, and a thin overlay
    # would be invisible rather than reassuring.
    ax.semilogy(
        taus, bnd, color=PALETTE["s4"], linewidth=5.5, alpha=0.6,
        solid_capstyle="round", zorder=2,
        label="$e^{-\\tau\\lambda_1}\\|x-P_{H^0}x\\|$ (bound)",
    )
    ax.semilogy(
        taus, res, color=PALETTE["s1"], linewidth=1.8, zorder=3,
        label="$\\|e^{-\\tau L}x - P_{H^0}x\\|$ (measured)",
    )
    ok = "respected" if flow.bound_respected else "VIOLATED"
    tight = float(np.max(res / np.maximum(bnd, 1e-300)))
    ax.set_title(
        "Wick-rotated flow $\\to$ ground state $H^0$\n"
        f"$\\lambda_1={flow.spectral_gap:.3f}$, bound {ok} (attained: ratio {tight:.3f})"
    )
    ax.set_xlabel("imaginary time $\\tau$")
    ax.set_ylabel("distance to $H^0$ (log)")
    _grid(ax)
    ax.legend(loc="upper right")


def panel_spectrum(ax, sheaf_untw, sheaf_tw) -> None:
    """Sheaf Laplacian spectra for the two cocycles.

    The number of zero eigenvalues is ``dim H^0``.  Comparing the untwisted and
    twisted capacity-restricted sheaves shows the twist removing global sections
    outright.
    """
    for sh, colour, label in (
        (sheaf_untw, PALETTE["s1"], "untwisted ($\\varepsilon\\equiv+1$)"),
        (sheaf_tw, PALETTE["s2"], "Moebius ($\\prod\\varepsilon=-1$)"),
    ):
        ev = torch_to_np(sh.spectrum())
        ax.plot(np.arange(len(ev)), np.maximum(ev, 1e-18), marker="o", markersize=4,
                color=colour, label=label, zorder=3, linewidth=1.6)
    ax.set_yscale("log")
    ax.set_title("Sheaf Laplacian spectrum\n#(zero modes) $= \\dim H^0$")
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("$\\lambda_i$ (log)")
    _grid(ax)
    ax.legend(loc="lower right")


def panel_kernel(ax, K) -> None:
    """Quantum kernel Gram matrix on points ordered by intrinsic coordinate.

    Sequential encoding: one hue, light to dark, magnitude only.  Band structure
    along the diagonal shows the fidelity kernel resolving the circle.
    """
    im = ax.imshow(K, cmap=_seq_cmap(), origin="lower", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_title("Quantum kernel $K(x,y)=|\\langle\\phi(y)|\\phi(x)\\rangle|^2$\npoints ordered by $t$")
    ax.set_xlabel("sample index (by $t$)")
    ax.set_ylabel("sample index (by $t$)")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, color=PALETTE["muted"])


def panel_obstruction(ax, results) -> None:
    """The topological obstruction, measured.

    Final discord for the Moebius data under the correct cocycle versus the
    untwisted one.  The bar that will not go to zero is a non-trivial class in
    ``H^1``; the annotation names the ratio.
    """
    labels = ["correct cocycle\n$\\prod\\varepsilon=-1$", "wrong cocycle\n$\\varepsilon\\equiv+1$"]
    vals = [max(results["twisted_correct"], 1e-300), max(results["twisted_wrong"], 1e-300)]
    colours = [PALETTE["s1"], PALETTE["critical"]]
    bars = ax.bar(labels, vals, color=colours, width=0.55, zorder=3)
    ax.set_yscale("log")
    for b, v in zip(bars, vals):
        ax.annotate(
            f"{v:.2e}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
            fontsize=8, color=PALETTE["ink2"], xytext=(0, 3), textcoords="offset points",
        )
    ratio = vals[1] / max(vals[0], 1e-300)
    ax.set_title(f"Cohomological obstruction on Moebius data\nwrong cocycle is ${ratio:.3g}\\times$ worse")
    ax.set_ylabel("final discord $x^\\top L x$ (log)")
    _grid(ax, axis="y")


def panel_representers(ax, comparison) -> None:
    """Hilbert vs Banach: how many coefficients each representer theorem needs.

    The RKHS solution is dense in the ``n`` training points; the ``F_1``
    solution is a sum of ``m`` atoms.  Both bars are counts of coefficients, one
    axis, direct labels.
    """
    labels = [
        "RKHS (quantum kernel)\nclassical representer thm",
        "Banach $\\mathcal{F}_1$ (ReLU atoms)\nneural representer thm",
    ]
    vals = [comparison["kernel_terms_total"], comparison["neural_atoms"]]
    bars = ax.bar(labels, vals, color=[PALETTE["s5"], PALETTE["s1"]], width=0.55, zorder=3)
    for b, v in zip(bars, vals):
        ax.annotate(
            f"{v:,}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
            fontsize=9, color=PALETTE["ink2"], xytext=(0, 3), textcoords="offset points",
        )
    ax.set_title(
        "Representer theorems compared\n"
        f"dense $n$ vs sparse $m$: ${comparison['sparsity_ratio']:.1f}\\times$ fewer coefficients"
    )
    ax.set_ylabel("coefficients required")
    _grid(ax, axis="y")


def panel_ablation(ax, lambdas, rmse_starved, rmse_healthy) -> None:
    """Local-to-global transfer: accuracy on starved patches against ``lambda``.

    With ``lambda = 0`` each patch computes its own Kan extension and a starved
    patch has nothing to learn from.  Coupling through the sheaf lets
    well-observed neighbours pin it down.  Both series are RMSEs, one axis.
    """
    ax.plot(lambdas, rmse_starved, marker="o", markersize=5, color=PALETTE["s2"],
            label="starved patches", zorder=3)
    ax.plot(lambdas, rmse_healthy, marker="s", markersize=5, color=PALETTE["s1"],
            label="well-observed patches", zorder=3)
    best = int(np.argmin(rmse_starved))
    ax.annotate(
        f"best $\\lambda={lambdas[best]:g}$",
        (lambdas[best], rmse_starved[best]),
        xytext=(10, 26), textcoords="offset points", fontsize=8, color=PALETTE["ink2"],
        arrowprops=dict(arrowstyle="-", color=PALETTE["muted"], lw=0.8),
    )
    ax.set_xscale("symlog", linthresh=1e-2)
    ax.set_title("Local-to-global transfer\nsheaf coupling rescues under-observed patches")
    ax.set_xlabel("sheaf weight $\\lambda$ (symlog)")
    ax.set_ylabel("RMSE vs true section")
    _grid(ax)
    ax.legend(loc="upper left")


def panel_coefficients(ax, solver) -> None:
    """Sorted coefficient magnitudes per node -- the sparsity profile.

    Each line is one patch's measure, its atoms ordered by mass.  The cliff is
    the point where the exact ``l1``-ball projection soft-thresholds the
    remaining coefficients to *exactly* zero: the Neural Representer Theorem
    visible in the numbers rather than argued for.

    Exact zeros cannot be drawn on a log axis, so they are counted in the
    annotation instead of being clamped to an arbitrary floor that would
    swallow the whole panel.
    """
    k = len(solver.nodes)
    zeros, total, top = 0, 0, 1e-12
    for v in solver.nodes:
        c = np.sort(np.abs(torch_to_np(solver.c[v])))[::-1]
        if c.size == 0:
            continue
        total += c.size
        nz = c[c > 0]
        zeros += c.size - nz.size
        if nz.size:
            top = max(top, float(nz[0]))
            ax.semilogy(
                np.arange(1, nz.size + 1), nz, color=_patch_colour(v, k),
                linewidth=1.6, zorder=3, solid_capstyle="round",
            )
    ax.set_ylim(top * 1e-7, top * 2.0)
    ax.set_title(
        "Atom coefficient profile per patch\n"
        "$|c_{(1)}|\\geq|c_{(2)}|\\geq\\cdots$"
    )
    ax.set_xlabel("atom rank")
    ax.set_ylabel("$|c_j|$ (log)")
    _grid(ax)
    handles = [Line2D([], [], color=PALETTE["seq"][3], lw=2, label="one line per patch")]
    ax.legend(handles=handles, loc="lower left")
    pct = 100.0 * zeros / max(total, 1)
    ax.annotate(
        f"{zeros} of {total} spawned atoms driven to exactly zero ({pct:.0f}%)\n"
        "by the exact $\\ell_1$-ball projection",
        (0.98, 0.96), xycoords="axes fraction", ha="right", va="top",
        fontsize=8, color=PALETTE["ink2"],
    )


def panel_summary(ax, lines: Sequence[str]) -> None:
    """Text panel carrying the headline numbers."""
    ax.axis("off")
    ax.set_facecolor(PALETTE["surface"])
    ax.annotate(
        "\n".join(lines), (0.02, 0.98), xycoords="axes fraction", va="top", ha="left",
        fontsize=8.6, color=PALETTE["ink2"], family="monospace", linespacing=1.55,
    )
    ax.set_title("System summary", loc="left")


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------
def torch_to_np(x):
    """Detach a torch tensor to numpy, passing numpy arrays through."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def build_dashboard(ctx: dict, path: str) -> str:
    """Assemble the full 4x3 dashboard and write it to ``path``."""
    apply_style()
    fig, axes = plt.subplots(4, 3, figsize=(19.5, 23.5))
    fig.suptitle(
        "Categorical Machine Learning  --  Kan extensions in Banach space, cellular sheaves, "
        "and quantum kernels",
        fontsize=15, weight="600", color=PALETTE["ink"], y=0.996,
    )

    panel_manifold(axes[0][0], ctx["data"], ctx["solver"])
    panel_nerve(axes[0][1], ctx["cover"], ctx["sheaf"], ctx["solver"])
    panel_section(axes[0][2], ctx["data"], ctx["cover"], ctx["solver"])

    panel_convergence(axes[1][0], ctx["trace"])
    panel_spawning(axes[1][1], ctx["trace"])
    panel_discord(axes[1][2], ctx["trace"])

    panel_wick(axes[2][0], ctx["flow"])
    panel_spectrum(axes[2][1], ctx["sheaf_untwisted"], ctx["sheaf_twisted"])
    panel_kernel(axes[2][2], ctx["kernel"])

    panel_obstruction(axes[3][0], ctx["obstruction"])
    panel_representers(axes[3][1], ctx["comparison"])
    panel_ablation(
        axes[3][2], ctx["ablation"]["lambdas"], ctx["ablation"]["starved"],
        ctx["ablation"]["healthy"],
    )

    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=140, facecolor=PALETTE["plane"])
    plt.close(fig)
    return path


def build_sparsity_figure(ctx: dict, path: str) -> str:
    """Secondary figure: coefficient profile plus the run summary."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    panel_coefficients(axes[0], ctx["solver"])
    panel_summary(axes[1], ctx["summary_lines"])
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=PALETTE["plane"])
    plt.close(fig)
    return path

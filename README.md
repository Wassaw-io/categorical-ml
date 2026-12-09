# Categorical Machine Learning

A unified framework in which three ideas are made to do real work together:
**left Kan extensions computed directly in a Banach space**, **cellular sheaves
for local-to-global learning**, and **categorical quantum mechanics as string
diagrams**.

The organising claim is simple. Data on a manifold is only ever seen through an
open cover. Building a global model from local ones is therefore a *left Kan
extension* — a universal gluing — and the obstruction to that gluing is *sheaf
cohomology*. This project computes the extension numerically, measures the
obstruction, and verifies the categorical scaffolding symbolically before any
optimisation runs.

---

## Quick start

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
```

```bash
.venv/Scripts/python main.py
```

```bash
.venv/Scripts/python -m pytest tests -q
```

`main.py --quick` runs a shortened sweep. Outputs land in `outputs/`:
`dashboard.png`, `sparsity_summary.png`, `run_log.txt`, and the rendered string
diagrams in `outputs/diagrams/`.

---

## Modules

| File | Role |
|---|---|
| `symbolic_proof.py` | **Module 1** — the categorical prover: rigid monoidal category, quantum-kernel and Kan-colimit string diagrams, finite Kan extensions, adjunction verification |
| `sheaf_topology.py` | **Module 2** — cellular sheaves: stalks, restriction maps, coboundary, sheaf Laplacian, cohomology, Wick-rotated flow |
| `kan_solver.py` | **Module 3** — continuous Frank-Wolfe over the sheaf: particle-gradient LMO, atom spawning, fully corrective QP |
| `main.py` | **Module 4** — orchestrator: seven stages, terminal report |
| `datasets.py` | Trefoil-knot manifold, arc cover, local trivialisations, Čech cocycle |
| `quantum_kernel.py` | Statevector simulator, fidelity kernel, RKHS baseline |
| `visualization.py` | Twelve-panel dashboard |
| `tests/test_framework.py` | 47 theorem checks |

---

## The mathematics, and what is actually verified

### 1. The Banach space and the Neural Representer Theorem

Atoms are ReLU ridge functions over the compact parameter space
`Θ = S^{d-1} × [-B, B]`:

```
φ_θ(x) = relu(⟨w, x⟩ + b)
```

The function space is `F₁ = { f = ∫ φ_θ dμ(θ) : μ ∈ M(Θ) }` with the **variation
norm** `‖f‖_V = inf{ |μ|(Θ) }` — the gauge of the symmetric convex hull of the
atoms. This is strictly larger than any RKHS.

The **Neural Representer Theorem** says the minimiser of `Loss(f) + λ‖f‖_V` is a
*finite* sum of at most `n` atoms. Sparsity is not imposed; it is a theorem about
where the extreme points of the TV ball sit. The solver therefore never
parametrises a fixed-width network — it **grows** one, and the theorem is what
guarantees the growth terminates.

### 2. Why this is a left Kan extension

`Lan_K ⊣ K*` — left Kan extension is left adjoint to restriction. Being a left
adjoint it is the *free*, least-committed extension, whose analytic shadow is
minimality in the variation norm. Pointwise it is a colimit over a comma
category, i.e. a **coproduct followed by a quotient**: spawning atoms builds the
coproduct, the sheaf constraint imposes the quotient.

`symbolic_proof.py` does not take this on faith. It computes `Lan_K F` on finite
categories via the explicit coend formula and verifies the defining adjunction

```
Nat(Lan_K F, G)  ≅  Nat(F, G∘K)
```

by **enumerating both hom-sets** and checking the unit-induced map is a
bijection. One test case is also worked out by hand in the test suite.

### 3. Cellular sheaves and Hodge theory

For a sheaf `F` on a graph, with coboundary `(δx)_e = F_{v◁e}x_v − F_{u◁e}x_u`:

- `H⁰ = ker δ` — the **global sections**, the consistent models;
- `H¹ = coker δ` — the **obstruction space**;
- `L = δᵀδ` — the sheaf Laplacian, with `xᵀLx = Σ_e ‖F_{v◁e}x_v − F_{u◁e}x_u‖²`.

Since `xᵀLx = ‖δx‖²`, `ker L = H⁰`: driving the Dirichlet energy to zero drives
the local models into the space of genuinely glueable ones. The
Euler-characteristic identity `dim H⁰ − dim H¹ = dim C⁰ − dim C¹` is checked
numerically on every sheaf built.

**Two sheaves, and why they differ.** The *consensus* sheaf (stalk = model values
on anchors) is the training penalty; its stalks impose no coupling within a node,
so `H¹ = 0` and it cannot see a twist — correct, since arbitrary functions always
glue. The *capacity-restricted* sheaf (stalk = coefficients of a fixed local
basis) couples a node's two incident edges, so monodromy has somewhere to live.
The framework reports both, along with the conditioning of the restriction maps,
because a cohomology dimension read off an ill-conditioned matrix is not
trustworthy.

### 4. Wick rotation

Under `t → -iτ` the Schrödinger equation `i ∂_t ψ = Hψ` becomes the heat equation
`∂_τ ψ = -Hψ`. Taking `H = L`:

```
lim_{τ→∞} exp(-τL) x  =  P_{H⁰} x
```

**Imaginary-time evolution under the sheaf Laplacian is a projector onto sheaf
cohomology** — the ground state of the sheaf Hamiltonian is the space of global
sections, and convergence is governed by the spectral gap `λ₁`. The penalty
`(λ/2)xᵀLx` is the *resolvent* `(I + λL)^{-1}` (the Yosida approximation) of the
same operator, so annealing `λ` upward during training **is** running the
Hamiltonian for longer imaginary time. Both limits are verified against the
harmonic projector, and the flow is checked against its `exp(-τλ₁)` envelope.

### 5. Frank-Wolfe with a certificate

`J` is **convex** on the product of TV balls (each `f_v` is linear in `μ_v`, the
data term is a convex quadratic, `L` is PSD), even though the atom family is
wildly non-convex. All the non-convexity is confined to the linear minimisation
oracle, which is solved by particle gradient ascent. Convexity then gives a
genuine optimality certificate:

```
J(f_t) − J*  ≤  g_t  =  Σ_v [ ⟨∇_v, f_v⟩ + τ|s_v(θ*_v)| ]
```

reported every iteration and asserted in the tests. The fully corrective step
re-optimises all coefficients over the exact face of the feasible set by FISTA
with the **exact** Lipschitz constant and **exact** ℓ₁-ball projection (Duchi et
al.), so it inherits the classical `O(1/t)` rate.

### 6. Categorical quantum mechanics

The IQP feature map (Havlíček et al.) is built twice — once as a `discopy` string
diagram, once as a statevector simulator — and the two are shown to agree to
**4.7e-15**. The diagrams are not pictures *of* the computation; they *are* it.
`Measure` is verified to implement the Born rule, exhibiting the CPM functor from
quantum types to classical types (visible in the rendered diagram as `qubit`
wires becoming `bit` wires).

The fidelity kernel `K(x,y) = |⟨φ(y)|φ(x)⟩|²` is PSD not by hope but by the
**Schur product theorem**: `K = G ∘ conj(G)` for the PSD Gram `G` of encoded
states. Its effective rank saturates at exactly `4ⁿ`, the dimension of the space
of density matrices.

---

## Results

Numbers below are from a default `python main.py` run; see `outputs/run_log.txt`.

**The categorical prover.** Both snake equations reduce to identities
symbolically and numerically; the Kan adjunction holds in all three test cases
(|Nat| = 2, 4, 27 on both sides); diagram semantics match the simulator to
4.7e-15; the Born rule to 8.3e-17.

**Topology.** The nerve of the 6-arc cover is `C₆` with Betti numbers (1,1) — the
Nerve Lemma recovering the homotopy type of `S¹`. The Čech cocycle has monodromy
`+1` for the cylinder and `−1` for the Möbius bundle, carried by exactly one
edge.

**The obstruction is real and measurable.** On identical Möbius data with an
identical solver, changing *only the restriction-map signs*:

| | discord `xᵀLx` | RMSE vs true section |
|---|---|---|
| correct cocycle (`∏ε = −1`) | 4.1e-05 | 0.006 |
| wrong cocycle (`ε ≡ +1`) | 2.0e-02 | 0.302 |

A **503×** floor that no amount of optimisation removes: transporting a section
around the generating cycle demands `g = −g`. Correspondingly, the
capacity-restricted sheaf's `dim H⁰` drops from 4 to **0** under the twist — a
non-orientable line bundle admits no non-zero global section.

**Local-to-global transfer.** With two of six patches starved to 6% of their
data, sheaf coupling cuts their RMSE by 3.6× (0.115 to 0.032) versus independent local
extensions (`λ=0`), while cutting discord by orders of magnitude. Consensus on
overlaps transports information from well-observed patches into
under-determined ones — the practical content of the colimit.

**Quantum kernels concentrate.** The bandwidth sweep shows the documented
failure mode directly: at large encoding scale the off-diagonal fidelities
collapse toward the Haar value `2⁻ⁿ`, the Gram matrix tends to the identity, and
ridge regression degenerates into lookup (RMSE 0.59 at scale 0.9). At small bandwidth the
kernel is usable (RMSE 0.011 at scale 0.12). The pipeline reports this rather than quietly
tuning it away.

---

## Honest limitations

- **The Kan-extension identification is a formalised analogy, not a theorem.**
  The adjunction and colimit formula are verified literally, but only on *finite
  categories*. That the TV-norm minimiser over the cover "is" a left Kan
  extension in an enriched sense is an interpretation the code makes precise and
  checkable in the finite case, not something it proves in the Banach setting.
- **The duality gap is exact only up to LMO accuracy.** The oracle is
  non-convex and solved by multi-start particle ascent; an inexact oracle can
  only *under*-estimate the gap. Reported gaps are lower estimates.
- **Cohomology beyond degree-1 bases is not trustworthy here.** Degree-2
  monomials restricted to a short arc of a 1-manifold are genuinely
  near-dependent (condition number ~5e11), so numerical rank — and any dimension
  read from it — is unreliable. The framework reports the conditioning and bases
  its claims on degree ≤ 1.
- **The consensus sheaf cannot detect the twist on its own**, by construction.
  This is documented rather than hidden, and is why the capacity-restricted
  sheaf exists.
- **Scale.** Dense linear algebra throughout; the sheaf Laplacian is materialised
  as a dense matrix. Fine for `dim C⁰` in the hundreds, not a distributed
  implementation.

---

## References

- Bach, *Breaking the curse of dimensionality with convex neural networks* (2017)
- Parhi & Nowak, *Banach space representer theorems for neural networks* (2021)
- Chizat & Bach, *On the global convergence of gradient descent for over-parameterized models* (2018)
- Jaggi, *Revisiting Frank-Wolfe* (2013); Duchi et al., *Efficient projections onto the ℓ₁-ball* (2008)
- Hansen & Ghrist, *Toward a spectral theory of cellular sheaves* (2019)
- Curry, *Sheaves, cosheaves and applications* (2014)
- Mac Lane, *Categories for the Working Mathematician*, ch. X (Kan extensions)
- Coecke & Kissinger, *Picturing Quantum Processes* (2017)
- Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*, Nature (2019)
- Shaydulin & Wild, *Importance of kernel bandwidth in quantum machine learning* (2022)

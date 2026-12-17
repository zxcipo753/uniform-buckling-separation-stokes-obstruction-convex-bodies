# Uniform Boundary-Order Separation for Clamped Buckling on Convex Bodies and a Thin-Body Obstruction for No-Slip Stokes

**Authors:** Peiwei Wu and Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`)

**Release:** v1.1.0 · December 18, 2026

## Overview

On bounded open convex bodies in dimension $d\ge 2$, let $D$ count scalar Dirichlet eigenvalues strictly below the energy and let $B,S$ count clamped buckling and no-slip Stokes eigenvalues at or below it. Write $P$ for surface area and $L$ for diameter.

- If $B(t)\ge1$ and $L\sqrt{t}\ge R_d$, then $D(t)-B(t)\ge c_d P t^{(d-1)/2}$. This gives the sharp strict index shift of order $k^{(d-1)/d}$ at every sufficiently large index, and a strict shift by one at every index for bodies in a slab of width $w$ with $L/w\ge R_d/\pi$. The planar theorem was already in the authors' planar convex manuscript; the introduction details the overlap and the higher-dimensional argument.
- For $d\ge3$, thin boxes disprove the corresponding uniform surface bound for $(d-1)D-S$, even at unbounded Stokes indices **with positive gaps**. The paper proves a relative pressure index, pointwise bounds for broad plates with a strictly active first band, sharp first-Riesz-mean separation at large scaled inradius, strict partial-sum separation, and a shift somewhere in each sufficiently large multiplicative index window. It does not infer a shift at every large Stokes index.
- The ball section derives the mixed-endpoint first-level sign, cluster estimates and the disk heat-trace discrepancy from the Bessel counts. No external heat-trace formula is used in the proofs.

## Reproduction

Run from the repository root. The reference environment is CPython 3.8.10, `mpmath==1.3.0` and `sympy==1.13.3` (both pinned in `verify/requirements.txt`). The scripts use `math.comb` and require Python 3.8 or newer with assertions enabled. Do not use `-O` or set `PYTHONOPTIMIZE`. Tectonic 0.17.0 is a separate dependency for the PDF only; the first build may need network access for the TeX bundle.

```sh
set -e
python3 -m venv .venv
.venv/bin/python -m pip install -r verify/requirements.txt
for script in verify/check_*.py; do
    .venv/bin/python -B "$script"
done
tectonic -X compile main.tex
```

Each script exits with status zero and prints one `PASS` line on success. The scripts are independent of the PDF build and do not download data.

## What the checks cover

These are algebraic regression checks, not formal verification. **Exact** means symbolic or integer arithmetic under the indicated assumptions. **Numerical** precision is the working precision in decimal digits, not a certified error bound. **Models** test selected finite inputs, even when their arithmetic is exact.

| Script | Exact identities | High-precision checks | Illustrative models and limits |
| --- | --- | --- | --- |
| `verify/check_ball.py` | Spherical curl/divergence modulo the harmonic equation, first-level multiplicity and sign algebra, Bessel recurrence polynomials at spacings 1–13. | 55 digits: Bessel roots, clamped and pressure residuals, a separate trigonometric three-ball root, and scaled disk heat differences at three times using 100 zeros each of orders 0 and 1. | First pole in dimensions 2–13 (degrees 0–2, first two roots, same cached root for equality); four off-pole frequencies in dimensions 2–9, including the three-ball toroidal/poloidal split. Uses the derived weights, not an independent PDE solver or proof of completeness or heat asymptotics. |
| `verify/check_flights.py` | One-contact flux, flat extension energy, Hermitian block, determinant recurrence and triangle identities. | 65 digits: determinants, eigenvectors and gains for chains of lengths 2, 3, 4, 7, 12 and 21; angular integral and one nonplanar polygon. | Selected projection Jacobians, graph shears and one tangent-line triangle Hessian. The chains are prescribed angle lists, not orbits found in arbitrary bodies. |
| `verify/check_forms.py` | Pressure-energy algebra, flat reflection, mode factorization and dilation. | 55 digits: phase integral versus beta formula in tangential dimensions 1–9. | Three finite inertia examples, one partition and interval trial, axis scaling, projection/rotation and radial identities, and polynomial box fields on every face in dimensions 3–9. These are no-slip models, not the compactly supported packing or a proof of spectral loss. |
| `verify/check_localization.py` | Coupled Fourier-pair energy, dyadic rescaling and geometric sums in dimensions 2–8. | 50 digits: finite Fourier grids, sample flat flux and one-period quadratures. | Radius-six orthant/tie counts, one finite matrix expansion and two finite spectra for Riesz duality. The matrix calculation tests algebra, not an operator trace-norm estimate. |

The proofs in `main.tex` carry the analytic claims: billiard recurrence and triangle exclusion, finite-string existence, variable-graph restriction and synthesis, simultaneous positivity at many origins, compactness and transverse coercivity, the penalized plate limit, infinite-dimensional trace bounds and shape-uniform constants. No `PASS` result establishes these claims.

## License

MIT License.

# Uniform Boundary-Order Separation for Clamped Buckling on Convex Bodies and a Thin-Body Obstruction for No-Slip Stokes

**Authors:** Peiwei Wu and Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`)

## Overview

We prove a shape-uniform boundary-order counting gap $D(t) - B(t) \ge c_d P t^{(d-1)/2}$ ($B(t) \ge 1$, $L\sqrt{t} \ge R_d$) between the scalar Dirichlet and clamped buckling eigenvalues on all bounded open convex bodies $K \subset \mathbb{R}^d$ in every dimension $d \ge 2$, yielding the sharp index separation $\lambda_{k + \lceil \beta_d k^{(d-1)/d} \rceil} < \Lambda_k$ ($k \ge k_d$) and strict all-index separation $\lambda_{k+1} < \Lambda_k$ ($\forall k \ge 1$) on elongated convex bodies ($L/w \ge R_d/\pi$). For the no-slip Stokes operator, we derive an exact relative pressure-index formula and disprove the analogous uniform surface-order lower bound for $(d-1)D(t) - S(t)$ in every dimension $d \ge 3$ even along sequences of unbounded Stokes index, while proving an order-sharp first-Riesz-mean separation, strict separation of all eigenvalue partial sums, and pointwise boundary-order bounds on broad plates with a strictly active first band.

## Reproduction

```sh
tectonic main.tex
for f in verify/check_*.py; do python3 -B "$f"; done
```

## License

MIT License.

# Universal Prices in Fixed-Budget Best-Arm Identification: Gaussian, Hyperbolic-Secant, and Tweedie Natural Exponential Families

**Authors:** Qian Peng (corresponding author, `qianpeng@student.unimelb.edu.au`, ORCID `0009-0009-2486-2485`) and Peiwei Wu (ORCID `0009-0008-3096-1669`).

## Overview

This repository contains the manuscript (`main.tex`, `main.pdf`) and standalone Python standard-library verification suite (`verify_all.py`, `verification_summary.json`) for our study of the universal price $P_K(\mathcal{P})$ of fixed-budget best-arm identification across heteroskedastic Gaussian bandits and regular one-parameter natural exponential families (NEFs).

### Summary of Main Results

| Model and orientation | All consistent policies | Fixed-weight elimination (`BAE`) | Dominance vs. uniform (`BAE`) |
|---|---|---|---|
| Unrestricted unknown-variance Gaussian ($\mathcal{G}_\infty$) | $P_K = K$ (exact, all $K \ge 2$) | Exact price $K$ (uniform optimal) | No nontrivial schedule dominates |
| Bounded-ratio Gaussian ($\sigma_i \in [1, \rho]$) | $C_K(\rho) \le P_K \le U_K(\rho)$, width $< 1/5$, exact at $K = 2$ | Exact price $U_K(\rho)$ (uses only $\rho$) | Strict dominance for all $1 \le \rho < \infty$ (Prop. 7.2) |
| Hyperbolic-secant NEF (either direction) | $P_K = K$ (exact, all $K \ge 2$) | Exact price $K$ (uniform optimal) | No nontrivial schedule dominates |
| Bernoulli (either), max-Poisson, max-Tweedie ($1 < p \le 2$), max-NB | $K - 2/3 \le P_K \le K$ (single-baseline barrier for monotone $V$) | Exact price $K$ (uniform optimal) | No nontrivial schedule dominates |
| Favorable-monotone NEFs ($V$ non-increasing toward optimal mean) | $C_K(1) \le P_K \le U_K(1) + 1 = \log K + O(1)$ | Sharp Gaussian constants $A_{j-1}(1)$ for $j \ge 3$ | IQW schedules strictly dominate |
| Max-Tweedie ($p > 2$, fixed dispersion) | $P_K = \Theta_p(K^{1/(p-1)})$, coefficients $[(p-2)^d, (p-1)(p-2)^d]$ | Exact unequal-gap price $2L_1/B_1 + \sum_{n=2}^{K-1} L_n/B_n$ | Exact threshold $q_2 > 1/K,\; q_j \ge B_1/(KB_{j-1})$ |

## Repository Contents

- `main.tex` — Complete LaTeX source of the manuscript.
- `main.pdf` — Compiled manuscript PDF (built with Tectonic).
- `verify_all.py` — Standalone Python 3.8+ standard-library verification script (zero third-party dependencies, zero `assert` statements) certifying the finite rational width bound ($< 1/5$ uniformly over $K \ge 2, \rho \ge 1$), 264 heteroskedastic Gaussian instances, 480 integrated piecewise-constant kernel checks, 108 direct primal/dual NEF rational instances, Tweedie power constants and Lagrange-inversion expansions, linear-collapse boundary witnesses, and an exact finite-budget Bernoulli calculation.
- `verification_summary.json` — Deterministic JSON output produced by `verify_all.py`.
- `CITATION.cff` and `.zenodo.json` — Structured citation and archive metadata.

## Reproduction

Run the standalone verification script in both standard strict mode and optimized mode (`-O`), confirming zero warnings and byte-identical output:

```bash
python3 -W error -I -B verify_all.py > out_strict.json
python3 -O verify_all.py > out_opt.json
diff -u out_strict.json out_opt.json
diff -u out_strict.json verification_summary.json
```

Compile the manuscript PDF using [Tectonic](https://tectonic-typesetting.github.io/):

```bash
tectonic main.tex
```

## Author Contributions and Use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.

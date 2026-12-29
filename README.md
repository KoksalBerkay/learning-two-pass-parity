# Certified Length Generalization for Parity and Periodic Functions with Two Attention Passes

[Köksal Berkay Denktaş](https://orcid.org/0009-0008-9261-1007) · [Preprint](main.pdf) · [DOI: 10.5281/zenodo.25767873](https://doi.org/10.5281/zenodo.25767873) · [Repository](https://github.com/KoksalBerkay/learning-two-pass-parity) · [Citation](CITATION.cff) · [CC BY 4.0](LICENSE)

This repository accompanies the preprint on certified all-length ($n\ge 3$) generalization in a structured two-pass attention family trained solely from terminal labels on words of length 3–40. Each vocabulary symbol carries a discrete mass in $\{1,2,3,4\}$: the first query computes the inverse mean mass $R=n/S$, the second attends near $c=S/4$ over $L\ge 3$ periodic position buckets, and a continuous reader outputs class scores.

## Overview

- **Exact capacity and obstructions:** For any target coloring a finite-group word product, ordered continuous readers decode with a uniform margin if and only if the target factors through total mass modulo $4L$, while permutation-invariant readers retain only three folded phase classes (Theorem 4.3). Specializing to four-mass parity gives an exact congruence test separating mass-table errors from reader errors across 240 fits (Theorem 4.4), alongside a population-risk collision floor and a $B<K$ pigeonhole obstruction (Proposition 4.6) and an active short-query identification bound (Proposition 4.7).
- **Boundary geometry and all-length certification:** Clipped relative log coordinates plus a single left boundary position ($i=0$) map every word of length $n\ge 3$ into $4L$ prototype boxes with length- and $L$-independent bounds (Theorem 4.5). This geometry explains all 14 unguarded length-3 failures and repairs them without changing any learned weights.
- **Empirical results:** Exact generating-polynomial marginalization certifies 12/12 binary and 12/12 hidden-role 16-symbol parity models in ideal real arithmetic, whereas matched two-layer causal Transformers and dense two-loop baselines fail 12/12 on the same tapes (a 1-layer GRU fails 12/12 on binary parity and learns opaque parity on 8/12 seeds at $\Theta(n)$ sequential depth without certification). Beyond parity, ordered readers certify 40/40 positive $L=3$ tasks (0/8 modulo-5 controls), establish an exact $L=3$ vs. $L=5$ double dissociation (24/24 positive and 0/16 negative in each direction; 0/8 on the five-role pigeonhole control), and select $L\in\{3,5\}$ automatically via parallel-branch joint marginalization (32/32 positive, 0/8 modulo-7 controls). See [transfer instructions](transfer/README.md) for protocols and replay commands.
- **Scope and precision boundary:** The mass palette, inverse-mean query, and quadratic address channel are architectural priors, and classical learners require far fewer labels (18–161 vs. 60,000). Exact-real certificates apply strictly to ideal real arithmetic: rounded binary64 exports fail analytically at $n=6{,}004{,}799{,}503{,}160{,}661$, and literal FP32 dot products fail at $n=4{,}096$.

## Quick checks and paper build

From the repository root with Python 3.12 and TeX Live (pdfLaTeX, BibTeX, Latin Modern, amsmath, amsthm, mathtools, booktabs, microtype, xcolor, natbib, and hyperref), run

~~~sh
python3 VERIFY_RELEASE.py
python3 check_codes.py
python3 transfer/certify_period.py
python3 transfer/baselines.py --check
sh build.sh
~~~

[VERIFY_RELEASE.py](VERIFY_RELEASE.py) checks [SHA256SUMS](SHA256SUMS) and both embedded manifests. [check_codes.py](check_codes.py) reproduces the table classification and compares it with the archived certificate statuses using only the standard library. [build.sh](build.sh) builds [main.tex](main.tex) with the included vector figures. Check hashes before rebuilding, since PDF bytes may vary across TeX installations. The optional figure scripts in [figures](figures) use NumPy and Matplotlib and should be run from the repository with both ZIPs present.

## Reproduce the experiments and certificates

Use a 64-bit CPU, Python 3.12, NumPy, SciPy, mpmath, a C compiler, GMP, and MPFR 4 development libraries. Leave Python assertions enabled. No GPU, external weights, or network access is needed once dependencies are installed.

~~~sh
unzip two-pass-parity-cpu-evidence-v1.zip
unzip two-pass-parity-supplement-v1.zip
cd two-pass-parity-cpu-evidence-v1
sh VERIFY.sh
sh VERIFY.sh --refit-all-primary
sh VERIFY.sh --replay-panels
cd ../two-pass-parity-supplement-v1
python3 VERIFY_SUPPLEMENT.py ../two-pass-parity-cpu-evidence-v1.zip
~~~

The [primary archive](two-pass-parity-cpu-evidence-v1.zip) includes the locked protocols, checkpoints, and evaluation code. For the independent Decimal checker, run the following from the repository root after extraction:

~~~sh
cd two-pass-parity-cpu-evidence-v1/experiments/parity_learning/a1/ordinary_set8_compiled
python3 verify_symbolic.py
python3 verify_finite.py
python3 verify_precision.py
python3 verify_rounded_counterexample.py
~~~

The [supplement](two-pass-parity-supplement-v1.zip) covers shorter training, unchanged-geometry modulo-three transfer, and precision tests. An additional cross-platform check runs from the repository root with the same scientific dependencies:

~~~sh
python3 verify_portable.py
~~~

[verify_portable.py](verify_portable.py) retains exact comparisons for certificate records and classification counts, recounting 136,656 logged logits and repeating 192 outputs with identical signs and tolerances below $10^{-5}$ (binary32) and $10^{-10}$ (binary64).

## Formal checks

With elan and the toolchain pinned in [lean-toolchain](lean/lean-toolchain), run

~~~sh
python3 transfer/export.py
python3 transfer/export_period.py
(cd lean && lake exe cache get && sh check.sh)
~~~

The export commands verify the conversion from stored JSON records to [lean/Fitted.lean](lean/Fitted.lean) (148 records, $P=12$) and [lean/PeriodFitted.lean](lean/PeriodFitted.lean) (109 records, $P\in\{12,20\}$; 257 kernel-checked records in total). [lean/Phase.lean](lean/Phase.lean) proves finite-group padding neutrality, conditional factorization from coalescing inputs, algebraic obstructions (`noFive`, `noThreeMod20`, `noSevenMod12Or20`), the four-mass parity congruence, the collision Bayes risk lower bound, the pigeonhole mass-palette obstruction, short-query identification, separation and relative-log error bounds, and generalized $P$-phase soundness (**30 audited declarations** in [lean/AxiomAudit.lean](lean/AxiomAudit.lean), depending only on `propext`, `Classical.choice`, and `Quot.sound`). Analytic padding limits, Gaussian tail bounds, numerical interval libraries, and dense-model proofs remain outside Lean; see the formal-verification table in the paper.

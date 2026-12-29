# Reproducing Section 7 and Standard Baselines

Run from the repository root with Python 3.12, NumPy, SciPy, and a C compiler. Keep assertions enabled. Training scripts read the archived C DP kernel from `two-pass-parity-cpu-evidence-v1.zip` and compile it in a temporary directory. Use a single BLAS thread for replay. Table exports and outward-rounded Decimal interval checks run with the Python standard library alone.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd transfer && shasum -a 256 -c holdout.sha256)
(cd transfer && shasum -a 256 -c period.sha256)
python3 transfer/check.py
python3 transfer/check_controls.py
python3 transfer/log_test.py transfer/neural
python3 transfer/certify.py
python3 transfer/check_holdout.py
python3 transfer/certify_period.py --numeric
python3 transfer/export.py
python3 transfer/export_period.py
python3 transfer/baselines.py --check
python3 transfer/baselines.py --verify-grad
python3 transfer/geometry.py
python3 transfer/queries.py
python3 transfer/sanity.py
~~~

* [Discrete fits](protocol.md) and [controls](controls.md) test ordered and symmetric decoding, hidden binary patterns, random labels, and raw inputs. The [log comparison](log_protocol.md) reuses six raw runs (do not count those twice).
* [Boundary comparison](guard_protocol.md) pairs 36 training tapes across unguarded and guarded models; the single left site can be tested at fixed weights. The [$L=3$ replication](holdout.md) uses 48 separate fits.
* [Period double dissociation and learned period selection](period_protocol.md) pairs 40 fresh tapes across fixed $L=3$, fixed $L=5$, shared-table learned $L\in\{3,5\}$, and parallel-branch learned $L\in\{3,5\}$ (160 fits), plus 8 five-role mod-5 pigeonhole controls at $L=5$. `certify_period.py --numeric` audits all 168 records by outward 45-digit Decimal intervals, verifies general-$L$ prototype bounds for $L\in\{3,4,5,6,7\}$, and checks joint $(L,m)$ DP gradients against exhaustive 512-state enumeration.
* [Standard baselines](baselines_protocol.md) (`baselines.py`, `baseline_results.json`) train 1-layer GRU and 2-layer causal Transformer (Pre-LN, 2 heads, sinusoidal APE) models on the exact 12 binary and 12 opaque 60,000-label tapes.
* The export checks (`export.py`, `export_period.py`) verify the 148 + 109 = 257 certified discrete records against `lean/Fitted.lean` and `lean/PeriodFitted.lean`.

To replay training into a clean temporary directory without modifying stored checkpoints:

~~~sh
out=$(mktemp -d)
python3 transfer/train.py "$out/fits"
python3 transfer/controls.py "$out/controls"
python3 transfer/log_test.py "$out/neural"
python3 transfer/guard.py "$out/guarded"
python3 transfer/holdout.py "$out/holdout"
python3 transfer/period_study.py "$out/period"
python3 transfer/baselines.py --run "$out/baselines"
~~~

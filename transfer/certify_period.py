"""Outward Decimal interval verifier for general L >= 3 relative-log readers,
plus finite checks of the general-L prototype bound and joint (L, m) DP gradients."""
from collections import Counter
from decimal import Context, Decimal as D, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
import itertools
import json
import sys
import tempfile

lo = Context(prec=45, rounding=ROUND_FLOOR)
hi = Context(prec=45, rounding=ROUND_CEILING)
near = Context(prec=45)


class I:
    def __init__(self, a, b=None):
        self.l = D(a)
        self.u = self.l if b is None else D(b)
        assert self.l.is_finite() and self.u.is_finite() and self.l <= self.u

    def __add__(self, y):
        return I(lo.add(self.l, y.l), hi.add(self.u, y.u))

    def __sub__(self, y):
        return I(lo.subtract(self.l, y.u), hi.subtract(self.u, y.l))

    def __mul__(self, y):
        pairs = [(x, z) for x in (self.l, self.u) for z in (y.l, y.u)]
        return I(min(lo.multiply(x, z) for x, z in pairs), max(hi.multiply(x, z) for x, z in pairs))

    def __truediv__(self, y):
        assert y.l > 0
        return self * I(lo.divide(1, y.u), hi.divide(1, y.l))

    def exp(self):
        return I(lo.next_minus(near.exp(self.l)), hi.next_plus(near.exp(self.u)))

    def tanh(self):
        return I(1) - I(2) / (I(1) + (self * I(2)).exp())


def layers(d):
    A, b, B, c = d["layers"]
    return [[I(x) for x in row] for row in A], list(map(I, b)), [[I(x) for x in row] for row in B], list(map(I, c))


def network(params, x):
    A, b, B, c = params

    def affine(x, M, b):
        assert len(x) == len(M) and all(len(row) == len(b) for row in M)
        return [sum((u * row[j] for u, row in zip(x, M)), bias) for j, bias in enumerate(b)]

    h = [u.tanh() for u in affine(x, A, b)]
    return affine(h, B, c)


def proto_L(L, phase):
    a, r = divmod(phase, 4)
    a %= L
    v = [-1] * L
    if r == 0:
        v[a] = 1
    elif r == 1:
        v[a] = 1
        v[(a + 1) % L] = 0
    elif r == 2:
        v[a] = 1
        v[(a + 1) % L] = 1
    else:
        v[a] = 0
        v[(a + 1) % L] = 1
    return v


def box_L(L, phase, radius):
    eps = I(radius)
    return [I((I(v) - eps).l, (I(v) + eps).u) for v in proto_L(L, phase)]


def map_pairs(d):
    pairs = set()
    for row, r in zip(d["lexical"], d["roles"], strict=True):
        assert len(row) == 4 and all(D(x).is_finite() for x in row)
        pairs.add((1 + row.index(max(row)), r))
    return pairs


def closure_L(pairs, L, k):
    P = 4 * L
    live = {(0, 0)}
    while True:
        after = live | {((i + m) % P, (j + r) % k) for i, j in live for m, r in pairs}
        if after == live:
            return live
        live = after


def audit_L(d, radius="0.02"):
    L = d["L"]
    k = d["k"]
    P = 4 * L
    pairs = map_pairs(d)
    params = layers(d)
    out = [network(params, box_L(L, i, radius)) for i in range(P)]
    gaps = [out[i][y] - v for i, y in closure_L(pairs, L, k) for j, v in enumerate(out[i]) if j != y]
    floor = min(g.l for g in gaps)
    return ("PASS" if floor > 0 else "FAIL_OR_UNK"), floor


def witness_L(d):
    L = d["L"]
    k = d["k"]
    P = 4 * L
    letters = [(1 + row.index(max(row)), r) for row, r in zip(d["lexical"], d["roles"], strict=True)]
    params = layers(d)
    states = {(0, 0): []}
    for n in range(1, 41):
        states = {((i + m) % P, (j + r) % k): w + [a] for (i, j), w in states.items()
                  for a, (m, r) in enumerate(letters)}
        if n < 3:
            continue
        for (i, j), w in sorted(states.items()):
            logits = network(params, box_L(L, i, "0.0002"))
            if any((logits[j] - v).u < 0 for v in logits):
                return n, w
    return None


def check_arm(folder, expected_counts, expected_L=None):
    files = sorted(folder.glob("*.json"))
    results = Counter()
    chosen_L = Counter()
    min_pass = {}
    tapes = {}
    for p in files:
        d = json.loads(p.read_text())
        status, gap = audit_L(d, "0.02")
        if status != "PASS":
            w = witness_L(d)
            assert w is not None, f"Unresolved non-PASS in {p}"
            status = "FAIL"
        results[d["k"], status] += 1
        chosen_L[d["k"], d["L"], status] += 1
        if status == "PASS":
            min_pass[d["k"]] = min(min_pass.get(d["k"], gap), gap)
        tapes[d["seed"]] = d["tape"]
    assert dict(results) == expected_counts, (folder.name, dict(results), expected_counts)
    if expected_L is not None:
        assert dict(chosen_L) == expected_L, (folder.name, dict(chosen_L), expected_L)
    gaps_str = {k: f"{v:.4f}" for k, v in sorted(min_pass.items())}
    print(f"{folder.name:11s} {len(files):3d} fits: {dict(sorted(results.items()))} min_gap={gaps_str}")
    return tapes


def check_numeric():
    import numpy as np
    from scipy.special import softmax
    from period_study import precompute_features
    from train import kernel

    for L in (3, 4, 5, 6, 7):
        feats = precompute_features(L, 3, 60)
        worst = 0.0
        count = 0
        for n, X in feats.items():
            for idx, s in enumerate(range(n, 4 * n + 1)):
                proto = np.array(proto_L(L, s % (4 * L)), dtype=np.float64)
                worst = max(worst, float(np.max(np.abs(X[idx] - proto))))
                count += 1
        assert worst < 1.0 / 5000.0, (L, worst)
        print(f"general-L box L={L}: {count} states max_inf_err={worst:.3e} < 2.000e-04")

    rng = np.random.default_rng(123456)
    with tempfile.TemporaryDirectory() as tmp:
        dp = kernel(Path(tmp))
        for k in (2, 3, 4, 5, 7):
            n, V, B = 7, 4, 4
            ct = np.array([[2, 1, 4, 0], [0, 3, 2, 2], [1, 2, 2, 2], [7, 0, 0, 0]], np.int32)
            y = np.arange(B, dtype=np.int32) % k
            if k >= 5:
                y[-1] = k - 1
            e = rng.normal(size=(V, 4))
            gamma = rng.normal(size=2)
            p = softmax(e, axis=1)
            q = softmax(gamma)
            losses = [rng.normal(size=(k, 3 * n + 1)) for _ in range(2)]
            g_tot = np.zeros_like(e)
            bloss = np.zeros(2)
            for idx in range(2):
                d = np.zeros_like(losses[idx])
                g = np.zeros_like(e)
                assert dp(k, B, V, n, ct, y, p, losses[idx], d, g) == 0
                bloss[idx] = float((d * losses[idx]).sum())
                g_tot += q[idx] * g
            ge_dp = p * (g_tot - (p * g_tot).sum(1, keepdims=True))
            gg_dp = q * (bloss - float(np.dot(q, bloss)))
            ge_ex = np.zeros_like(e)
            gg_ex = np.zeros_like(gamma)
            for idx in range(2):
                for code in itertools.product(range(4), repeat=V):
                    j = ct @ np.array(code)
                    w = q[idx] * p[np.arange(V), code].prod()
                    val = losses[idx][y, j].sum()
                    ge_ex += w * val * (np.eye(4)[list(code)] - p)
                    gg_ex += w * val * (np.eye(2)[idx] - q)
            err_e = float(np.max(np.abs(ge_dp - ge_ex)))
            err_g = float(np.max(np.abs(gg_dp - gg_ex)))
            assert err_e < 1e-13 and err_g < 1e-13, (k, err_e, err_g)
        print("joint (L, m) DP gradient check passed for k in {2, 3, 4, 5, 7}")


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path(__file__).resolve().parent / "period"
    t_l3 = check_arm(root / "L3", {(2, "PASS"): 8, (3, "PASS"): 8, (4, "PASS"): 8, (5, "FAIL"): 8, (7, "FAIL"): 8})
    t_l5 = check_arm(root / "L5", {(2, "PASS"): 8, (3, "FAIL"): 8, (4, "PASS"): 8, (5, "PASS"): 8, (7, "FAIL"): 8})
    t_sh = check_arm(
        root / "shared",
        {(2, "PASS"): 8, (3, "PASS"): 8, (4, "PASS"): 8, (5, "PASS"): 5, (5, "FAIL"): 3, (7, "FAIL"): 8},
        {(2, 3, "PASS"): 3, (2, 5, "PASS"): 5, (3, 3, "PASS"): 8, (4, 3, "PASS"): 8,
         (5, 3, "FAIL"): 3, (5, 5, "PASS"): 5, (7, 3, "FAIL"): 8},
    )
    t_pa = check_arm(
        root / "parallel",
        {(2, "PASS"): 8, (3, "PASS"): 8, (4, "PASS"): 8, (5, "PASS"): 8, (7, "FAIL"): 8},
        {(2, 3, "PASS"): 2, (2, 5, "PASS"): 6, (3, 3, "PASS"): 8, (4, 3, "PASS"): 6,
         (4, 5, "PASS"): 2, (5, 5, "PASS"): 8, (7, 3, "FAIL"): 8},
    )
    assert t_l3 == t_l5 == t_sh == t_pa, "Paired training tapes differ across period arms"
    check_arm(root / "pigeonhole", {(5, "FAIL"): 8})
    print("all 40 paired training tapes matched across L3, L5, shared, and parallel arms")
    if "--numeric" in sys.argv:
        check_numeric()


if __name__ == "__main__":
    main()

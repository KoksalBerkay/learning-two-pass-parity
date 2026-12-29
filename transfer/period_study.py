"""Train fixed-period (L=3, L=5), learned-period (shared and parallel L in {3, 5}),
and five-role pigeonhole-control models from terminal labels on words of length 3..40."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import numpy as np
from scipy.special import softmax, log_softmax
from train import kernel, draw


def precompute_features(L, n_min=3, n_max=40):
    feats = {}
    eye = np.eye(L)
    for n in range(n_min, n_max + 1):
        s = np.arange(n, 4 * n + 1)
        i = np.arange(0, n + 1)  # single left boundary guard i = 0..n
        att = softmax(-12.0 * (n / s[:, None]) * (i - s[:, None] / 4.0) ** 2, axis=1)
        z = att @ eye[i % L]
        gap = np.log(z.max(axis=1, keepdims=True) / z) / (12.0 * (n / s)[:, None])
        feats[n] = 1.0 - 2.0 * np.minimum(gap, 1.0)
    return feats


def make_roles(k, seed):
    rng = np.random.default_rng(4100000 + seed)
    if k <= 4:
        return rng.permutation(16) % k
    # For k in {5, 7}, assign four nonzero generators {1, 2, 3, 4} (four symbols each)
    # so the four-mass palette is not blocked by pigeonhole while all k classes remain reachable.
    return 1 + (rng.permutation(16) % 4)


def make_pigeonhole_roles(k, seed):
    return np.random.default_rng(3100000 + seed).permutation(16) % k


def fit_fixed_L(dp, L, k, seed, roles, feats):
    init = np.random.default_rng(seed)
    init.uniform(-2, 2, 32)
    init.normal(size=48)
    e = init.normal(0.0, 0.05, (16, 4))
    rng = np.random.default_rng(550000 + seed)
    A = rng.normal(0.0, 0.6, (L, 48))
    b = np.zeros(48)
    B = rng.normal(0.0, 0.2, (48, k))
    c = np.zeros(k)
    weights = [e, A, b, B, c]
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    lengths = np.random.default_rng(311000 + seed)
    words = np.random.default_rng(313000 + seed)
    tape = hashlib.sha256()
    for t in range(1500):
        n = int(lengths.integers(3, 41))
        x = draw(t, n, words)
        y = (roles[x].sum(1) % k).astype(np.int32)
        tape.update(n.to_bytes(2, "little") + x.astype("u1").tobytes() + y.astype("u1").tobytes())
        counts = np.bincount((x + 16 * np.arange(40)[:, None]).ravel(), minlength=640).astype(np.int32)
        p = softmax(e, axis=1)
        X = feats[n]
        h = np.tanh(X @ A + b)
        scores = h @ B + c
        loss = np.ascontiguousarray(-log_softmax(scores, axis=1).T)
        d, g = np.zeros_like(loss), np.zeros_like(e)
        assert dp(k, 40, 16, n, counts, y, p, loss, d, g) == 0
        assert abs(d.sum() - 40.0) < 1e-8
        dl = d.sum(0)[:, None] * softmax(scores, axis=1) - d.T
        dh = (dl @ B.T) * (1.0 - h * h)
        ge = p * (g - (p * g).sum(1, keepdims=True))
        grads = [ge, X.T @ dh, dh.sum(0), h.T @ dl, dl.sum(0)]
        for j, grad in enumerate(grads):
            grad = grad / 40.0
            m[j] = 0.9 * m[j] + 0.1 * grad
            v[j] = 0.999 * v[j] + 0.001 * grad ** 2
            weights[j][:] -= 0.01 * (m[j] / (1.0 - 0.9 ** (t + 1))) / (np.sqrt(v[j] / (1.0 - 0.999 ** (t + 1))) + 1e-8)
    assert all(np.isfinite(w).all() for w in weights)
    return dict(
        L=L, k=k, seed=seed, mode="left", roles=roles.tolist(), tape=tape.hexdigest(),
        lexical=e.tolist(), layers=[w.tolist() for w in weights[1:]]
    )


def fit_shared_period(dp, Ls, k, seed, roles, feats_by_L):
    init = np.random.default_rng(seed)
    init.uniform(-2, 2, 32)
    init.normal(size=48)
    e = init.normal(0.0, 0.05, (16, 4))
    gamma = np.zeros(len(Ls), dtype=np.float64)
    rng = np.random.default_rng(550000 + seed)
    branches = []
    for L in Ls:
        A = rng.normal(0.0, 0.6, (L, 48))
        b = np.zeros(48)
        B = rng.normal(0.0, 0.2, (48, k))
        c = np.zeros(k)
        branches.append([A, b, B, c])
    weights = [e, gamma] + [w for br in branches for w in br]
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    lengths = np.random.default_rng(311000 + seed)
    words = np.random.default_rng(313000 + seed)
    tape = hashlib.sha256()
    for t in range(1500):
        n = int(lengths.integers(3, 41))
        x = draw(t, n, words)
        y = (roles[x].sum(1) % k).astype(np.int32)
        tape.update(n.to_bytes(2, "little") + x.astype("u1").tobytes() + y.astype("u1").tobytes())
        counts = np.bincount((x + 16 * np.arange(40)[:, None]).ravel(), minlength=640).astype(np.int32)
        p = softmax(e, axis=1)
        q = softmax(gamma)
        g_total = np.zeros_like(e)
        branch_losses = np.zeros(len(Ls), dtype=np.float64)
        branch_grads = []
        for idx, L in enumerate(Ls):
            A, b, B, c = branches[idx]
            X = feats_by_L[L][n]
            h = np.tanh(X @ A + b)
            scores = h @ B + c
            loss = np.ascontiguousarray(-log_softmax(scores, axis=1).T)
            d, g = np.zeros_like(loss), np.zeros_like(e)
            assert dp(k, 40, 16, n, counts, y, p, loss, d, g) == 0
            assert abs(d.sum() - 40.0) < 1e-8
            branch_losses[idx] = float((d * loss).sum())
            g_total += q[idx] * g
            dl = q[idx] * (d.sum(0)[:, None] * softmax(scores, axis=1) - d.T)
            dh = (dl @ B.T) * (1.0 - h * h)
            branch_grads.extend([X.T @ dh, dh.sum(0), h.T @ dl, dl.sum(0)])
        ge = p * (g_total - (p * g_total).sum(1, keepdims=True))
        ggamma = q * (branch_losses - float(np.dot(q, branch_losses)))
        grads = [ge, ggamma] + branch_grads
        for j, grad in enumerate(grads):
            grad = grad / 40.0
            m[j] = 0.9 * m[j] + 0.1 * grad
            v[j] = 0.999 * v[j] + 0.001 * grad ** 2
            weights[j][:] -= 0.01 * (m[j] / (1.0 - 0.9 ** (t + 1))) / (np.sqrt(v[j] / (1.0 - 0.999 ** (t + 1))) + 1e-8)
    assert all(np.isfinite(w).all() for w in weights)
    q_final = softmax(gamma)
    chosen_idx = int(np.argmax(q_final))
    chosen_L = Ls[chosen_idx]
    return dict(
        candidates=list(Ls), L=chosen_L, period_logits=gamma.tolist(),
        period_probs=q_final.tolist(), k=k, seed=seed, mode="left",
        roles=roles.tolist(), tape=tape.hexdigest(), lexical=e.tolist(),
        layers=[w.tolist() for w in branches[chosen_idx]],
        all_branches=[[w.tolist() for w in br] for br in branches]
    )


def fit_parallel_period(dp, Ls, k, seed, roles, feats_by_L):
    gamma = np.zeros(len(Ls), dtype=np.float64)
    branches = []
    for idx, L in enumerate(Ls):
        init = np.random.default_rng(seed + 10000 * idx)
        init.uniform(-2, 2, 32)
        init.normal(size=48)
        e = init.normal(0.0, 0.05, (16, 4))
        rng = np.random.default_rng(550000 + seed + 10000 * idx)
        A = rng.normal(0.0, 0.6, (L, 48))
        b = np.zeros(48)
        B = rng.normal(0.0, 0.2, (48, k))
        c = np.zeros(k)
        branches.append([e, A, b, B, c])
    weights = [gamma] + [w for br in branches for w in br]
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    lengths = np.random.default_rng(311000 + seed)
    words = np.random.default_rng(313000 + seed)
    tape = hashlib.sha256()
    for t in range(1500):
        n = int(lengths.integers(3, 41))
        x = draw(t, n, words)
        y = (roles[x].sum(1) % k).astype(np.int32)
        tape.update(n.to_bytes(2, "little") + x.astype("u1").tobytes() + y.astype("u1").tobytes())
        counts = np.bincount((x + 16 * np.arange(40)[:, None]).ravel(), minlength=640).astype(np.int32)
        q = softmax(gamma)
        branch_losses = np.zeros(len(Ls), dtype=np.float64)
        branch_grads = []
        for idx, L in enumerate(Ls):
            e, A, b, B, c = branches[idx]
            p = softmax(e, axis=1)
            X = feats_by_L[L][n]
            h = np.tanh(X @ A + b)
            scores = h @ B + c
            loss = np.ascontiguousarray(-log_softmax(scores, axis=1).T)
            d, g = np.zeros_like(loss), np.zeros_like(e)
            assert dp(k, 40, 16, n, counts, y, p, loss, d, g) == 0
            assert abs(d.sum() - 40.0) < 1e-8
            branch_losses[idx] = float((d * loss).sum())
            ge = p * (g - (p * g).sum(1, keepdims=True))
            dl = d.sum(0)[:, None] * softmax(scores, axis=1) - d.T
            dh = (dl @ B.T) * (1.0 - h * h)
            branch_grads.extend([ge, X.T @ dh, dh.sum(0), h.T @ dl, dl.sum(0)])
        ggamma = q * (branch_losses - float(np.dot(q, branch_losses)))
        grads = [ggamma] + branch_grads
        for j, grad in enumerate(grads):
            grad = grad / 40.0
            m[j] = 0.9 * m[j] + 0.1 * grad
            v[j] = 0.999 * v[j] + 0.001 * grad ** 2
            weights[j][:] -= 0.01 * (m[j] / (1.0 - 0.9 ** (t + 1))) / (np.sqrt(v[j] / (1.0 - 0.999 ** (t + 1))) + 1e-8)
    assert all(np.isfinite(w).all() for w in weights)
    q_final = softmax(gamma)
    chosen_idx = int(np.argmax(q_final))
    chosen_L = Ls[chosen_idx]
    br = branches[chosen_idx]
    return dict(
        candidates=list(Ls), L=chosen_L, period_logits=gamma.tolist(),
        period_probs=q_final.tolist(), k=k, seed=seed, mode="left",
        roles=roles.tolist(), tape=tape.hexdigest(),
        lexical=br[0].tolist(), layers=[w.tolist() for w in br[1:]]
    )


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "period"
    feats_by_L = {3: precompute_features(3), 5: precompute_features(5)}
    tasks_k = (2, 3, 4, 5, 7)
    with tempfile.TemporaryDirectory() as tmp:
        dp = kernel(Path(tmp))
        for arm_name, sub, prefix in (
            ("L3", "L3", "L3"),
            ("L5", "L5", "L5"),
            ("shared", "shared", "learned"),
            ("parallel", "parallel", "parallel"),
        ):
            d = out / sub
            d.mkdir(parents=True, exist_ok=True)
            for k in tasks_k:
                for i in range(8):
                    seed = 980000 + 100 * k + i
                    path = d / f"{prefix}-{seed}.json"
                    if path.exists():
                        continue
                    roles = make_roles(k, seed)
                    if arm_name == "L3":
                        rec = fit_fixed_L(dp, 3, k, seed, roles, feats_by_L[3])
                    elif arm_name == "L5":
                        rec = fit_fixed_L(dp, 5, k, seed, roles, feats_by_L[5])
                    elif arm_name == "shared":
                        rec = fit_shared_period(dp, [3, 5], k, seed, roles, feats_by_L)
                    else:
                        rec = fit_parallel_period(dp, [3, 5], k, seed, roles, feats_by_L)
                    path.write_text(json.dumps(rec, sort_keys=True) + "\n")
        pdir = out / "pigeonhole"
        pdir.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            seed = 950500 + i
            path = pdir / f"l5-{seed}.json"
            if path.exists():
                continue
            roles = make_pigeonhole_roles(5, seed)
            rec = fit_fixed_L(dp, 5, 5, seed, roles, feats_by_L[5])
            path.write_text(json.dumps(rec, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

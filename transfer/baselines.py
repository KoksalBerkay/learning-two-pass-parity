"""Pure-NumPy standard 1-layer GRU and 2-layer causal Transformer (sinusoidal APE,
Pre-LN, 2 heads) baselines trained on the exact 12 binary and 12 opaque 60,000-label
training tapes from two-pass-parity-cpu-evidence-v1.zip.

Usage:
  python3 transfer/baselines.py --check         # verify locked summary & witnesses
  python3 transfer/baselines.py --verify-grad   # finite-difference backprop check
  python3 transfer/baselines.py --run <outdir>  # re-run all 48 fits with checkpoints
"""
import hashlib
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

BIN_SEEDS = [
    14003201, 14028085, 14071741, 14207196, 14266320, 14421029,
    14468184, 14533614, 14718791, 14806037, 14873814, 14896898,
]
BIN_LONG_LENS = [223, 224, 447, 448, 895, 896, 1791, 1792, 3583, 3584]
BIN_TF_LENS = [223, 224, 447, 448, 895, 896]
OPQ_LONG_LENS = [191, 192, 383, 384, 767, 768, 1535, 1536, 3071, 3072]
OPQ_TF_LENS = [191, 192, 383, 384, 767, 768]


def load_opaque_cases():
    out = []
    prefix = "two-pass-parity-cpu-evidence-v1/experiments/parity_learning/a3/ordinary_fresh/"
    with ZipFile(ROOT / "two-pass-parity-cpu-evidence-v1.zip") as z:
        paths = sorted(p for p in z.namelist() if p.startswith(prefix + "ord_set8_forward_dp_s") and p.endswith(".json"))
        for p in paths:
            d = json.loads(z.read(p))
            out.append((int(d["seed"]), np.array(d["roles"], dtype=np.int64)))
    assert len(out) == 12
    return out


def sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def sin_pe(n, d):
    pos = np.arange(n, dtype=np.float64)[:, None]
    div = np.exp(np.arange(0, d, 2, dtype=np.float64) * (-np.log(10000.0) / d))
    pe = np.zeros((n, d), dtype=np.float64)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


class GRUModel:
    def __init__(self, V, h, seed):
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(h)
        self.h = h
        self.p = dict(
            E=rng.normal(0, 0.3, (V, h)),
            Wz=rng.uniform(-s, s, (h, h)), Uz=rng.uniform(-s, s, (h, h)), bz=np.zeros(h),
            Wr=rng.uniform(-s, s, (h, h)), Ur=rng.uniform(-s, s, (h, h)), br=np.zeros(h),
            Wn=rng.uniform(-s, s, (h, h)), Un=rng.uniform(-s, s, (h, h)), bn=np.zeros(h),
            w=rng.uniform(-s, s, (h,)), b=np.zeros(1),
        )

    def n_params(self):
        return sum(v.size for v in self.p.values())

    def forward_loss_grad(self, x, y=None, pe_cache=None):
        p = self.p
        B, T = x.shape
        H = self.h
        hs = np.zeros((T + 1, B, H), dtype=np.float64)
        zs = np.zeros((T, B, H), dtype=np.float64)
        rs = np.zeros((T, B, H), dtype=np.float64)
        ns = np.zeros((T, B, H), dtype=np.float64)
        emb = p["E"][x]
        for t in range(T):
            et = emb[:, t, :]
            hp = hs[t]
            z = sigmoid(et @ p["Wz"] + hp @ p["Uz"] + p["bz"])
            r = sigmoid(et @ p["Wr"] + hp @ p["Ur"] + p["br"])
            n = np.tanh(et @ p["Wn"] + (r * hp) @ p["Un"] + p["bn"])
            hs[t + 1] = (1.0 - z) * hp + z * n
            zs[t], rs[t], ns[t] = z, r, n
        logits = hs[T] @ p["w"] + p["b"][0]
        if y is None:
            return logits
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        dl = (sigmoid(logits) - y) / B
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["w"] = hs[T].T @ dl
        g["b"][0] = float(dl.sum())
        dh = dl[:, None] * p["w"][None, :]
        for t in range(T - 1, -1, -1):
            et = emb[:, t, :]
            hp = hs[t]
            z, r, n = zs[t], rs[t], ns[t]
            dz = dh * (n - hp) * z * (1.0 - z)
            dn = dh * z * (1.0 - n * n)
            drh = dn @ p["Un"].T
            dr = drh * hp * r * (1.0 - r)
            g["Wz"] += et.T @ dz; g["Uz"] += hp.T @ dz; g["bz"] += dz.sum(0)
            g["Wr"] += et.T @ dr; g["Ur"] += hp.T @ dr; g["br"] += dr.sum(0)
            g["Wn"] += et.T @ dn; g["Un"] += (r * hp).T @ dn; g["bn"] += dn.sum(0)
            de = dz @ p["Wz"].T + dr @ p["Wr"].T + dn @ p["Wn"].T
            np.add.at(g["E"], x[:, t], de)
            dh = dh * (1.0 - z) + dz @ p["Uz"].T + dr @ p["Ur"].T + drh * r
        return logits, loss, g


class TwoLayerTransformer:
    def __init__(self, V, d=16, n_heads=2, d_ff=32, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.nh, self.hd, self.dff = d, n_heads, d // n_heads, d_ff
        sc = 1.0 / np.sqrt(d)
        self.p = dict(
            E=rng.normal(0, 0.2, (V, d)),
            lnf_g=np.ones(d), lnf_b=np.zeros(d),
            w=rng.normal(0, sc, (d,)), b=np.zeros(1),
        )
        for l in range(2):
            self.p.update({
                f"ln1_g{l}": np.ones(d), f"ln1_b{l}": np.zeros(d),
                f"Wq{l}": rng.normal(0, sc, (d, d)), f"Wk{l}": rng.normal(0, sc, (d, d)),
                f"Wv{l}": rng.normal(0, sc, (d, d)), f"Wo{l}": rng.normal(0, sc, (d, d)),
                f"ln2_g{l}": np.ones(d), f"ln2_b{l}": np.zeros(d),
                f"W1_{l}": rng.normal(0, sc, (d, d_ff)), f"b1_{l}": np.zeros(d_ff),
                f"W2_{l}": rng.normal(0, 1.0 / np.sqrt(d_ff), (d_ff, d)), f"b2_{l}": np.zeros(d),
            })

    def n_params(self):
        return sum(v.size for v in self.p.values())

    @staticmethod
    def ln_fwd(x, g, b, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        inv = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps)
        xh = xc * inv
        return xh * g + b, (xh, inv, g)

    @staticmethod
    def ln_bwd(dy, cache):
        xh, inv, g = cache
        D = xh.shape[-1]
        dg = np.sum(dy * xh, axis=(0, 1))
        db = np.sum(dy, axis=(0, 1))
        dxh = dy * g
        dx = inv * (dxh - dxh.mean(axis=-1, keepdims=True) - xh * np.mean(dxh * xh, axis=-1, keepdims=True))
        return dx, dg, db

    def forward_loss_grad(self, x, y=None, pe_cache=None):
        p = self.p
        B, T = x.shape
        D, NH, HD = self.d, self.nh, self.hd
        pe = pe_cache[T] if (pe_cache is not None and T in pe_cache) else sin_pe(T, D)
        h = p["E"][x] + pe[None, :, :]
        mask = np.triu(np.full((T, T), -1e9), k=1)
        caches = []
        for l in range(2):
            u1, c_ln1 = self.ln_fwd(h, p[f"ln1_g{l}"], p[f"ln1_b{l}"])
            Q = (u1 @ p[f"Wq{l}"]).reshape(B, T, NH, HD).transpose(0, 2, 1, 3)
            K = (u1 @ p[f"Wk{l}"]).reshape(B, T, NH, HD).transpose(0, 2, 1, 3)
            V = (u1 @ p[f"Wv{l}"]).reshape(B, T, NH, HD).transpose(0, 2, 1, 3)
            sc = np.einsum("bhid,bhjd->bhij", Q, K) / np.sqrt(HD) + mask[None, None, :, :]
            sc -= sc.max(axis=-1, keepdims=True)
            att = np.exp(sc)
            att /= att.sum(axis=-1, keepdims=True)
            ctx = np.einsum("bhij,bhjd->bhid", att, V).transpose(0, 2, 1, 3).reshape(B, T, D)
            h1 = h + ctx @ p[f"Wo{l}"]
            u2, c_ln2 = self.ln_fwd(h1, p[f"ln2_g{l}"], p[f"ln2_b{l}"])
            ff_pre = u2 @ p[f"W1_{l}"] + p[f"b1_{l}"]
            ff_act = np.tanh(ff_pre)
            h = h1 + ff_act @ p[f"W2_{l}"] + p[f"b2_{l}"]
            caches.append((u1, c_ln1, Q, K, V, att, ctx, u2, c_ln2, ff_act))
        uf, c_lnf = self.ln_fwd(h, p["lnf_g"], p["lnf_b"])
        last = uf[:, -1, :]
        logits = last @ p["w"] + p["b"][0]
        if y is None:
            return logits
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        dl = (sigmoid(logits) - y) / B
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["w"] = last.T @ dl
        g["b"][0] = float(dl.sum())
        duf = np.zeros_like(uf)
        duf[:, -1, :] = dl[:, None] * p["w"][None, :]
        dh, g["lnf_g"], g["lnf_b"] = self.ln_bwd(duf, c_lnf)
        for l in (1, 0):
            u1, c_ln1, Q, K, V, att, ctx, u2, c_ln2, ff_act = caches[l]
            g[f"W2_{l}"] = np.einsum("bti,btj->ij", ff_act, dh)
            g[f"b2_{l}"] = dh.sum(axis=(0, 1))
            dff = (dh @ p[f"W2_{l}"].T) * (1.0 - ff_act * ff_act)
            g[f"W1_{l}"] = np.einsum("bti,btj->ij", u2, dff)
            g[f"b1_{l}"] = dff.sum(axis=(0, 1))
            du2 = dff @ p[f"W1_{l}"].T
            dh1_ln, g[f"ln2_g{l}"], g[f"ln2_b{l}"] = self.ln_bwd(du2, c_ln2)
            dh1 = dh + dh1_ln
            g[f"Wo{l}"] = np.einsum("bti,btj->ij", ctx, dh1)
            dctx = (dh1 @ p[f"Wo{l}"].T).reshape(B, T, NH, HD).transpose(0, 2, 1, 3)
            datt = np.einsum("bhid,bhjd->bhij", dctx, V)
            dV = np.einsum("bhij,bhid->bhjd", att, dctx)
            dsc = att * (datt - np.sum(datt * att, axis=-1, keepdims=True)) / np.sqrt(HD)
            dQ = np.einsum("bhij,bhjd->bhid", dsc, K)
            dK = np.einsum("bhij,bhid->bhjd", dsc, Q)
            dQ2 = dQ.transpose(0, 2, 1, 3).reshape(B, T, D)
            dK2 = dK.transpose(0, 2, 1, 3).reshape(B, T, D)
            dV2 = dV.transpose(0, 2, 1, 3).reshape(B, T, D)
            g[f"Wq{l}"] = np.einsum("bti,btj->ij", u1, dQ2)
            g[f"Wk{l}"] = np.einsum("bti,btj->ij", u1, dK2)
            g[f"Wv{l}"] = np.einsum("bti,btj->ij", u1, dV2)
            du1 = dQ2 @ p[f"Wq{l}"].T + dK2 @ p[f"Wk{l}"].T + dV2 @ p[f"Wv{l}"].T
            dh_ln, g[f"ln1_g{l}"], g[f"ln1_b{l}"] = self.ln_bwd(du1, c_ln1)
            dh = dh1 + dh_ln
        np.add.at(g["E"], x, dh)
        return logits, loss, g


def adam_train_binary(mdl, seed, lr=3e-3, pe_cache=None):
    m = {k: np.zeros_like(v) for k, v in mdl.p.items()}
    v = {k: np.zeros_like(w) for k, w in mdl.p.items()}
    r = np.random.default_rng(seed + 210000)
    tape = hashlib.sha256()
    for t in range(1, 1501):
        n = int(r.integers(3, 41))
        x = r.integers(0, 2, (40, n))
        y = (x.sum(1) % 2).astype(np.float64)
        tape.update(n.to_bytes(2, "little") + x.astype("u1").tobytes() + y.astype("u1").tobytes())
        _, _, g = mdl.forward_loss_grad(x, y, pe_cache=pe_cache)
        gnorm = np.sqrt(sum(float(np.sum(val * val)) for val in g.values()))
        scale = 1.0 / gnorm if gnorm > 1.0 else 1.0
        for k in mdl.p:
            gk = g[k] * scale
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * gk * gk
            mdl.p[k] -= lr * (m[k] / (1.0 - 0.9 ** t)) / (np.sqrt(v[k] / (1.0 - 0.999 ** t)) + 1e-8)
    return tape.hexdigest()


def adam_train_opaque(mdl, seed, roles, lr=3e-3, pe_cache=None):
    m = {k: np.zeros_like(v) for k, v in mdl.p.items()}
    v = {k: np.zeros_like(w) for k, w in mdl.p.items()}
    ng = np.random.default_rng(311000 + seed)
    wg = np.random.default_rng(313000 + seed)
    tape = hashlib.sha256()
    for t in range(1, 1501):
        n = int(ng.integers(3, 41))
        su = (3, 4, 8, 16)[(t - 1) // 375]
        pool = np.argsort(wg.random((40, 16)), axis=1, kind="stable")[:, :su]
        x = np.take_along_axis(pool, wg.integers(0, su, (40, n)), axis=1)
        y = (roles[x].sum(1) % 2).astype(np.float64)
        tape.update(n.to_bytes(2, "little") + x.astype("u1").tobytes() + y.astype("u1").tobytes())
        _, _, g = mdl.forward_loss_grad(x, y, pe_cache=pe_cache)
        gnorm = np.sqrt(sum(float(np.sum(val * val)) for val in g.values()))
        scale = 1.0 / gnorm if gnorm > 1.0 else 1.0
        for k in mdl.p:
            gk = g[k] * scale
            m[k] = 0.9 * m[k] + 0.1 * gk
            v[k] = 0.999 * v[k] + 0.001 * gk * gk
            mdl.p[k] -= lr * (m[k] / (1.0 - 0.9 ** t)) / (np.sqrt(v[k] / (1.0 - 0.999 ** t)) + 1e-8)
    return tape.hexdigest()


def eval_binary(mdl, eval_lens, pe_cache=None):
    wit = None
    for n in range(3, 7):
        grid = np.array([[(i >> b) & 1 for b in range(n)] for i in range(1 << n)], dtype=np.int64)
        yt = grid.sum(1) % 2
        lg = mdl.forward_loss_grad(grid, pe_cache=pe_cache)
        bad = np.where((lg > 0) != yt)[0]
        if len(bad) > 0:
            wit = dict(n=n, word=grid[bad[0]].tolist(), logit=float(lg[bad[0]]), target=int(yt[bad[0]]))
            break
    rng = np.random.default_rng(20261229)
    corr = tot = 0
    for n in eval_lens:
        x = rng.integers(0, 2, (256, n))
        yt = x.sum(1) % 2
        lg = mdl.forward_loss_grad(x, pe_cache=pe_cache)
        corr += int(np.sum((lg > 0) == yt))
        tot += len(yt)
    return corr / tot, wit


def eval_opaque(mdl, roles, eval_lens, seed, pe_cache=None):
    grid = np.array([[a, b, c] for a in range(16) for b in range(16) for c in range(16)], dtype=np.int64)
    yt3 = roles[grid].sum(1) % 2
    lg3 = mdl.forward_loss_grad(grid, pe_cache=pe_cache)
    bad = np.where((lg3 > 0) != yt3)[0]
    wit = None
    if len(bad) > 0:
        wit = dict(n=3, word=grid[bad[0]].tolist(), logit=float(lg3[bad[0]]), target=int(yt3[bad[0]]))
    rng = np.random.default_rng(9900000 + seed)
    corr = tot = 0
    for n in eval_lens:
        x = rng.integers(0, 16, (256, n))
        yt = roles[x].sum(1) % 2
        lg = mdl.forward_loss_grad(x, pe_cache=pe_cache)
        corr += int(np.sum((lg > 0) == yt))
        tot += len(yt)
    return corr / tot, wit


def verify_grad():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 4, (5, 7))
    y = rng.integers(0, 2, 5).astype(np.float64)
    for name, mdl in (("GRU", GRUModel(4, 6, 7)), ("TwoLayerTransformer", TwoLayerTransformer(4, 8, 2, 12, 7))):
        _, _, g = mdl.forward_loss_grad(x, y)
        max_err = 0.0
        eps = 1e-6
        for k, arr in mdl.p.items():
            for idx in range(min(3, arr.size)):
                flat = arr.ravel()
                old = flat[idx]
                flat[idx] = old + eps
                lp = mdl.forward_loss_grad(x, y)[1]
                flat[idx] = old - eps
                lm = mdl.forward_loss_grad(x, y)[1]
                flat[idx] = old
                num = (lp - lm) / (2 * eps)
                max_err = max(max_err, abs(num - g[k].ravel()[idx]))
        assert max_err < 1e-8, (name, max_err)
        print(f"finite-diff grad check {name}: max_err={max_err:.2e}")


def check_summary():
    data = json.loads((HERE / "baseline_results.json").read_text())
    expected = {
        "bin_gru": (12, 433, 12),
        "bin_tf2": (12, 4401, 12),
        "opq_gru": (12, 1857, 4),
        "opq_tf2": (12, 4625, 12),
    }
    for tag, (n_runs, n_params, n_wit) in expected.items():
        recs = data[tag]
        assert len(recs) == n_runs
        assert all(r["params"] == n_params for r in recs)
        wit_count = sum(r["witness"] is not None for r in recs)
        assert wit_count == n_wit, (tag, wit_count, n_wit)
        mean_acc = 100.0 * sum(r["long_iid"] for r in recs) / n_runs
        perfect = sum(r["long_iid"] == 1.0 and r["witness"] is None for r in recs)
        print(f"{tag:8s} params={n_params:4d} mean_long_iid={mean_acc:6.2f}% witnesses={wit_count:2d}/12 perfect_uncert={perfect:2d}/12")
    assert [r["tape_sha256"] for r in data["bin_gru"]] == [r["tape_sha256"] for r in data["bin_tf2"]]
    assert [r["tape_sha256"] for r in data["opq_gru"]] == [r["tape_sha256"] for r in data["opq_tf2"]]
    print("baseline summary and paired tape digests verified")


def run_suite(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    pe_bin = {n: sin_pe(n, 16) for n in list(range(3, 41)) + BIN_TF_LENS}
    pe_opq = {n: sin_pe(n, 16) for n in list(range(3, 41)) + OPQ_TF_LENS}
    opq_cases = load_opaque_cases()
    summary = {}
    for tag, items in [
        ("bin_gru", [(s, None) for s in BIN_SEEDS]),
        ("bin_tf2", [(s, None) for s in BIN_SEEDS]),
        ("opq_gru", opq_cases),
        ("opq_tf2", opq_cases),
    ]:
        t0 = time.time()
        recs = []
        for s, roles in items:
            p = out_dir / f"{tag}_{s}.json"
            if p.exists():
                recs.append(json.loads(p.read_text()))
                continue
            if tag == "bin_gru":
                mdl = GRUModel(2, 8, s)
                tape = adam_train_binary(mdl, s, lr=3e-3)
                acc, wit = eval_binary(mdl, BIN_LONG_LENS)
            elif tag == "bin_tf2":
                mdl = TwoLayerTransformer(2, 16, 2, 32, s)
                tape = adam_train_binary(mdl, s, lr=3e-3, pe_cache=pe_bin)
                acc, wit = eval_binary(mdl, BIN_TF_LENS, pe_cache=pe_bin)
            elif tag == "opq_gru":
                mdl = GRUModel(16, 16, s)
                tape = adam_train_opaque(mdl, s, roles, lr=3e-3)
                acc, wit = eval_opaque(mdl, roles, OPQ_LONG_LENS, s)
            else:
                mdl = TwoLayerTransformer(16, 16, 2, 32, s)
                tape = adam_train_opaque(mdl, s, roles, lr=3e-3, pe_cache=pe_opq)
                acc, wit = eval_opaque(mdl, roles, OPQ_TF_LENS, s, pe_cache=pe_opq)
            rec = dict(tag=tag, seed=s, params=mdl.n_params(), tape_sha256=tape, long_iid=acc, witness=wit)
            p.write_text(json.dumps(rec, sort_keys=True) + "\n")
            recs.append(rec)
        summary[tag] = recs
        print(f"done {tag} ({time.time() - t0:.1f}s)", flush=True)
    (out_dir / "baseline_results.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    if "--verify-grad" in sys.argv:
        verify_grad()
    elif "--run" in sys.argv:
        idx = sys.argv.index("--run")
        run_suite(Path(sys.argv[idx + 1]))
    else:
        check_summary()

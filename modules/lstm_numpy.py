"""A small LSTM forecaster written in plain NumPy (no PyTorch / TensorFlow needed).

Architecture: LSTM over an input sequence -> last hidden state, joined with the
static inputs of the target hour -> dense layer (ReLU) -> one output.
Trained with the Adam optimiser on the mean absolute error (L1 loss).
"""
import numpy as np


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyLSTM:
    def __init__(self, n_seq, n_static, hidden=32, dense=32, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        H, k = hidden, 1.0 / np.sqrt(hidden)
        u = lambda *s: rng.uniform(-k, k, size=s).astype(dtype)
        b = np.zeros(4 * H, dtype=dtype); b[H:2 * H] = 1.0          # forget-gate bias 1: remember by default
        k2 = np.sqrt(2.0 / (H + n_static))
        self.p = {"W": u(n_seq, 4 * H), "U": u(H, 4 * H), "b": b,
                  "W1": (rng.standard_normal((H + n_static, dense)) * k2).astype(dtype), "b1": np.zeros(dense, dtype),
                  "w2": (rng.standard_normal((dense, 1)) * np.sqrt(1.0 / dense)).astype(dtype), "b2": np.zeros(1, dtype)}
        self.H, self.dtype = H, dtype
        self.m = {k_: np.zeros_like(v) for k_, v in self.p.items()}
        self.v = {k_: np.zeros_like(v) for k_, v in self.p.items()}
        self.t = 0

    # ------------------------------------------------------------ forward
    def forward(self, X, S, keep=False):
        p, H = self.p, self.H
        B, T, _ = X.shape
        h = np.zeros((B, H), self.dtype); c = np.zeros((B, H), self.dtype)
        cache = [] if keep else None
        xW = X @ p["W"] + p["b"]                                          # (B, T, 4H), all steps at once
        for t in range(T):
            z = xW[:, t] + h @ p["U"]
            i, f, o = _sig(z[:, :H]), _sig(z[:, H:2 * H]), _sig(z[:, 3 * H:])
            g = np.tanh(z[:, 2 * H:3 * H])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            if keep:
                cache.append((i, f, o, g, c_prev, h_prev, tc))
        cat = np.concatenate([h, S], axis=1)
        a = cat @ p["W1"] + p["b1"]
        r = np.maximum(a, 0)
        y = (r @ p["w2"] + p["b2"])[:, 0]
        if keep:
            self._cache = (X, cache, cat, a, r)
        return y

    # ------------------------------------------------------------ backward
    def backward(self, dy):
        p, H = self.p, self.H
        X, cache, cat, a, r = self._cache
        g_ = {k: np.zeros_like(v) for k, v in p.items()}
        dy = dy[:, None].astype(self.dtype)
        g_["w2"] = r.T @ dy; g_["b2"] = dy.sum(0)
        da = (dy @ p["w2"].T) * (a > 0)
        g_["W1"] = cat.T @ da; g_["b1"] = da.sum(0)
        dh = (da @ p["W1"].T)[:, :H]
        dc = np.zeros_like(dh)
        dZ = np.empty((X.shape[0], X.shape[1], 4 * H), self.dtype)
        for t in reversed(range(X.shape[1])):
            i, f, o, g, c_prev, h_prev, tc = cache[t]
            do = dh * tc
            dc = dc + dh * o * (1 - tc * tc)
            dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f),
                                 dc * i * (1 - g * g), do * o * (1 - o)], axis=1)
            dZ[:, t] = dz
            g_["U"] += h_prev.T @ dz
            dh = dz @ p["U"].T
            dc = dc * f
        g_["W"] = np.einsum("btd,btk->dk", X, dZ)
        g_["b"] = dZ.sum(axis=(0, 1))
        return g_

    # ------------------------------------------------------------ training
    def step(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-12))                           # gradient clipping for stability
        self.t += 1
        for k in self.p:
            g = grads[k] * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(self.dtype)

    def predict(self, X, S, batch=512):
        return np.concatenate([self.forward(X[k:k + batch], S[k:k + batch]) for k in range(0, len(X), batch)])

    def fit(self, X, S, y, Xv, Sv, yv, epochs=40, batch=128, lr=1e-3, patience=6, seed=0):
        """Mini-batch training on the L1 loss; stops when the validation error has not improved for `patience` epochs."""
        rng = np.random.default_rng(seed)
        best, best_p, wait, hist = np.inf, None, 0, []
        idx = np.arange(len(X))
        for ep in range(epochs):
            rng.shuffle(idx)
            for k in range(0, len(idx), batch):
                j = idx[k:k + batch]
                pred = self.forward(X[j], S[j], keep=True)
                self.step(self.backward(np.sign(pred - y[j]) / len(j)), lr=lr)
            tr = np.abs(self.predict(X, S) - y).mean(); va = np.abs(self.predict(Xv, Sv) - yv).mean()
            hist.append((tr, va))
            if va < best - 1e-4:
                best, best_p, wait = va, {k: v.copy() for k, v in self.p.items()}, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        self.p = best_p
        return hist

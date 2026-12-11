"""Second-moment statistics of basket changes, computed from K x K Gram matrices (rows = baskets)."""
import numpy as np


def gram(X):
    X = np.asarray(X, dtype=np.float64)
    return X @ X.T


def centre(G):
    K = G.shape[0]
    H = np.eye(K) - np.full((K, K), 1.0 / K)
    return H @ G @ H


def moments(G, n):
    """S_off, S_diag, V = S_diag - S_off, B_hat = n V / S_off and R = S_off / S_diag."""
    K = G.shape[0]
    d = np.diag(G)
    s_diag = d.mean()
    s_off = (G.sum() - d.sum()) / (K * (K - 1))
    v = s_diag - s_off
    return {
        "s_off": float(s_off),
        "s_diag": float(s_diag),
        "V": float(v),
        "B_hat": float(n * v / s_off) if s_off > 0 else float("nan"),
        "R": float(s_off / s_diag) if s_diag > 0 else float("nan"),
    }


def jackknife_se(G, stat):
    """Leave-one-basket-out standard error of stat(G)."""
    K = G.shape[0]
    vals = np.array([stat(G[np.ix_(keep, keep)]) for keep in (np.delete(np.arange(K), k) for k in range(K))])
    if not np.all(np.isfinite(vals)):
        return float("nan")
    return float(np.sqrt((K - 1) / K * np.sum((vals - vals.mean()) ** 2)))


def effective_rank(G):
    """exp(entropy) of the eigenvalue distribution of the residual Gram."""
    w = np.clip(np.linalg.eigvalsh(centre(G)), 0.0, None)
    s = w.sum()
    if s <= 0:
        return 0.0
    p = w[w > 0] / s
    return float(np.exp(-(p * np.log(p)).sum()))


def loglog_fit(xs, ys):
    """Least-squares intercept and slope of log y on log x over the positive points."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    ok = np.isfinite(ys) & (ys > 0)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(np.log(xs[ok]), np.log(ys[ok]), 1)
    return float(intercept), float(slope)


def fisher_whiten(delta, p):
    """sqrt(p) * (delta - <p, delta>) per row, flattened: Euclidean products equal Fisher products with F = diag(p) - p
    p^T."""
    centred = delta - (p * delta).sum(-1, keepdims=True)
    return (np.sqrt(p) * centred).reshape(-1)

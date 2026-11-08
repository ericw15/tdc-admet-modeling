"""Exact Gaussian process regression with the Tanimoto kernel.

    k(x, x') = a * <x,x'> / (|x|^2 + |x'|^2 - <x,x'>)

which on binary fingerprints is the Tanimoto coefficient scaled by an amplitude. It is a
valid PSD covariance function on binary and count vectors (Ralaivola et al. 2005); only the
real-valued extension loses that, so this arm is fed binary fingerprint blocks alone.

The posterior mean is a similarity-weighted average of the training labels, so unlike the
tree arms the model conditions on whole-molecule similarity rather than on individual bits.
It also returns a predictive standard deviation, which widens where a test molecule has no
close training neighbour.

Amplitude and noise are fitted by maximising the log marginal likelihood -- no validation
fold, no early stopping. One symmetric eigendecomposition of the training gram matrix makes
that free: the eigenvalues of a*K + s*I are a*lambda + s, so every likelihood evaluation
after the first is O(n) instead of another O(n^3) factorisation.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

LOG2PI = np.log(2.0 * np.pi)
CLIP = 10.0        # robust-scaled descriptors, trimmed so one heavy tail cannot own the metric
JITTER = 1e-8


def gram(A, B):
    """Tanimoto similarity between every row of A and every row of B.

    An all-zero row (an unparseable molecule, whose features load as NaN) has no bits to
    share, so it scores 0 against everything and the GP falls back to the prior mean there.
    """
    dot = A @ B.T
    den = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - dot
    return np.divide(dot, den, out=np.zeros_like(dot), where=den > 0)


def scale(Dtr, Dte):
    """Median/IQR scaling fitted on the training rows, then trimmed.

    RDKit's descriptor list mixes bounded counts with quantities that span forty orders of
    magnitude (Ipc among them) and can come back infinite. Mean/sd scaling lets a single such
    column swallow the Euclidean metric whole, so the spread comes from the IQR and the tails
    are cut. Without this the RBF part is measuring one descriptor.
    """
    Dtr, Dte = (np.where(np.isfinite(X), X, np.nan) for X in (np.asarray(Dtr, np.float64),
                                                              np.asarray(Dte, np.float64)))
    med = np.nanmedian(Dtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q25, q75 = (np.nanpercentile(np.where(np.isnan(Dtr), med, Dtr), q, axis=0) for q in (25, 75))
    spread = np.maximum(q75 - q25, 1e-6)
    return tuple(np.clip((np.where(np.isnan(X), med, X) - med) / spread, -CLIP, CLIP)
                 for X in (Dtr, Dte))


def sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d, 0.0)


def _composite(Xtr, ytr, Xte, binary, cut):
    """GP with k = a1 * Tanimoto(bits) + a2 * RBF(descriptors).

    A sum, not a product: the two parts model additive contributions and their amplitudes are
    then directly comparable, which is the measurement of interest -- how much of the signal
    the kernel finds in the descriptors that the Tanimoto part cannot reach.

    Two kernels with their own length-scale cannot be simultaneously diagonalised, so the
    eigendecomposition trick is gone and every likelihood evaluation needs its own Cholesky.
    Analytic gradients keep that to roughly one factorisation and one inverse per step.
    """
    Ftr, Fte = (np.nan_to_num(X[:, :cut], nan=0.0) for X in (Xtr, Xte))
    Dtr, Dte = scale(Xtr[:, cut:], Xte[:, cut:])
    n, p = len(ytr), Dtr.shape[1]
    T, S = gram(Ftr, Ftr), sqdist(Dtr, Dtr)
    mu = ytr.mean()
    yc = ytr - mu
    v = max(ytr.var(), 1e-6)

    def parts(theta):
        a1, a2, ell, s = np.exp(theta)
        R = np.exp(-0.5 * S / (ell * ell))
        K = a1 * T + a2 * R
        K[np.diag_indices(n)] += s + JITTER
        return a1, a2, ell, s, R, K

    def obj(theta):
        a1, a2, ell, s, R, K = parts(theta)
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(4)
        alpha = cho_solve(c, yc)
        nlml = 0.5 * (yc @ alpha + 2.0 * np.log(np.diag(c[0])).sum() + n * LOG2PI)
        Kinv = cho_solve(c, np.eye(n))
        W = np.outer(alpha, alpha) - Kinv            # dNLML/dtheta = -0.5 tr(W dK/dtheta)
        del Kinv
        WR = W * R                                   # written out rather than building each
        grad = [-0.5 * a1 * np.sum(W * T),           # dK/dtheta, to keep peak memory down
                -0.5 * a2 * np.sum(WR),
                -0.5 * a2 * np.sum(WR * S) / (ell * ell),
                -0.5 * s * np.trace(W)]
        return nlml, np.array(grad)

    theta0 = [np.log(0.5 * v), np.log(0.5 * v), 0.5 * np.log(p), np.log(0.1 * v)]
    bounds = [(np.log(1e-4 * v), np.log(1e2 * v))] * 2 + \
             [(0.5 * np.log(p) - 3.0, 0.5 * np.log(p) + 3.0), (np.log(1e-5 * v), np.log(v))]
    best = minimize(obj, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
    a1, a2, ell, s, R, K = parts(best.x)

    c = cho_factor(K, lower=True)
    alpha = cho_solve(c, yc)
    Kst = a1 * gram(Fte, Ftr) + a2 * np.exp(-0.5 * sqdist(Dte, Dtr) / (ell * ell))
    mean = mu + Kst @ alpha
    self_cov = a1 * Fte.any(axis=1) + a2
    sd = np.sqrt(np.clip(self_cov - np.einsum("ij,ji->i", Kst, cho_solve(c, Kst.T)) + s, 0.0, None))
    print(f"       gp fp {a1:.3f}  desc {a2:.3f}  lengthscale {ell:.2f}  noise {s:.3f}  "
          f"nlml {best.fun:.1f}", flush=True)
    return (np.clip(mean, 0.0, 1.0) if binary else mean), sd


def fit_predict(Xtr, ytr, Xte, binary=False, cut=None):
    """Posterior mean and standard deviation at the test rows.

    With `cut`, the first `cut` columns are binary and go to the Tanimoto kernel while the
    rest are continuous descriptors and go to an added RBF kernel.
    """
    Xtr = np.asarray(Xtr, np.float64)
    Xte = np.asarray(Xte, np.float64)
    ytr = np.asarray(ytr, np.float64)
    if cut is not None:
        return _composite(Xtr, ytr, Xte, binary, cut)
    Xtr = np.nan_to_num(Xtr, nan=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0)
    n = len(ytr)

    lam, V = np.linalg.eigh(gram(Xtr, Xtr))
    lam = np.clip(lam, 0.0, None)              # PSD up to round-off
    mu = ytr.mean()
    z = V.T @ (ytr - mu)
    v = max(ytr.var(), 1e-6)

    def nlml(theta):
        d = np.exp(theta[0]) * lam + np.exp(theta[1])
        return 0.5 * (np.sum(z * z / d) + np.sum(np.log(d)) + n * LOG2PI)

    best = min((minimize(nlml, [np.log(v), np.log(f * v)], method="L-BFGS-B")
                for f in (0.05, 0.3)), key=lambda r: r.fun)
    a, s = np.exp(best.x)

    d = a * lam + s
    Kst = a * gram(Xte, Xtr)
    mean = mu + Kst @ (V @ (z / d))
    W = Kst @ V
    self_cov = a * (Xte.any(axis=1))           # k(x*,x*) = a, or 0 for an all-zero row
    sd = np.sqrt(np.clip(self_cov - np.einsum("ij,ij->i", W, W / d) + s, 0.0, None))
    print(f"       gp amplitude {a:.3f}  noise {s:.3f}  nlml {best.fun:.1f}", flush=True)
    return (np.clip(mean, 0.0, 1.0) if binary else mean), sd


def stack_columns(Xtr, ytr, Xva, Xte, seed, binary=False, folds=5, cut=None):
    """Two stacking columns -- GP posterior mean and sd -- for the train, valid and test rows.

    The training rows get out-of-fold values. A GP that has already seen a row predicts it
    almost exactly (the fitted noise is small, so the posterior nearly interpolates), and a
    model handed those in-fold columns would learn to trust them absolutely and then meet
    honest ones at test time. Valid and test rows come from a GP fitted on all of Xtr, which
    is the same data the model above them is fitted on.

    Passing the sd as well as the mean is the point of using a GP here: it lets the model
    above decide per molecule how far to trust the GP, instead of applying one fixed weight.
    """
    from sklearn.model_selection import KFold, StratifiedKFold

    oof = np.zeros((len(ytr), 2))
    splitter = StratifiedKFold if binary else KFold
    for fit_idx, out_idx in splitter(folds, shuffle=True, random_state=seed).split(Xtr, ytr):
        m, s = fit_predict(Xtr[fit_idx], ytr[fit_idx], Xtr[out_idx], binary, cut)
        oof[out_idx] = np.c_[m, s]
    return (oof,) + tuple(np.c_[fit_predict(Xtr, ytr, X, binary, cut)] for X in (Xva, Xte))

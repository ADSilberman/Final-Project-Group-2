import warnings
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

'''
Linear classifiers and feature scaling in PyTorch (used instead of scikit-learn's LogisticRegression, LinearSVC
and StandardScaler). Each minimizes the same objective as its scikit-learn counterpart with full-batch L-BFGS,
so the solutions match scikit-learn's up to the optimizer tolerance:

  LinearClassifier('multinomial', C)    = LogisticRegression(C):
        0.5 * ||W||^2  +  C * sum_i  w_i * cross_entropy(s_i, y_i)               (intercept not penalized)
  LinearClassifier('squared_hinge', C)  = LinearSVC(C), one-vs-rest:
        0.5 * (||W||^2 + ||b||^2)  +  C * sum_i sum_k  w_i * max(0, 1 - t_ik * s_ik)^2
        with t_ik = +1 for the note's class, -1 otherwise           (liblinear penalizes the intercept too)
  Standardizer(clip)                     = StandardScaler, then optional clipping to +-clip

s_i = x_i W + b are the class scores; w_i = 1, or n / (k * n_class) with class_weight='balanced'.
Inputs may be numpy arrays, scipy sparse matrices or torch tensors; sparse inputs stay sparse (on the GPU if any).
'''

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float64          # L-BFGS needs double precision to converge as tightly as scikit-learn's solvers


def to_tensor(X, dtype=DTYPE, device=DEVICE):
    '''numpy array, scipy sparse matrix or tensor -> tensor (sparse stays sparse, as a coalesced COO tensor).'''
    if sp.issparse(X):
        X = X.tocoo()
        idx = torch.tensor(np.vstack([X.row, X.col]), dtype=torch.long)
        return torch.sparse_coo_tensor(idx, torch.tensor(X.data, dtype=dtype), X.shape,
                                       check_invariants=False).coalesce().to(device)   # scipy input is valid
    if isinstance(X, torch.Tensor):
        return X.to(device, dtype)
    return torch.tensor(np.asarray(X), dtype=dtype, device=device)


class Standardizer:
    '''Mean 0 / std 1 per column (constant columns are only centred), then optional clipping to +-clip,
    e.g. clip=5 so a few extreme notes (3,000-word ones) cannot dominate.'''
    def __init__(self, clip=None, dtype=DTYPE):
        self.clip = clip
        self.dtype = dtype

    def fit(self, X):
        X = to_tensor(X, self.dtype)
        self.mean_ = X.mean(dim=0)
        std = X.std(dim=0, correction=0)
        self.scale_ = torch.where(std > 0, std, torch.ones_like(std))
        return self

    def transform(self, X):
        X = (to_tensor(X, self.dtype) - self.mean_) / self.scale_
        return X if self.clip is None else X.clamp(-self.clip, self.clip)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LinearClassifier:
    '''Multiclass linear classifier; loss='multinomial' (logistic regression) or 'squared_hinge' (linear SVM).
    scaler: optional Standardizer applied to the inputs (fit on the training data in fit()).'''
    def __init__(self, loss, C=1.0, class_weight=None, scaler=None, max_iter=5000, tol=1e-9):
        if loss not in ('multinomial', 'squared_hinge'):
            raise ValueError(f'unknown loss {loss!r}')
        self.loss, self.C, self.class_weight, self.scaler = loss, C, class_weight, scaler
        self.max_iter, self.tol = max_iter, tol

    def _inputs(self, X):
        X = to_tensor(X)
        return X if self.scaler is None else self.scaler.transform(X)

    def _scores(self, X):
        return (torch.sparse.mm(X, self.coef_) if X.is_sparse else X @ self.coef_) + self.intercept_

    def fit(self, X, y):
        if self.scaler is not None:
            self.scaler.fit(X)
        X = self._inputs(X)
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        y_t = torch.tensor(codes, device=DEVICE)
        n, k = X.shape[0], len(self.classes_)
        sample_w = torch.ones(n, dtype=DTYPE, device=DEVICE)
        if self.class_weight == 'balanced':
            counts = torch.bincount(y_t, minlength=k).to(DTYPE)
            sample_w = (n / (k * counts))[y_t]
        target = -torch.ones(n, k, dtype=DTYPE, device=DEVICE)
        target[torch.arange(n, device=DEVICE), y_t] = 1.0

        W = self.coef_ = torch.zeros(X.shape[1], k, dtype=DTYPE, device=DEVICE, requires_grad=True)
        b = self.intercept_ = torch.zeros(k, dtype=DTYPE, device=DEVICE, requires_grad=True)
        # X and X^T in CSR, made once: autograd would re-transpose a sparse X on every backward pass (~5x slower)
        X_fit, X_T = (X.to_sparse_csr(), X.t().coalesce().to_sparse_csr()) if X.is_sparse else (X, X.T)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=self.max_iter, tolerance_grad=self.tol,
                                tolerance_change=1e-14, history_size=20, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            with torch.no_grad():
                s = X_fit @ W + b
            s.requires_grad_(True)
            if self.loss == 'multinomial':
                data = (sample_w * F.cross_entropy(s, y_t, reduction='none')).sum()
                penalty = 0.5 * W.pow(2).sum()
            else:
                data = (sample_w[:, None] * (1 - target * s).clamp(min=0).pow(2)).sum()
                penalty = 0.5 * (W.pow(2).sum() + b.pow(2).sum())
            objective = (penalty + self.C * data) / (self.C * n)    # scikit-learn's objective / (C n): same minimum
            objective.backward()                  # gradients of the penalty (on W, b) and of the loss (on s)
            with torch.no_grad():                 # chain rule through s = X W + b
                grad_W, grad_b = X_T @ s.grad, s.grad.sum(dim=0)
                W.grad = grad_W if W.grad is None else W.grad + grad_W
                b.grad = grad_b if b.grad is None else b.grad + grad_b
            return objective

        opt.step(closure)
        self.n_iter_ = opt.state[opt._params[0]]['n_iter']
        if self.n_iter_ >= self.max_iter:
            warnings.warn(f'LinearClassifier({self.loss}) stopped at max_iter={self.max_iter} before converging')
        self.coef_.requires_grad_(False)
        self.intercept_.requires_grad_(False)
        return self

    def decision_function(self, X):
        with torch.no_grad():
            return self._scores(self._inputs(X))

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(dim=1).cpu().numpy()]

    def predict_proba(self, X):
        if self.loss != 'multinomial':
            raise AttributeError('predict_proba needs loss="multinomial"')
        return F.softmax(self.decision_function(X), dim=1).cpu().numpy()

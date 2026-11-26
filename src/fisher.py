"""Fisher projection and Gaussian discriminant classification from first principles."""
import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class FisherLDA(ClassifierMixin, BaseEstimator):
    """Multiclass Fisher LDA with optional isotropic covariance shrinkage.

    alpha=0 is classical LDA; alpha>0 shrinks pooled covariance toward
    trace(covariance)/d * I. No sklearn LDA is used by this estimator.
    """
    def __init__(self, n_components=None, alpha=0.0):
        self.n_components = n_components
        self.alpha = alpha

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        n, d = X.shape
        self.n_features_in_ = d
        self.classes_, counts = np.unique(y, return_counts=True)
        c = len(counts)
        if c < 2 or not 0 <= self.alpha <= 1:
            raise ValueError('At least two classes and alpha in [0,1] required.')
        limit = min(d, c - 1)
        m = limit if self.n_components is None else self.n_components
        if not isinstance(m, (int, np.integer)) or not 1 <= m <= limit:
            raise ValueError('n_components must be an integer in [1,min(d,C-1)].')
        self.priors_ = counts / n
        self.mean_ = X.mean(axis=0)
        self.means_ = np.stack([X[y == k].mean(axis=0) for k in self.classes_])
        self.Sw_ = np.zeros((d, d))
        self.Sb_ = np.zeros((d, d))
        for k, nk, mu in zip(self.classes_, counts, self.means_):
            centered = X[y == k] - mu
            self.Sw_ += centered.T @ centered
            diff = mu - self.mean_
            self.Sb_ += nk * np.outer(diff, diff)
        cov = self.Sw_ / n
        self.covariance_ = (1-self.alpha)*cov + self.alpha*np.trace(cov)/d*np.eye(d)
        self.Sw_effective_ = n*self.covariance_
        try:
            vals, vecs = eigh(self.Sb_, self.Sw_effective_)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Within-class scatter is not positive definite; use alpha > 0.') from exc
        order = np.argsort(vals)[::-1]
        self.all_eigenvalues_ = np.maximum(vals[order[:limit]], 0)
        self.eigenvalues_ = self.all_eigenvalues_[:m]
        total = self.all_eigenvalues_.sum()
        self.explained_ratio_ = self.eigenvalues_ / total if total else np.zeros(m)
        self.W_ = vecs[:, order[:m]]
        for j in range(m):
            if self.W_[np.argmax(np.abs(self.W_[:,j])),j] < 0:
                self.W_[:,j] *= -1
        means_z = (self.means_ - self.mean_) @ self.W_
        cov_z = self.W_.T @ self.covariance_ @ self.W_
        self.coef_ = np.linalg.solve(cov_z, means_z.T).T
        self.intercept_ = np.log(self.priors_) - .5*np.sum(means_z*self.coef_,axis=1)
        return self

    def transform(self, X):
        check_is_fitted(self, 'W_')
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Wrong number of input features.')
        return (X - self.mean_) @ self.W_

    def decision_function(self, X):
        return self.transform(X) @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        scores = self.decision_function(X)
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

"""
Regresión logística ordinal (modelo de odds proporcionales) compatible con scikit-learn.

El resultado de un partido tiene un orden natural: gana A (0) < empate (1) < gana B (2).
La regresión logística multinomial lo ignora y estima un vector de pesos por clase.
El modelo ordinal usa un único puntaje s = x·β y dos umbrales θ0 < θ1:

    P(y <= k | x) = σ(θk − s),   k = 0, 1        (σ = función logística)

    P(gana A) = σ(θ0 − s)
    P(empate) = σ(θ1 − s) − σ(θ0 − s)
    P(gana B) = 1 − σ(θ1 − s)

Un puntaje alto empuja hacia "gana B". El empate recibe más probabilidad cuando el
puntaje cae entre los dos umbrales, es decir, cuando los equipos están parejos.
Es la idea de los modelos de rating ordenados usados en fútbol (Bunker et al., 2024).

Se ajusta por máxima verosimilitud con penalización L2 sobre β, con la misma
convención que LogisticRegression: pérdida = −log-verosimilitud + ||β||² / (2C).
scikit-learn no trae este modelo (statsmodels sí, como OrderedModel, pero no está
entre las dependencias del proyecto), por eso se implementa aquí con scipy.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


class RegresionLogisticaOrdinal(ClassifierMixin, BaseEstimator):
    """Regresión logística ordinal para 3 clases ordenadas (0 < 1 < 2)."""

    def __init__(self, C=1.0):
        self.C = C

    @staticmethod
    def _probabilidades(s, theta0, theta1):
        F0, F1 = expit(theta0 - s), expit(theta1 - s)
        return np.column_stack([F0, F1 - F0, 1 - F1])

    def _desempacar(self, w):
        # θ1 = θ0 + exp(δ) garantiza θ0 < θ1 sin restricciones en la optimización
        beta, theta0, delta = w[:-2], w[-2], w[-1]
        return beta, theta0, theta0 + np.exp(delta)

    def _perdida(self, w, X, y):
        beta, theta0, theta1 = self._desempacar(w)
        P = self._probabilidades(X @ beta, theta0, theta1)
        p_real = np.clip(P[np.arange(len(y)), y], 1e-12, None)
        return -np.log(p_real).sum() + beta @ beta / (2 * self.C)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.classes_ = np.array([0, 1, 2])
        # punto de partida: β = 0 y umbrales en las frecuencias acumuladas de las clases
        acum = np.clip(np.cumsum(np.bincount(y, minlength=3))[:2] / len(y), 0.01, 0.99)
        logit = np.log(acum / (1 - acum))
        w0 = np.r_[np.zeros(X.shape[1]), logit[0], np.log(max(logit[1] - logit[0], 1e-3))]
        opt = minimize(self._perdida, w0, args=(X, y), method="L-BFGS-B")
        self.coef_, self.theta0_, self.theta1_ = self._desempacar(opt.x)
        self.n_iter_ = opt.nit
        return self

    def predict_proba(self, X):
        return self._probabilidades(np.asarray(X, float) @ self.coef_, self.theta0_, self.theta1_)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

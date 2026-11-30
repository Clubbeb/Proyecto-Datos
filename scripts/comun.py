"""
Definiciones compartidas por los scripts del proyecto: clases, checkpoints,
conjuntos de variables, métricas (log-loss, accuracy, RPS) y el remuestreo
bootstrap por partido.

Se importa desde los demás scripts con `from comun import ...`; por eso todos
se ejecutan desde la raíz del repo como `python scripts/XX_nombre.py`.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

CLASES = [0, 1, 2]                 # 0 = gana A, 1 = empate, 2 = gana B
NOMBRES_CLASE = ["gana A", "empate", "gana B"]
CHECKPOINTS = [15, 30, 45, 60, 75]

BASE = ["goal_diff", "gd_x_t", "t"]
JUEGO = ["xg_diff", "tiros_diff", "al_arco_diff"]
CONTEXTO = ["elo_diff", "rank_diff", "value_diff", "host_diff", "rest_diff", "is_knockout"]
CONJUNTOS = {
    "base": BASE,
    "+juego": BASE + JUEGO,
    "+contexto": BASE + JUEGO + CONTEXTO,
}
COLS_PROB = ["p_A", "p_E", "p_B"]  # columnas de probabilidad en predicciones.csv


def suavizar(P, a=0.02):
    """Suavizado mínimo hacia la uniforme para evitar log-loss infinito (sobre todo en KNN)."""
    return (1 - a) * P + a / len(CLASES)


def rps(y, P):
    """Ranked Probability Score promedio (Constantinou y Fenton, 2012); menor es mejor."""
    return rps_por_fila(y, P).mean()


def rps_por_fila(y, P):
    """RPS de cada instancia. Respeta el orden gana A < empate < gana B."""
    Y = np.eye(len(CLASES))[y]
    return np.sum((np.cumsum(P, 1) - np.cumsum(Y, 1))[:, :-1] ** 2, 1) / (len(CLASES) - 1)


def log_loss_por_fila(y, P):
    """Log-loss de cada instancia: -log de la probabilidad asignada a la clase real."""
    return -np.log(P[np.arange(len(y)), y])


def metricas(y, P):
    """Accuracy, log-loss y RPS de un conjunto de predicciones."""
    return {"accuracy": accuracy_score(y, P.argmax(1)),
            "log_loss": log_loss(y, P, labels=CLASES),
            "rps": rps(y, P)}


def metricas_por_t(df, P):
    """Métricas separadas por checkpoint (df debe tener columnas t e y)."""
    filas = []
    for t in CHECKPOINTS:
        m = (df["t"] == t).values
        filas.append({"t": t, **metricas(df.loc[m, "y"].values, P[m])})
    return pd.DataFrame(filas)


def remuestreos_por_partido(grupos, n=500, semilla=0):
    """
    Genera n remuestreos bootstrap de partidos (no de filas): en cada uno se
    sortean partidos con reemplazo y se devuelven los índices de todas sus filas.
    Así se respeta que las cinco instancias de un partido están correlacionadas.
    """
    rng = np.random.default_rng(semilla)
    indices = pd.Series(np.arange(len(grupos))).groupby(np.asarray(grupos)).indices
    ids = np.array(list(indices))
    for _ in range(n):
        muestra = rng.choice(ids, size=len(ids), replace=True)
        yield np.concatenate([indices[i] for i in muestra])

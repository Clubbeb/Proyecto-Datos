"""
Análisis de empates y de calibración de las probabilidades.

1. Empates: la literatura reporta que los modelos los subestiman. Se mide, por
   modelo y checkpoint, cuántas veces el empate es la clase más probable
   frente a cuántos empates hay, la probabilidad media asignada al empate y el
   recall del empate. Se agrega la matriz de confusión de la Regresión Logística.
2. Partidos empatados en el checkpoint: probabilidad media de empate que da
   cada modelo frente a la frecuencia real con que esos partidos terminan
   empatados. Muestra la limitación del modelo ordinal (ver scripts/ordinal.py).
3. Calibración: diagrama de fiabilidad y ECE por clase (classwise-ECE,
   Kull et al., 2019): para cada clase se agrupan las predicciones en 10
   intervalos de probabilidad y se promedia |frecuencia observada − probabilidad
   media|, ponderado por el tamaño de cada intervalo.

Lee results/predicciones.csv (04_modelos.py) y data/processed/instances.csv.
Genera en results/: empates.csv, matriz_confusion.csv, empate_parcial.csv,
calibracion.csv, fig_empates.png y fig_calibracion.png.

Uso (desde la raíz del repo):
    python scripts/07_empates_calibracion.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from comun import CHECKPOINTS, CLASES, COLS_PROB, NOMBRES_CLASE

MODELOS = ["RegLog", "SVM", "KNN", "Ordinal"]
COLORES = {"RegLog": "#1f6fd1", "SVM": "#e07b00", "KNN": "#2e9d5b", "Ordinal": "#9b4dca"}
EMPATE = 1


def resumen_empates(d):
    """Indicadores de empate para un grupo de predicciones."""
    P, y = d[COLS_PROB].values, d["y"].values
    pred = P.argmax(1)
    return pd.Series({
        "empates_reales": np.mean(y == EMPATE),
        "empates_predichos": np.mean(pred == EMPATE),
        "p_empate_media": P[:, EMPATE].mean(),
        "recall_empate": np.mean(pred[y == EMPATE] == EMPATE),
        "precision_empate": np.mean(y[pred == EMPATE] == EMPATE) if np.any(pred == EMPATE) else np.nan,
    })


def tabla_fiabilidad(y, P, bins=10):
    """Por clase e intervalo de probabilidad: probabilidad media, frecuencia observada y n."""
    filas = []
    bordes = np.linspace(0, 1, bins + 1)
    for k in CLASES:
        p, obs = P[:, k], (y == k).astype(float)
        idx = np.clip(np.digitize(p, bordes[1:-1]), 0, bins - 1)
        for b in range(bins):
            m = idx == b
            if m.any():
                filas.append({"clase": k, "bin": b, "n": m.sum(),
                              "p_media": p[m].mean(), "frec_obs": obs[m].mean()})
    return pd.DataFrame(filas)


def ece_por_clase(y, P, bins=10):
    """Classwise-ECE: promedio sobre clases del error de calibración ponderado por intervalo."""
    f = tabla_fiabilidad(y, P, bins)
    f["err"] = f["n"] * (f["frec_obs"] - f["p_media"]).abs()
    return f.groupby("clase")["err"].sum().mean() / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicciones", default="results/predicciones.csv")
    ap.add_argument("--datos", default="data/processed/instances.csv")
    ap.add_argument("--salida", default="results")
    a = ap.parse_args()

    salida = Path(a.salida)
    pred = pd.read_csv(a.predicciones)
    inst = pd.read_csv(a.datos)[["fotmob_id", "t", "goal_diff"]]
    pred = pred.merge(inst, on=["fotmob_id", "t"], how="left")
    assert pred.goal_diff.notna().all()
    pd.set_option("display.width", 200)

    # 1. Empates por modelo, conjunto de variables y checkpoint
    emp = (pred.groupby(["modelo", "variables", "t"], sort=False)
               .apply(resumen_empates, include_groups=False).reset_index())
    emp.to_csv(salida / "empates.csv", index=False, float_format="%.4f")
    total = (pred.groupby(["modelo", "variables"], sort=False)
                 .apply(resumen_empates, include_groups=False))
    print("== Empates (promedio de los cinco checkpoints) ==")
    print(total.round(3).to_string())

    # matriz de confusión de la Regresión Logística con contexto, por checkpoint y total
    rl = pred[(pred.modelo == "RegLog") & (pred.variables == "+contexto")]
    filas = []
    for t in CHECKPOINTS + ["todos"]:
        d = rl if t == "todos" else rl[rl.t == t]
        cm = confusion_matrix(d.y, d[COLS_PROB].values.argmax(1), labels=CLASES)
        for i, real in enumerate(NOMBRES_CLASE):
            filas.append({"t": t, "real": real, **dict(zip(NOMBRES_CLASE, cm[i]))})
    mc = pd.DataFrame(filas)
    mc.to_csv(salida / "matriz_confusion.csv", index=False)
    print("\n== Matriz de confusión, RegLog +contexto, 520 instancias (filas = real) ==")
    print(mc[mc.t == "todos"].drop(columns="t").to_string(index=False))

    # 2. Partidos empatados en el checkpoint: ¿terminan empatados?
    emp_parc = []
    for t in CHECKPOINTS:
        d = pred[(pred.t == t) & (pred.goal_diff == 0) & (pred.variables == "+contexto")]
        for mod in MODELOS:
            dm = d[d.modelo == mod]
            emp_parc.append({"t": t, "modelo": mod, "n": len(dm),
                             "p_empate_media": dm.p_E.mean(),
                             "frec_empate_final": np.mean(dm.y == EMPATE)})
    emp_parc = pd.DataFrame(emp_parc)
    emp_parc.to_csv(salida / "empate_parcial.csv", index=False, float_format="%.4f")
    print("\n== Partidos empatados en el checkpoint (+contexto) ==")
    print(emp_parc.pivot_table(index="t", columns="modelo", values="p_empate_media")
          .assign(real=emp_parc.groupby("t").frec_empate_final.first(),
                  n=emp_parc.groupby("t").n.first()).round(3).to_string())

    # 3. Calibración
    cal = []
    for (mod, var), d in pred.groupby(["modelo", "variables"], sort=False):
        cal.append({"modelo": mod, "variables": var,
                    "ece": ece_por_clase(d.y.values, d[COLS_PROB].values),
                    **{f"ece_t{t}": ece_por_clase(d[d.t == t].y.values, d[d.t == t][COLS_PROB].values, bins=5)
                       for t in CHECKPOINTS}})
    cal = pd.DataFrame(cal)
    cal.to_csv(salida / "calibracion.csv", index=False, float_format="%.4f")
    print("\n== Classwise-ECE (10 intervalos; por checkpoint, 5 intervalos) ==")
    print(cal.round(3).to_string(index=False))

    # Figura de empates: matriz de confusión + empates parciales
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
    m = mc[mc.t == "todos"][NOMBRES_CLASE].values
    ax1.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, f"{m[i, j]}\n({m[i, j] / m[i].sum():.0%})", ha="center", va="center",
                     fontsize=8, color="white" if m[i, j] / m[i].sum() > 0.6 else "black")
    ax1.set_xticks(range(3), NOMBRES_CLASE)
    ax1.set_yticks(range(3), NOMBRES_CLASE)
    ax1.set_xlabel("Clase más probable (predicha)")
    ax1.set_ylabel("Resultado real a los 90'")
    ax1.set_title("(a) Regresión logística +contexto", fontsize=10)

    real = emp_parc.groupby("t").frec_empate_final.first()
    ax2.plot(real.index, real.values, color="black", marker="s", lw=2, label="Frecuencia real")
    for mod in ["RegLog", "Ordinal"]:
        g = emp_parc[emp_parc.modelo == mod]
        ax2.plot(g.t, g.p_empate_media, marker="o", color=COLORES[mod], label=f"{mod}: P(empate) media")
    ax2.set_xticks(CHECKPOINTS, [f"{t}'" for t in CHECKPOINTS])
    ax2.set_ylim(0, 0.7)
    ax2.set_xlabel("Minuto del checkpoint")
    ax2.set_ylabel("Proporción / probabilidad")
    ax2.set_title("(b) Partidos empatados en el checkpoint", fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)
    for lado in ["top", "right"]:
        ax2.spines[lado].set_visible(False)
    plt.tight_layout()
    plt.savefig(salida / "fig_empates.png", dpi=200, bbox_inches="tight")

    # Diagrama de fiabilidad: las tres clases juntas, modelos con +contexto
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", color="#555555", lw=1, label="Calibración perfecta")
    for mod in MODELOS:
        d = pred[(pred.modelo == mod) & (pred.variables == "+contexto")]
        f = tabla_fiabilidad(d.y.values, d[COLS_PROB].values)
        f = f.groupby("bin").apply(lambda g: pd.Series({
            "p": np.average(g.p_media, weights=g.n), "o": np.average(g.frec_obs, weights=g.n),
            "n": g.n.sum()}), include_groups=False)
        f = f[f.n >= 10]   # intervalos con muy pocas predicciones no son informativos
        e = cal[(cal.modelo == mod) & (cal.variables == "+contexto")].ece.iloc[0]
        ax.plot(f.p, f.o, marker="o", ms=4, color=COLORES[mod], label=f"{mod} (ECE {e:.3f})")
    ax.set_xlabel("Probabilidad predicha")
    ax.set_ylabel("Frecuencia observada")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    plt.tight_layout()
    plt.savefig(salida / "fig_calibracion.png", dpi=200, bbox_inches="tight")
    print(f"\nResultados guardados en {salida}/")


if __name__ == "__main__":
    main()

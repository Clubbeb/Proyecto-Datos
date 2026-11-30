"""
Comparación pareada entre conjuntos de variables y entre modelos (objetivo 2).

Los intervalos de 04_modelos.py son de cada modelo por separado y se solapan
casi siempre. Pero todos los modelos se evalúan sobre los MISMOS partidos, así
que lo correcto es comparar la diferencia partido a partido: se calcula la
diferencia de log-loss (y de RPS) de cada instancia entre dos variantes y se
hace bootstrap por partido sobre esa diferencia. Como los dos modelos fallan en
los mismos partidos difíciles, buena parte del ruido se cancela y el intervalo
de la diferencia es mucho más angosto.

Lee results/predicciones.csv (generado por 04_modelos.py).
Genera:
    results/comparacion_pareada.csv  diferencia media, IC 95 % y proporción de
                                      remuestreos en que B no mejora a A
    results/fig_comparacion_pareada.png

Uso (desde la raíz del repo):
    python scripts/06_comparacion_pareada.py
    python scripts/06_comparacion_pareada.py --remuestreos 2000
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import (CHECKPOINTS, COLS_PROB, log_loss_por_fila, remuestreos_por_partido,
                   rps_por_fila)

# (nombre, variante A, variante B): se reporta B − A, negativo = B es mejor
COMPARACIONES = [
    ("+juego vs. base", "base", "+juego"),
    ("+contexto vs. +juego", "+juego", "+contexto"),
    ("+contexto vs. base", "base", "+contexto"),
]
MODELOS = ["RegLog", "SVM", "KNN"]
ENTRE_MODELOS = [("SVM vs. RegLog", "RegLog", "SVM"), ("KNN vs. RegLog", "RegLog", "KNN"),
                 ("Ordinal vs. RegLog", "RegLog", "Ordinal")]


def errores(pred, modelo, variables):
    """Log-loss y RPS de cada instancia de una variante, ordenadas por (partido, t)."""
    d = pred[(pred.modelo == modelo) & (pred.variables == variables)]
    d = d.sort_values(["fotmob_id", "t"]).reset_index(drop=True)
    P, y = d[COLS_PROB].values, d["y"].values
    return d[["fotmob_id", "t"]], log_loss_por_fila(y, P), rps_por_fila(y, P)


def comparar(claves, dif, n, semilla):
    """Media de la diferencia, IC 95 % por bootstrap de partidos y prop. de remuestreos >= 0."""
    filas = []
    t = claves["t"].values
    mascaras = {tt: t == tt for tt in CHECKPOINTS}
    mascaras["todos"] = np.ones(len(t), bool)
    boot = {k: [] for k in mascaras}
    for idx in remuestreos_por_partido(claves["fotmob_id"].values, n=n, semilla=semilla):
        for k, m in mascaras.items():
            boot[k].append(dif[idx][m[idx]].mean())
    for k, m in mascaras.items():
        b = np.array(boot[k])
        filas.append({"t": k, "dif": dif[m].mean(),
                      "ic_lo": np.percentile(b, 2.5), "ic_hi": np.percentile(b, 97.5),
                      "p_no_mejora": np.mean(b >= 0)})
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predicciones", default="results/predicciones.csv")
    ap.add_argument("--salida", default="results")
    ap.add_argument("--remuestreos", type=int, default=1000)
    a = ap.parse_args()

    pred = pd.read_csv(a.predicciones)
    salida = Path(a.salida)

    pares = [(mod, nombre, mod, va, mod, vb) for mod in MODELOS for nombre, va, vb in COMPARACIONES]
    pares += [("+contexto", nombre, ma, "+contexto", mb, "+contexto") for nombre, ma, mb in ENTRE_MODELOS]

    filas = []
    for grupo, nombre, ma, va, mb, vb in pares:
        claves, ll_a, rps_a = errores(pred, ma, va)
        claves_b, ll_b, rps_b = errores(pred, mb, vb)
        assert claves.equals(claves_b), "las dos variantes deben tener las mismas instancias"
        for metrica, dif in [("log_loss", ll_b - ll_a), ("rps", rps_b - rps_a)]:
            for f in comparar(claves, dif, a.remuestreos, semilla=0):
                filas.append({"grupo": grupo, "comparacion": nombre, "metrica": metrica, **f})

    res = pd.DataFrame(filas)
    res.to_csv(salida / "comparacion_pareada.csv", index=False, float_format="%.4f")

    ll = res[res.metrica == "log_loss"]
    tabla = ll.assign(texto=[f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if hi < 0 or lo > 0 else ''}"
                             for d, lo, hi in zip(ll.dif, ll.ic_lo, ll.ic_hi)])
    tabla = tabla.pivot_table(index=["grupo", "comparacion"], columns="t", values="texto",
                              aggfunc="first", sort=False)[CHECKPOINTS + ["todos"]]
    pd.set_option("display.width", 250)
    print("Δ log-loss pareado = B − A (negativo: B es mejor), IC 95 % bootstrap por partido")
    print("* = el intervalo no incluye el 0\n")
    print(tabla.to_string())

    # Figura: diferencia pareada por checkpoint, un panel por comparación de variables
    fig, ejes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    colores = {"RegLog": "#1f6fd1", "SVM": "#e07b00", "KNN": "#2e9d5b"}
    for ax, (nombre, _, _) in zip(ejes, COMPARACIONES):
        for i, mod in enumerate(MODELOS):
            g = ll[(ll.grupo == mod) & (ll.comparacion == nombre) & (ll.t != "todos")]
            x = np.array(CHECKPOINTS) + (i - 1) * 1.5
            ax.errorbar(x, g.dif, yerr=[g.dif - g.ic_lo, g.ic_hi - g.dif], marker="o", ms=4,
                        capsize=3, lw=1.4, color=colores[mod], label=mod)
        ax.axhline(0, color="#555555", lw=1, ls="--")
        ax.set_title(nombre, fontsize=10)
        ax.set_xticks(CHECKPOINTS)
        ax.set_xticklabels([f"{t}'" for t in CHECKPOINTS])
        ax.set_xlabel("Minuto del checkpoint")
        ax.grid(axis="y", alpha=0.3)
        for lado in ["top", "right"]:
            ax.spines[lado].set_visible(False)
    ejes[0].set_ylabel("Δ log-loss pareado\n(negativo = mejora)")
    ejes[0].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(salida / "fig_comparacion_pareada.png", dpi=200, bbox_inches="tight")
    print(f"\nResultados guardados en {salida}/comparacion_pareada.csv y fig_comparacion_pareada.png")


if __name__ == "__main__":
    main()

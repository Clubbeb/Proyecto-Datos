"""
Análisis exploratorio del dataset final, con la figura para el informe.

Cuatro paneles:
  (a) Distribución del resultado a los 90', en fase de grupos y eliminatoria.
  (b) Cuánto decide el marcador parcial: en cada checkpoint, proporción de
      partidos en que el equipo que va ganando gana, y de partidos empatados
      que terminan empatados.
  (c) Información in-game disponible: tiros y xG medios por equipo hasta t.
  (d) Contexto previo: diferencia de Elo (A − B) según el resultado final.

Lee data/processed/instances.csv (generado por 03_construir_dataset.py).
Genera results/exploracion.csv y results/fig_exploracion.png.

Uso (desde la raíz del repo):
    python scripts/08_exploracion.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import CHECKPOINTS, NOMBRES_CLASE

COLOR = "#1f6fd1"
GRIS = "#8c8c8c"


def por_checkpoint(df):
    """Resumen del estado del partido en cada checkpoint."""
    filas = []
    for t, g in df.groupby("t"):
        ventaja = g[g.goal_diff != 0]
        lider_gana = (((ventaja.goal_diff > 0) & (ventaja.y == 0)) |
                      ((ventaja.goal_diff < 0) & (ventaja.y == 2)))
        empatados = g[g.goal_diff == 0]
        filas.append({
            "t": t,
            "partidos_con_ventaja": len(ventaja),
            "lider_gana": lider_gana.mean(),
            "partidos_empatados": len(empatados),
            "empatados_terminan_empate": (empatados.y == 1).mean(),
            "tiros_por_equipo": (g.tiros_A + g.tiros_B).mean() / 2,
            "al_arco_por_equipo": (g.al_arco_A + g.al_arco_B).mean() / 2,
            "xg_por_equipo": (g.xg_A + g.xg_B).mean() / 2,
        })
    return pd.DataFrame(filas)


def estilo(ax):
    ax.grid(axis="y", alpha=0.3)
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="data/processed/instances.csv")
    ap.add_argument("--salida", default="results")
    a = ap.parse_args()

    df = pd.read_csv(a.datos)
    partidos = df.drop_duplicates("fotmob_id")
    salida = Path(a.salida)
    pd.set_option("display.width", 200)

    print(f"{len(df)} instancias, {len(partidos)} partidos "
          f"({(partidos.is_knockout == 0).sum()} de grupos, {partidos.is_knockout.sum()} eliminatorios)")
    print("\nResultado a los 90' por fase:")
    fase = partidos.is_knockout.map({0: "grupos", 1: "eliminatoria"})
    resultado = pd.Categorical(partidos.y.map(dict(enumerate(NOMBRES_CLASE))), NOMBRES_CLASE)
    print(pd.crosstab(fase, resultado, margins=True, margins_name="total"))
    print(f"\nDesviación estándar de la diferencia de Elo: {partidos.elo_diff.std() * 100:.0f} puntos")
    print(f"El equipo A es el favorito por Elo en el {np.mean(partidos.elo_diff > 0):.0%} de los partidos")

    resumen = por_checkpoint(df)
    resumen.to_csv(salida / "exploracion.csv", index=False, float_format="%.4f")
    print("\nEstado del partido por checkpoint:")
    print(resumen.round(3).to_string(index=False))

    fig, ejes = plt.subplots(2, 2, figsize=(10, 7))
    (ax1, ax2), (ax3, ax4) = ejes

    # (a) resultado por fase
    tabla = pd.crosstab(partidos.is_knockout, partidos.y).reindex(columns=[0, 1, 2], fill_value=0)
    x = np.arange(3)
    ax1.bar(x - 0.2, tabla.loc[0], 0.4, color=COLOR, label=f"Grupos ({tabla.loc[0].sum()})")
    ax1.bar(x + 0.2, tabla.loc[1], 0.4, color=GRIS, label=f"Eliminatoria ({tabla.loc[1].sum()})")
    ax1.set_xticks(x, NOMBRES_CLASE)
    ax1.set_ylabel("Partidos")
    ax1.set_title("(a) Resultado a los 90'", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    estilo(ax1)

    # (b) cuánto decide el marcador parcial
    ax2.plot(resumen.t, resumen.lider_gana, marker="o", color=COLOR, label="El que va ganando, gana")
    ax2.plot(resumen.t, resumen.empatados_terminan_empate, marker="s", color=GRIS,
             label="Empatado, termina empatado")
    for _, r in resumen.iterrows():
        ax2.annotate(f"n={r.partidos_con_ventaja:.0f}", (r.t, r.lider_gana), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=7, color=COLOR)
        ax2.annotate(f"n={r.partidos_empatados:.0f}", (r.t, r.empatados_terminan_empate),
                     textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7, color=GRIS)
    ax2.set_xticks(CHECKPOINTS, [f"{t}'" for t in CHECKPOINTS])
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Proporción de partidos")
    ax2.set_title("(b) El marcador parcial y el resultado final", fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    estilo(ax2)

    # (c) información in-game acumulada
    ax3.plot(resumen.t, resumen.tiros_por_equipo, marker="o", color=COLOR, label="Tiros")
    ax3.plot(resumen.t, resumen.al_arco_por_equipo, marker="o", color=GRIS, label="Tiros al arco")
    ax3b = ax3.twinx()
    ax3b.plot(resumen.t, resumen.xg_por_equipo, marker="^", ls="--", color="#e07b00", label="xG")
    ax3b.set_ylabel("xG acumulado por equipo", color="#e07b00")
    ax3b.spines["top"].set_visible(False)
    ax3.set_xticks(CHECKPOINTS, [f"{t}'" for t in CHECKPOINTS])
    ax3.set_xlabel("Minuto del checkpoint")
    ax3.set_ylabel("Promedio acumulado por equipo")
    ax3.set_title("(c) Tiros y xG acumulados hasta el checkpoint", fontsize=10)
    lineas = ax3.get_legend_handles_labels()
    lineas_b = ax3b.get_legend_handles_labels()
    ax3.legend(lineas[0] + lineas_b[0], lineas[1] + lineas_b[1], frameon=False, fontsize=8, loc="upper left")
    estilo(ax3)

    # (d) diferencia de Elo según el resultado
    datos = [partidos.loc[partidos.y == k, "elo_diff"] * 100 for k in range(3)]
    ax4.boxplot(datos, tick_labels=NOMBRES_CLASE, widths=0.5,
                medianprops={"color": COLOR, "lw": 2}, flierprops={"markersize": 3})
    rng = np.random.default_rng(0)
    for k, d in enumerate(datos):
        ax4.scatter(k + 1 + rng.uniform(-0.12, 0.12, len(d)), d, s=8, alpha=0.5, color=GRIS, zorder=3)
    ax4.axhline(0, color="#555555", lw=1, ls="--")
    ax4.set_ylabel("Diferencia de Elo A − B (puntos)")
    ax4.set_xlabel("Resultado a los 90'")
    ax4.set_title("(d) Fuerza previa de los equipos", fontsize=10)
    estilo(ax4)

    plt.tight_layout()
    plt.savefig(salida / "fig_exploracion.png", dpi=200, bbox_inches="tight")
    print(f"\nResultados guardados en {salida}/exploracion.csv y fig_exploracion.png")


if __name__ == "__main__":
    main()

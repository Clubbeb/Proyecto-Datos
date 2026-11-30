"""
Construye el dataset final de 520 instancias (104 partidos x 5 checkpoints).

  1. Lee los tiros de los 104 JSON de FotMob (sección shotmap).
  2. Para cada checkpoint t acumula por equipo el xG, los tiros y los tiros al
     arco hasta t. Solo cuentan el 1.er y 2.º tiempo; el checkpoint 45 incluye
     el añadido del primer tiempo. Los autogoles no cuentan como tiro.
  3. Calcula los goles hasta t y la etiqueta y (resultado a los 90'). Los
     autogoles vienen registrados con el equipo que los comete: se suman al
     rival, y se verifica contra el marcador oficial de D2 (104 de 104).
  4. Agrega el contexto previo de D2 y expresa todo como diferencias A − B.

Versión en script de notebooks/03_tiros_y_dataset.ipynb.
Requiere haber ejecutado 02_union_partidos.py (usa mapa_d1_d2.csv).

Lee:     data/d1/matches/*.json, data/d2/matches.csv, data/d2/match_prediction_features.csv
Genera:  data/processed/estado_d1.csv y data/processed/instances.csv

Uso (desde la raíz del repo):
    python scripts/03_construir_dataset.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from comun import CHECKPOINTS

PERIODOS_90 = ["FirstHalf", "SecondHalf"]   # sin prórroga ni tanda de penales


def tiros_de_partido(ruta):
    """Una fila por tiro, con minuto, periodo, equipo, xG y si fue al arco o autogol."""
    d = json.load(open(ruta, encoding="utf-8"))
    g = d["general"]
    shots = (d["content"].get("shotmap") or {}).get("shots", [])
    return pd.DataFrame([{
        "fotmob_id": int(g["matchId"]),
        "home_id": g["homeTeam"]["id"], "home": g["homeTeam"]["name"],
        "away_id": g["awayTeam"]["id"], "away": g["awayTeam"]["name"],
        "team_id": s.get("teamId"),
        "min": s.get("min"), "min_added": s.get("minAdded"), "period": s.get("period"),
        "evento": s.get("eventType"), "xg": s.get("expectedGoals"),
        "al_arco": s.get("isOnTarget"), "autogol": s.get("isOwnGoal"),
    } for s in shots])


def hasta(df, t):
    """Eventos ocurridos hasta el checkpoint t (el 45 incluye el añadido del 1.er tiempo)."""
    if t < 45:
        return df[(df.period == "FirstHalf") & (df["min"] <= t)]
    if t == 45:
        return df[df.period == "FirstHalf"]
    return df[(df.period == "FirstHalf") | ((df.period == "SecondHalf") & (df["min"] <= t))]


def estado_tiros(tiros):
    """xG, tiros y tiros al arco acumulados por equipo en cada checkpoint."""
    t90 = tiros[tiros.period.isin(PERIODOS_90)].copy()
    t90["xg"] = t90["xg"].fillna(0)          # los únicos tiros sin xG son los autogoles
    t90["lado"] = np.where(t90.team_id == t90.home_id, "A", "B")
    filas = []
    for mid, g in t90.groupby("fotmob_id"):
        for t in CHECKPOINTS:
            h = hasta(g, t)
            intentos = h[~h.autogol.astype(bool)]   # un autogol no es un tiro del equipo
            fila = {"fotmob_id": mid, "t": t}
            for lado in ["A", "B"]:
                s = intentos[intentos.lado == lado]
                fila[f"xg_{lado}"] = s.xg.sum()
                fila[f"tiros_{lado}"] = len(s)
                fila[f"al_arco_{lado}"] = int(s.al_arco.sum())
            filas.append(fila)
    return pd.DataFrame(filas)


def lado_gol(goles, autogol_al_rival):
    """Equipo al que se suma cada gol; con autogol_al_rival=True el autogol cuenta para el rival."""
    lado = np.where(goles.team_id == goles.home_id, "A", "B")
    if autogol_al_rival:
        lado = np.where(goles.autogol.astype(bool), np.where(lado == "A", "B", "A"), lado)
    return lado


def verificar_autogoles(goles, ids, mapa, oficial):
    """Compara el marcador reconstruido con el oficial de D2 con las dos reglas posibles."""
    for regla in [True, False]:
        g = goles.assign(lado=lado_gol(goles, regla))
        tot = (g.pivot_table(index="fotmob_id", columns="lado", aggfunc="size", fill_value=0)
                .reindex(ids, fill_value=0).rename_axis("fotmob_id").reset_index())
        cmp = tot.merge(mapa, on="fotmob_id").merge(oficial, on="match_id")
        ok = ((cmp.A == cmp.home_score) & (cmp.B == cmp.away_score)).sum()
        regla_txt = "se suma al rival" if regla else "se suma al equipo registrado"
        print(f"  autogol {regla_txt}: marcador correcto en {ok} / {len(ids)}")
        if regla:
            assert ok == len(ids), "el marcador reconstruido no coincide con el oficial"


def goles_y_etiqueta(goles, ids):
    """Goles acumulados en cada checkpoint y resultado a los 90' (0 = gana A, 1 = empate, 2 = gana B)."""
    g90 = goles[goles.period.isin(PERIODOS_90)]
    filas = []
    for mid in ids:
        g = g90[g90.fotmob_id == mid]
        for t in CHECKPOINTS:
            h = hasta(g, t)
            filas.append({"fotmob_id": mid, "t": t,
                          "goles_A": int((h.lado == "A").sum()),
                          "goles_B": int((h.lado == "B").sum())})
    fin = (g90.groupby(["fotmob_id", "lado"]).size().unstack(fill_value=0)
              .reindex(columns=["A", "B"], fill_value=0)
              .reindex(ids, fill_value=0).rename_axis("fotmob_id"))
    dif = fin["A"] - fin["B"]
    etiqueta = pd.DataFrame({"fotmob_id": fin.index, "y": np.select([dif > 0, dif == 0], [0, 1], 2)})
    return pd.DataFrame(filas), etiqueta


def contexto_previo(X2):
    """Variables previas al partido como "A comparado con B"."""
    return pd.DataFrame({
        "match_id":    X2.match_id,
        "elo_diff":    (X2.home_elo - X2.away_elo) / 100,          # en centenas de puntos Elo
        # ranking y valor del plantel abarcan varios órdenes de magnitud: log del cociente.
        # El ranking se resta al revés para que positivo = A mejor rankeado.
        "rank_diff":   np.log(X2.away_fifa_rank) - np.log(X2.home_fifa_rank),
        "value_diff":  np.log(X2.home_squad_total_value_eur) - np.log(X2.away_squad_total_value_eur),
        "host_diff":   X2.home_is_host - X2.away_is_host,
        "rest_diff":   X2.home_rest_days - X2.away_rest_days,
        "is_knockout": X2.is_knockout,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", default="data/d1/matches")
    ap.add_argument("--d2", default="data/d2")
    ap.add_argument("--procesados", default="data/processed")
    a = ap.parse_args()
    d2, procesados = Path(a.d2), Path(a.procesados)

    # 1. Tiros
    tiros = pd.concat([tiros_de_partido(f) for f in sorted(Path(a.d1).glob("*.json"))],
                      ignore_index=True)
    ids = tiros.fotmob_id.unique()            # los 104 partidos, incluidos los 0-0
    print(f"{len(tiros)} tiros en {len(ids)} partidos; sin xG: {tiros.xg.isna().sum()} "
          f"(autogoles: {tiros.autogol.astype(bool).sum()})")

    # 2. Estado de tiros por checkpoint
    estado = estado_tiros(tiros)

    # 3. Goles y etiqueta, verificados contra el marcador oficial
    goles = tiros[(tiros.evento == "Goal") & (tiros.period != "PenaltyShootout")].copy()
    print(f"Goles sin la tanda de penales: {len(goles)} (autogoles: {goles.autogol.sum()})")
    mapa = pd.read_csv(procesados / "mapa_d1_d2.csv")
    oficial = pd.read_csv(d2 / "matches.csv")[["match_id", "home_score", "away_score"]]
    verificar_autogoles(goles, ids, mapa, oficial)
    goles["lado"] = lado_gol(goles, autogol_al_rival=True)
    goles_t, etiqueta = goles_y_etiqueta(goles, ids)

    estado = estado.merge(goles_t, on=["fotmob_id", "t"]).merge(etiqueta, on="fotmob_id")
    assert not (estado.groupby("fotmob_id")[["goles_A", "goles_B"]].diff() < 0).any().any(), \
        "los goles acumulados no pueden bajar entre checkpoints"
    print("Etiqueta a los 90':", estado.drop_duplicates("fotmob_id").y
          .map({0: "gana A", 1: "empate", 2: "gana B"}).value_counts().to_dict())
    estado.to_csv(procesados / "estado_d1.csv", index=False)

    # 4. Contexto previo y diferencias A − B
    ctx = contexto_previo(pd.read_csv(d2 / "match_prediction_features.csv"))
    inst = estado.merge(mapa, on="fotmob_id").merge(ctx, on="match_id")
    assert not inst.invertido.any()   # si un partido tuviera el local invertido, habría que intercambiar A y B
    inst["goal_diff"] = inst.goles_A - inst.goles_B
    inst["gd_x_t"] = inst.goal_diff * inst.t / 90
    inst["xg_diff"] = inst.xg_A - inst.xg_B
    inst["tiros_diff"] = inst.tiros_A - inst.tiros_B
    inst["al_arco_diff"] = inst.al_arco_A - inst.al_arco_B

    assert inst.shape[0] == 520 and inst.isna().sum().sum() == 0
    inst.to_csv(procesados / "instances.csv", index=False)
    print(f"Guardado: {procesados / 'instances.csv'} {inst.shape}, sin valores faltantes")


if __name__ == "__main__":
    main()

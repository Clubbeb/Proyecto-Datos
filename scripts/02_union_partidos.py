"""
Empareja los partidos de D1 (FotMob) y D2 (Kaggle).

Cada dataset usa su propio ID de partido. La correspondencia se construye por el
par de selecciones y la fecha:
  1. Se unifican los nombres de seis selecciones que están escritas distinto
     (se usan los nombres de D2 como referencia).
  2. Las fechas difieren en ±1 día en parte de los partidos (en ambas
     direcciones), así que se empareja por el par de selecciones, ordenado
     alfabéticamente, con tolerancia de un día.
  3. Se verifica que la correspondencia sea 1 a 1 y cubra los 104 partidos.

Versión en script de notebooks/02_union_partidos.ipynb.

Lee:     data/d1/matches/*.json (sección general) y data/d2/matches_detailed.csv
Genera:  data/processed/mapa_d1_d2.csv

Uso (desde la raíz del repo):
    python scripts/02_union_partidos.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# nombre en D1 -> nombre en D2
EQUIVALENCIAS = {"Cape Verde": "Cabo Verde", "Curacao": "Curaçao", "DR Congo": "Congo DR",
                 "Iran": "IR Iran", "Ivory Coast": "Côte d'Ivoire", "Turkiye": "Türkiye"}


def info_partido(ruta):
    """ID, fecha y selecciones de un JSON de FotMob."""
    g = json.load(open(ruta, encoding="utf-8"))["general"]
    # matchName viene como "Germany-vs-Paraguay_Mon, Jun 29, 2026, 20:30 UTC"
    texto_fecha = g["matchName"].split("_", 1)[1].replace(" UTC", "")
    fecha = pd.to_datetime(texto_fecha, format="%a, %b %d, %Y, %H:%M")
    return {"fotmob_id": int(g["matchId"]), "fecha": str(fecha.date()),
            "home": g["homeTeam"]["name"], "away": g["awayTeam"]["name"]}


def emparejar(d1, d2):
    """Correspondencia D1–D2 por par de selecciones con tolerancia de un día."""
    d1 = d1.copy()
    d1["home"] = d1["home"].replace(EQUIVALENCIAS)
    d1["away"] = d1["away"].replace(EQUIVALENCIAS)
    sin_pareja = (set(d1.home) | set(d1.away)) ^ (set(d2.home_team_name) | set(d2.away_team_name))
    assert not sin_pareja, f"selecciones sin pareja: {sorted(sin_pareja)}"

    d1["par"] = [tuple(sorted(p)) for p in zip(d1.home, d1.away)]
    d2 = d2.assign(par=[tuple(sorted(p)) for p in zip(d2.home_team_name, d2.away_team_name)])
    cand = d1.merge(d2, on="par")   # todas las combinaciones con el mismo par de selecciones
    cand["dif_dias"] = (pd.to_datetime(cand.fecha) - pd.to_datetime(cand.date)).dt.days
    union = cand[cand.dif_dias.abs() <= 1].copy()
    union["invertido"] = union.home != union.home_team_name
    return union


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1", default="data/d1/matches")
    ap.add_argument("--d2", default="data/d2")
    ap.add_argument("--salida", default="data/processed")
    a = ap.parse_args()

    d1 = pd.DataFrame([info_partido(f) for f in sorted(Path(a.d1).glob("*.json"))])
    d2 = pd.read_csv(Path(a.d2) / "matches_detailed.csv")[
        ["match_id", "date", "home_team_name", "away_team_name"]]
    print(f"Partidos en D1: {len(d1)} | partidos en D2: {len(d2)}")

    union = emparejar(d1, d2)
    print("Diferencia de fecha D1 − D2 (días):", union.dif_dias.value_counts().sort_index().to_dict())
    print(f"Emparejados: {len(union)} | local invertido: {union.invertido.sum()}")
    # la correspondencia debe ser 1 a 1 y cubrir los 104 partidos
    assert len(union) == union.fotmob_id.nunique() == union.match_id.nunique() == 104

    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    union[["fotmob_id", "match_id", "invertido"]].to_csv(salida / "mapa_d1_d2.csv", index=False)
    print(f"Guardado: {salida / 'mapa_d1_d2.csv'}")


if __name__ == "__main__":
    main()

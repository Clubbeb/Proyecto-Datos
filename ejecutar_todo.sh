#!/usr/bin/env bash
# Reproduce el proyecto completo: datos -> exploración -> modelos -> análisis.
# Requiere los datos de Kaggle en data/d1 y data/d2 (ver README.md).
# Uso, desde la raíz del repo:  bash ejecutar_todo.sh     (unos 3 minutos)
set -euo pipefail

python scripts/02_union_partidos.py        # empareja D1 y D2      -> data/processed/mapa_d1_d2.csv
python scripts/03_construir_dataset.py     # 520 instancias        -> data/processed/instances.csv
python scripts/08_exploracion.py           # análisis exploratorio -> results/fig_exploracion.png
python scripts/04_modelos.py               # modelos y métricas    -> results/tabla_*.csv, predicciones.csv
python scripts/05_figura_informe.py        # log-loss con IC       -> report/fig_logloss_ic.png
python scripts/06_comparacion_pareada.py   # objetivo 2            -> results/comparacion_pareada.csv
python scripts/07_empates_calibracion.py   # empates y calibración -> results/fig_empates.png, fig_calibracion.png

echo "Listo: resultados en results/ y report/"

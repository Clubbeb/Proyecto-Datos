# Predicción in-game del resultado de partidos del Mundial 2026

Proyecto de INF-396 (Ciencia de Datos, USM). Catalina Yañez y María-Belén Segura.

Estimamos la probabilidad de que un partido del Mundial 2026 termine en victoria del equipo A, empate o victoria del equipo B a los 90 minutos, a partir de su estado en los minutos 15, 30, 45, 60 y 75: marcador parcial, xG, tiros y tiros al arco acumulados, más el contexto previo al partido (Elo, ranking FIFA, valor del plantel, anfitrión, descanso y fase). Comparamos Regresión Logística, SVM y KNN, y como extensión una Regresión Logística ordinal, con validación cruzada agrupada por partido.

**Informe:** [`report/informe.pdf`](report/informe.pdf) (fuente LaTeX en `report/`).

**Resultados principales** (promedio de los cinco checkpoints):

| Modelo | Variables | Accuracy | Log-loss | RPS |
| --- | --- | --- | --- | --- |
| Prior (frecuencias de clase) | — | 44,2 % | 1,074 | 0,224 |
| Regresión Logística | solo marcador | 57,5 % | 0,882 | 0,166 |
| Regresión Logística | + xG y tiros | 61,0 % | 0,856 | 0,157 |
| Regresión Logística | + contexto previo | 64,6 % | 0,759 | 0,131 |

- El contexto previo es lo que más aporta, sobre todo al inicio: en la comparación pareada su mejora es significativa en los minutos 15 y 30 para los tres modelos.
- El xG y los tiros mejoran un poco entre el 15' y el 60', pero con 104 partidos la mejora no es significativa.
- Los modelos con contexto rinden parecido entre sí; se prefiere la Regresión Logística por ser la más simple.
- Los empates se subestiman: un partido empatado en el minuto 75 termina empatado el 52 % de las veces, pero los modelos le asignan una probabilidad de empate de solo 0,35 a 0,40.

## 1. Requisitos e instalación

Python 3.11 o superior. Las dependencias están en `requirements.txt`; scikit-learn queda fijo en 1.9.1 porque el SVM usa `SVC(probability=True)`, obsoleto desde esa versión.

```bash
git clone https://github.com/Clubbeb/Proyecto-Datos
cd Proyecto-Datos
python3 -m venv .venv
source .venv/bin/activate        # en Windows (PowerShell): .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Descargar los datos

Los datos **no están en el repositorio** (la carpeta `data/` está en `.gitignore`). Descárgalos de Kaggle con el botón *Download*:

| Carpeta | Dataset | Contenido |
| --- | --- | --- |
| `data/d1/` | [FIFA World Cup 2026 – Overview, Results & Stats](https://www.kaggle.com/datasets/binyoh/fifa-world-cup-2026-overview-results-and-stats) (≈30 MB) | Un JSON por partido desde la API de FotMob, con cada tiro, su minuto y su xG |
| `data/d2/` | [FIFA World Cup 2026 Dataset](https://www.kaggle.com/datasets/mominullptr/fifa-world-cup-2026-dataset) (≈340 KB) | CSV con partidos, marcadores y contexto previo (Elo, ranking, valor del plantel) |

Descomprímelos así (cambia la ruta por la de tus descargas):

```bash
mkdir -p data/d1 data/d2
unzip RUTA/AL/ZIP_DE_D1.zip -d data/d1
unzip RUTA/AL/ZIP_DE_D2.zip -d data/d2
```

Verifica que quedaron bien:

- `ls data/d1` debe mostrar `comp  matches  players  teams`, y `data/d1/matches/` debe tener 104 archivos `match_data_*.json`.
- `ls data/d2` debe mostrar `matches.csv`, `matches_detailed.csv` y `match_prediction_features.csv`, entre otros.

## 3. Reproducir todo

Desde la raíz del repositorio (unos 3 minutos):

```bash
bash ejecutar_todo.sh
```

Ejecuta los scripts en este orden. Cada uno se puede correr por separado con `python scripts/NOMBRE.py`, siempre desde la raíz del repo, una vez que existen los archivos que lee.

| Script | Qué hace | Lee | Genera |
| --- | --- | --- | --- |
| `02_union_partidos.py` | Empareja los partidos de D1 y D2 por selecciones y fecha (±1 día) | `data/d1`, `data/d2` | `data/processed/mapa_d1_d2.csv` |
| `03_construir_dataset.py` | Acumula tiros, tiros al arco, xG y goles hasta cada checkpoint, arma la etiqueta y agrega el contexto previo | `data/d1`, `data/d2`, mapa | `data/processed/instances.csv` (520 instancias) |
| `08_exploracion.py` | Análisis exploratorio | `instances.csv` | `results/fig_exploracion.png`, `exploracion.csv` |
| `04_modelos.py` | Entrena y evalúa los cuatro modelos con los tres conjuntos de variables; IC 95 % por bootstrap de partidos | `instances.csv` | `results/tabla_*.csv`, `resultados.csv`, `predicciones.csv`, `mejora_vs_base.csv` |
| `05_figura_informe.py` | Log-loss de la Regresión Logística por checkpoint, con IC | `resultados.csv` | `report/fig_logloss_ic.png` |
| `06_comparacion_pareada.py` | Diferencias pareadas entre conjuntos de variables y entre modelos (objetivo 2) | `predicciones.csv` | `results/comparacion_pareada.csv`, `fig_comparacion_pareada.png` |
| `07_empates_calibracion.py` | Análisis de empates, matriz de confusión y calibración (ECE) | `predicciones.csv`, `instances.csv` | `results/empates.csv`, `calibracion.csv`, `fig_empates.png`, `fig_calibracion.png` |

`04_modelos.py` acepta `--repeticiones N` (por defecto 3) para promediar más particiones de la validación cruzada; `06_comparacion_pareada.py` acepta `--remuestreos N` (por defecto 1000).

## 4. Estructura del repositorio

```
├── ejecutar_todo.sh        reproduce el proyecto completo
├── requirements.txt
├── scripts/
│   ├── comun.py            definiciones compartidas: checkpoints, variables, métricas, bootstrap
│   ├── ordinal.py          Regresión Logística ordinal (odds proporcionales), compatible con scikit-learn
│   └── 02_ ... 08_*.py     etapas del proyecto (tabla de la sección 3)
├── notebooks/              desarrollo exploratorio de la preparación de datos (02 y 03);
│                           los scripts 02 y 03 son su versión final y generan los mismos archivos
├── results/                tablas y figuras generadas por los scripts
├── report/                 informe en LaTeX (informe.tex, referencias.bib, figuras) y su PDF
└── data/                   no versionada: datos de Kaggle y data/processed/
```

## 5. Metodología en breve

- **Instancia:** un par (partido, checkpoint) → 104 × 5 = 520 instancias.
- **Conjuntos de variables** (acumulativos): `base` = minuto, diferencia de goles y diferencia de goles × t/90; `+juego` = diferencias de xG, tiros y tiros al arco; `+contexto` = diferencia de Elo, log-cociente de ranking FIFA y de valor del plantel, anfitrión, días de descanso y fase eliminatoria.
- **Validación:** `StratifiedGroupKFold` de 5 folds agrupada por partido (las cinco instancias de un partido nunca se reparten entre entrenamiento y prueba); hiperparámetros por log-loss con una validación interna también agrupada; 3 repeticiones con semillas distintas.
- **Métricas:** accuracy, log-loss y RPS por checkpoint, con IC 95 % por bootstrap de partidos; ECE por clase para la calibración.

## 6. Convenciones

- **Equipo A** = el listado como local en el fixture; **equipo B** = el visitante. Todas las variables de equipo son diferencias **A − B**.
- **Etiqueta `y`:** resultado al minuto 90 → `0` = gana A, `1` = empate, `2` = gana B. Los partidos que se definieron en prórroga o penales cuentan como empate.
- **Checkpoints:** 15, 30, 45, 60 y 75. El 45 incluye el tiempo añadido del primer tiempo. La prórroga y la tanda de penales nunca se usan.
- **No se usan** las estadísticas de `content.stats` (D1) ni de `match_team_stats.csv` (D2): son totales del partido completo y filtrarían el resultado.

## 7. Verificaciones de los datos

| Verificación | Resultado |
| --- | --- |
| Partidos con tiros en FotMob | 104 de 104 |
| Tiros sin xG | 14, y son exactamente los autogoles |
| Goles sin la tanda de penales | 308 en D1, igual que en D2 (294 goles + 14 autogoles) |
| Autogoles | Ambos datasets los registran con el equipo que lo comete; sumándolos al rival, el marcador coincide con el oficial en 104 de 104 partidos |
| Nombres de selecciones | 6 escritos distinto en D1 y D2 (p. ej. *Ivory Coast* / *Côte d'Ivoire*); se unificaron con un diccionario |
| Fechas | Difieren en ±1 día en 42 de 104 partidos, en ambas direcciones; se emparejaron por selecciones con tolerancia de un día (correspondencia 1 a 1) |
| Local invertido entre datasets | 0 partidos |
| Distribución de la etiqueta | 46 victorias de A, 29 empates, 29 victorias de B |

# Líbere

🇬🇧 English · [🇪🇸 Español](#reto-06--equipo-naranja-español)

## What is this project about?

An analysis of the **bookings of Líbere, a chain of accommodations** (hotels and tourist apartments in 9 cities, 12 properties, ~52,000 bookings between 2020 and 2023) with a clear business goal: **understand and predict cancellations**. A cancelled booking is lost revenue and a room that may never be resold, so anticipating which bookings are most at risk makes it possible to act (rates, cancellation policies, controlled overbooking, customer communication).

The work covers the full life cycle of a data project:

1. **Clean** the booking data and create new, business-meaningful variables.
2. **Enrich** it with weather data downloaded through an API.
3. **Explore** it to see which factors are related to cancelling.
4. **Group** bookings into profiles (clustering).
5. **Predict** whether a booking will be cancelled (classification) and interpret which variables matter.
6. **Listen to the customer**: scrape Booking.com reviews and analyse them with text techniques (NLP).
7. **Index** the data in Elasticsearch so it can be used in a dashboard.

Everything is written in Python 3.11. The original data is **not** included in the repository (see [Data](#data)).

---

## What each script does and which concepts it covers

### `Scripts/Scripts_Limpieza_Datos/` (data cleaning)

| File | What it does |
|---|---|
| `Limpieza_de_datos.ipynb` | Explores and cleans the bookings file and builds the variables used by the clustering and the models. Produces `DatosTransformados/df_limpio.csv`. |
| `Funciones_limpieza.py` | Reusable function `detectar_tipos_columnas` that classifies columns (numeric, categorical, boolean, date). Used by several notebooks. |

**Concepts:** data quality (types, duplicates, missing values with `missingno`); reasoned imputation (a missing `cancellation_reason` means "did not cancel", not "lost data"); consistency rules (at least one adult per booking, net value cannot be negative unless cancelled, `status` consistent with the cancellation date); detection of faulty records (78 of 52,177 with negative *lead time*, discarded); **feature engineering**: `ha_cancelado` (target variable), check-in moment (before/during/after the stay), ratio of completed forms per person, **monthly cancellation ratio** and a "red zone" flag (months with above-average cancellations), season, hotel age, public holidays (`holidays` library), weekend and city.

### `Scripts/Script_Analisis_Exploratorio/` (exploratory analysis)

| File | What it does |
|---|---|
| `Analisis_exploratorio.ipynb` | Explained charts on booking volume and revenue by city and hotel, ADR (average daily rate) and the **cancellation rate** by city, booking lead time, rate type, season, booking value and new/returning customer. |
| `Boxplot_ratio_cancelaciones_segun_nivel_de_valor_de_reserva.ipynb` | Boxplot of the cancellation ratio by booking-value level. |

**Concepts:** hotel KPIs (ADR, revenue per booking, *lead time*), overall cancellation rate as a baseline, bins and quantiles, outlier handling with percentiles to keep charts readable, boxplots and a unified colour palette.

### `Scripts/Scripts_BigDatayEcosistemaDigitalI/` (big data and digital ecosystem)

| File | What it does |
|---|---|
| `1.API_Reto6.ipynb` | Maps each property to its city and **downloads daily weather data through an API** for the cities in the data. Handles 429 errors (rate limit, with retry) and 500 errors. Output: `DatosTransformados/meteo.csv`. |
| `2.Limpieza_Meteorologia.ipynb` | Cleans the weather data: duplicates, unneeded columns, number-format conversion (decimal commas), removal of records with more than 50 % missing values and imputation of the rest. Output: `meteo_limpio.csv` and `reservas.csv`. |
| `3.Juntar_dfs.ipynb` | Joins bookings and weather. Expands each booking into **one row per night of stay**, joins the weather of that day and aggregates back per booking. Output: `reservas_final.csv`. |
| `Mapping_elasticsearch.ipynb` | Defines the *mapping* (field types: dates, integers, keywords, floats, booleans) and **indexes the bookings in Elasticsearch**, ready for Kibana. |

**Concepts:** consuming REST APIs with `requests`, error and rate-limit handling, time-based joins (stay date × weather date), data expansion and aggregation, imputation of weather variables, **explicit mapping and bulk loading into Elasticsearch**.

### `Scripts/Scripts_Modelado_Clustering/` (clustering and modelling)

| File | What it does |
|---|---|
| `2.Clustering.ipynb` | Groups bookings **without using variables that give away the cancellation**, so the clustering does not "leak hints" to the later model. Tries K-Means, DBSCAN and hierarchical clustering and compares them. Output: `Resultados/comparacion_metricas_clustering.csv` and `Resultados/df_con_clusters_asignados.csv`. |
| `1.Analisis_clusteres.ipynb` | **Profiles** each cluster: size, % cancelled, numeric statistics, dominant categories (mode), boolean variables, cancellation reason and charts (seasonality, city, room type, *lead time*, economic value vs cancellation risk). |
| `3.modelado_ bien.ipynb` | Trains and compares **classification models** to predict whether a booking is cancelled, and explains which variables matter. |
| `Funciones_modelado.py` | Reusable functions: data preparation (train/test split, SMOTE, PCA), model evaluation and comparison table. |
| `Funciones_limpieza.py` | Local copy of the column-type detection function so it can be imported from this folder. |

**Clustering concepts:** type-based preprocessing with `Pipeline` and `ColumnTransformer`; scaling, *one-hot encoding* and cardinality reduction (categories under 5 % become "Otros"); K-Means with the **elbow method**; DBSCAN with `eps` chosen from **k-distance plots** and `min_samples`; **dendrogram** and *complete* linkage; **silhouette score** and intra/inter-cluster distances for comparison. In our data the silhouette is about 0.15 for all three algorithms, i.e. **weakly separated groups**: the 4 clusters describe profiles, they are not sharp boundaries.

**Modelling concepts:** variable selection by correlation and rate difference (0.02 threshold), multicollinearity, **imbalanced classes** (compared with and without **SMOTE-Tomek**), **PCA** (components explaining 90 % of the variance), hyper-parameter search with `GridSearchCV` and cross-validation scored by *recall*, five models (logistic regression, decision tree, Naive Bayes, SVC, Random Forest), metrics (precision, recall, F1, ROC AUC, confusion matrix) and a **decision threshold of 0.4**: detecting those who cancel is prioritised, because losing a booking costs more than over-warning. Logistic regression on balanced data was the best model according to the notebook; it is interpreted with **coefficients and odds ratios** projected back to the original space (an *approximate* importance of the variables, since PCA was applied).

### `Scripts/Scripts_Scrapping_NLP/` (scraping and NLP)

| File | What it does |
|---|---|
| `Scraping_booking_reto06.ipynb` | Scrapes Booking.com reviews of the properties (3,113 reviews) with `requests` and `BeautifulSoup` and analyses them: average score vs number of reviews, choice of two priority hotels (low score with enough volume), word clouds of positive and negative comments, and traveller type. Output: `DatosTransformados/comentarios_booking.csv`. |

**Concepts:** *web scraping* (HTTP requests and HTML parsing), text cleaning (lower-casing, accents, symbols), frequency counting, **word clouds** split by sentiment, and a reliability criterion (an average score is only credible with enough reviews).

---

## Repository structure

```text
RETO_06_Para_Subir/
├── Datos/
│   ├── DatosOriginales/        # Raw data. NOT in Git (.gitignore)
│   ├── DatosTransformados/     # Clean, enriched data (bookings, weather, reviews)
│   └── Resultados/             # Clustering metrics and bookings with their assigned cluster
├── Scripts/
│   ├── Script_Analisis_Exploratorio/
│   ├── Scripts_BigDatayEcosistemaDigitalI/
│   ├── Scripts_Limpieza_Datos/
│   ├── Scripts_Modelado_Clustering/
│   └── Scripts_Scrapping_NLP/
├── environment.yml             # Conda environment
├── .gitignore
└── README.md                   # This document (English, then Spanish)
```

## Data

- **Original (not included):** the bookings file (`cancellation_data_for_mondragon_unibertsitatea_2024.csv`) goes in `Datos/DatosOriginales/`. It is not published because it is client data.
- **Transformed (included):** after consulting the Project Managers, the transformed data is kept so the work can be reviewed without re-running the whole process. Running the full modelling and clustering pipeline can take about 2 hours.

## How to run it

Requirements: Conda and Python 3.11.

```bash
conda env create -f environment.yml
conda activate equipo_naranja_reto6
```

The notebooks use relative paths such as `../../Datos/...`, so **open each notebook from its own folder** (for example, launch Jupyter from there).

Recommended order (deduced from which file each notebook reads and writes):

1. `Scripts_Limpieza_Datos/Limpieza_de_datos.ipynb`
2. `Scripts_BigDatayEcosistemaDigitalI/1.API_Reto6.ipynb` → `2.Limpieza_Meteorologia.ipynb` → `3.Juntar_dfs.ipynb`
3. `Script_Analisis_Exploratorio/` (any time after step 1)
4. `Scripts_Modelado_Clustering/2.Clustering.ipynb` → `1.Analisis_clusteres.ipynb` → `3.modelado_ bien.ipynb`
5. `Scripts_Scrapping_NLP/Scraping_booking_reto06.ipynb` (independent of the rest)

External requirements:

- `1.API_Reto6.ipynb` needs a **weather API key**, which is not in the repository.
- `Mapping_elasticsearch.ipynb` needs a **running Elasticsearch** and a `config.py` file with `ELASTIC_PASSWORD` and `CERT_PATH`, also not included.
- The scraping depends on the current structure of the Booking.com website and may stop working if it changes.

## Limitations

- The booking data comes from a single client and period; it cannot be generalised to other businesses.
- The clusters have a low silhouette (≈0.15): they describe tendencies, not well-separated groups.
- The model coefficients are an **approximation** of variable importance, because PCA was applied before training.
- A cancellation prediction is a probability, not a certainty.

## Authors

This project was developed as a team (Orange Team) within the Business Data Analytics degree at Mondragon Unibertsitatea, 2025-2026:

- Iker Torrecilla
- Maitane Ostolaza
- Peio Garate
- Eneko Anguiano
- Iñigo Barrenetxea
- Ander Okina

---
---

# Versión en español

[🇬🇧 English](#reto-06--orange-team-equipo-naranja) · 🇪🇸 Español

## ¿De qué va el proyecto?

Análisis de las **reservas de Líbere, una cadena de alojamientos** (hoteles y apartamentos turísticos de 9 ciudades, 12 establecimientos, ~52.000 reservas entre 2020 y 2023) con un objetivo de negocio claro: **entender y predecir las cancelaciones**. Una reserva cancelada es ingreso perdido y una habitación que quizá no se vuelve a vender, así que anticipar qué reservas tienen más riesgo permite actuar (tarifas, políticas de cancelación, overbooking controlado, comunicación con el cliente).

El trabajo recorre el ciclo completo de un proyecto de datos:

1. **Limpiar** los datos de reservas y crear variables nuevas con sentido de negocio.
2. **Enriquecerlos** con datos meteorológicos descargados por API.
3. **Explorarlos** para ver qué factores se relacionan con cancelar.
4. **Agrupar** las reservas en perfiles (clustering).
5. **Predecir** si una reserva se cancelará (clasificación) e interpretar qué variables pesan.
6. **Escuchar al cliente**: extraer comentarios de Booking y analizarlos con técnicas de texto (NLP).
7. **Indexar** los datos en Elasticsearch para explotarlos en un cuadro de mando.

Todo está en Python 3.11. Los datos originales **no** se incluyen en el repositorio (ver [Datos](#datos)).

---

## Qué se hace en cada script y qué conceptos se trabajan

### `Scripts/Scripts_Limpieza_Datos/`

| Fichero | Qué hace |
|---|---|
| `Limpieza_de_datos.ipynb` | Descubre y limpia el fichero de reservas y crea las variables que usarán el clustering y los modelos. Genera `DatosTransformados/df_limpio.csv`. |
| `Funciones_limpieza.py` | Función reutilizable `detectar_tipos_columnas` que clasifica las columnas (numéricas, categóricas, booleanas, fechas). La usan varios notebooks. |

**Conceptos:** calidad de datos (tipos, duplicados, valores ausentes con `missingno`); imputación razonada (un NA en `cancellation_reason` significa "no canceló", no "dato perdido"); reglas de coherencia (al menos un adulto por reserva, un valor neto no puede ser negativo si no se canceló, `status` coherente con la fecha de cancelación); detección de registros erróneos (78 de 52.177 con *lead time* negativo, descartados); **ingeniería de variables**: `ha_cancelado` (variable objetivo), momento del check-in (antes/durante/después de la estancia), ratio de formularios completados por persona, **ratio de cancelación por mes** y marca de "zona roja" (meses con más cancelaciones que la media), estación del año, antigüedad del hotel, festivos (librería `holidays`), fin de semana y ciudad.

### `Scripts/Script_Analisis_Exploratorio/`

| Fichero | Qué hace |
|---|---|
| `Analisis_exploratorio.ipynb` | Gráficos explicados sobre volumen de reservas e ingresos por ciudad y hotel, ADR (ingreso medio por noche) y **tasa de cancelación** según ciudad, antelación de la reserva, tipo de tarifa, temporada, valor de la reserva y cliente nuevo/recurrente. |
| `Boxplot_ratio_cancelaciones_segun_nivel_de_valor_de_reserva.ipynb` | Boxplot del ratio de cancelaciones por nivel de valor de reserva. |

**Conceptos:** KPIs hoteleros (ADR, ingreso por reserva, *lead time*), tasa de cancelación como referencia global, tramos y cuantiles, tratamiento de *outliers* con percentiles para poder visualizar, boxplots y paleta de color unificada.

### `Scripts/Scripts_BigDatayEcosistemaDigitalI/`

| Fichero | Qué hace |
|---|---|
| `1.API_Reto6.ipynb` | Asigna cada establecimiento a su ciudad y **descarga datos meteorológicos diarios por API** para las ciudades del conjunto. Gestiona errores 429 (límite de peticiones, con reintento) y 500. Resultado: `DatosTransformados/meteo.csv`. |
| `2.Limpieza_Meteorologia.ipynb` | Limpia los datos meteorológicos: duplicados, columnas innecesarias, conversión de formato numérico (comas decimales), eliminación de registros con más del 50 % de ausentes e imputación del resto. Resultado: `meteo_limpio.csv` y `reservas.csv`. |
| `3.Juntar_dfs.ipynb` | Une reservas y meteorología. Expande cada reserva a **un registro por día de estancia**, cruza con el tiempo de ese día y agrega de nuevo por reserva. Resultado: `reservas_final.csv`. |
| `Mapping_elasticsearch.ipynb` | Define el *mapping* (tipos de campo: fechas, enteros, keywords, floats, booleanos) y **indexa las reservas en Elasticsearch**, listas para Kibana. |

**Conceptos:** consumo de APIs REST con `requests`, control de errores y límites de peticiones, *joins* temporales (fecha de estancia × fecha meteorológica), expansión y agregación de datos, imputación de variables meteorológicas, **mapping explícito y carga masiva en Elasticsearch**.

### `Scripts/Scripts_Modelado_Clustering/`

| Fichero | Qué hace |
|---|---|
| `2.Clustering.ipynb` | Agrupa las reservas **sin usar variables que delaten la cancelación**, para que el clustering no "dé pistas" al modelo posterior. Prueba K-Means, DBSCAN y clustering jerárquico y los compara. Resultados: `Resultados/comparacion_metricas_clustering.csv` y `Resultados/df_con_clusters_asignados.csv`. |
| `1.Analisis_clusteres.ipynb` | **Caracteriza** cada cluster: tamaño, % de cancelación, estadísticos numéricos, categorías dominantes (moda), variables booleanas, razón de cancelación y gráficos (estacionalidad, ciudad, habitación, *lead time*, valor económico frente a riesgo de cancelar). |
| `3.modelado_ bien.ipynb` | Entrena y compara **modelos de clasificación** para predecir si una reserva se cancela, y explica qué variables influyen. |
| `Funciones_modelado.py` | Funciones reutilizables: preparación de datos (división train/test, SMOTE, PCA), evaluación de un modelo y tabla comparativa. |
| `Funciones_limpieza.py` | Copia local de la función de detección de tipos para poder importarla desde esta carpeta. |

**Conceptos de clustering:** preprocesado según tipo de columna con `Pipeline` y `ColumnTransformer`; escalado, *one-hot encoding* y reducción de cardinalidad (categorías con menos del 5 % pasan a "Otros"); K-Means con **método del codo**; DBSCAN con elección de `eps` por **distancias k-ésimas** y de `min_samples`; **dendrograma** y enlace *complete*; **coeficiente de silueta** y distancias intra/inter-cluster para comparar. En nuestros datos la silueta ronda 0,15 en los tres algoritmos, es decir, **grupos poco separados**; los 4 clusters sirven para describir perfiles, no son fronteras nítidas.

**Conceptos de modelado:** selección de variables por correlación y diferencia de tasas (umbral 0,02), multicolinealidad, **clases desbalanceadas** (comparación con y sin **SMOTE-Tomek**), **PCA** (componentes que explican el 90 % de la varianza), búsqueda de hiperparámetros con `GridSearchCV` y validación cruzada puntuando por *recall*, cinco modelos (regresión logística, árbol de decisión, Naive Bayes, SVC, Random Forest), métricas (precisión, *recall*, F1, ROC AUC, matriz de confusión) y **umbral de decisión de 0,4**: se prioriza detectar a quien cancela, porque perder una reserva sale más caro que avisar de más. La regresión logística con datos balanceados fue el mejor modelo según el notebook; se interpreta con **coeficientes y odds ratio** proyectados al espacio original (importancia *aproximada* de las variables, al haber aplicado PCA).

### `Scripts/Scripts_Scrapping_NLP/`

| Fichero | Qué hace |
|---|---|
| `Scraping_booking_reto06.ipynb` | Extrae comentarios de Booking de los establecimientos (3.113 reseñas) con `requests` y `BeautifulSoup` y los analiza: puntuación media frente a número de reseñas, selección de dos hoteles prioritarios (puntuación baja con volumen suficiente), nubes de palabras de comentarios positivos y negativos, y tipo de viajero. Resultado: `DatosTransformados/comentarios_booking.csv`. |

**Conceptos:** *web scraping* (peticiones HTTP y parseo de HTML), limpieza de texto (minúsculas, tildes, símbolos), conteo de frecuencias, **nubes de palabras** separadas por sentimiento, y criterio de fiabilidad (una puntuación media solo es creíble si tiene suficientes reseñas).

---

## Estructura del repositorio

```text
RETO_06_Para_Subir/
├── Datos/
│   ├── DatosOriginales/        # Datos en bruto. NO se sube a Git (.gitignore)
│   ├── DatosTransformados/     # Datos limpios y enriquecidos (reservas, meteorología, comentarios)
│   └── Resultados/             # Métricas de clustering y reservas con su cluster asignado
├── Scripts/
│   ├── Script_Analisis_Exploratorio/
│   ├── Scripts_BigDatayEcosistemaDigitalI/
│   ├── Scripts_Limpieza_Datos/
│   ├── Scripts_Modelado_Clustering/
│   └── Scripts_Scrapping_NLP/
├── environment.yml             # Entorno Conda
├── .gitignore
└── README.md                   # Este documento (inglés y, debajo, español)
```

## Datos

- **Originales (no incluidos):** el fichero de reservas (`cancellation_data_for_mondragon_unibertsitatea_2024.csv`) se coloca en `Datos/DatosOriginales/`. No se publica por ser datos del cliente.
- **Transformados (incluidos):** tras consultarlo con los Project Managers, se mantienen los datos transformados para que se pueda revisar el trabajo sin repetir todo el proceso. Ejecutar el pipeline completo de modelado y clustering puede tardar unas 2 horas.

## Cómo ejecutarlo

Requisitos: Conda y Python 3.11.

```bash
conda env create -f environment.yml
conda activate equipo_naranja_reto6
```

Los notebooks usan rutas relativas del tipo `../../Datos/...`, así que hay que **abrirlos desde su propia carpeta** (por ejemplo, lanzando Jupyter desde ella).

Orden recomendado (deducido de qué fichero lee y escribe cada uno):

1. `Scripts_Limpieza_Datos/Limpieza_de_datos.ipynb`
2. `Scripts_BigDatayEcosistemaDigitalI/1.API_Reto6.ipynb` → `2.Limpieza_Meteorologia.ipynb` → `3.Juntar_dfs.ipynb`
3. `Script_Analisis_Exploratorio/` (cualquier momento tras el paso 1)
4. `Scripts_Modelado_Clustering/2.Clustering.ipynb` → `1.Analisis_clusteres.ipynb` → `3.modelado_ bien.ipynb`
5. `Scripts_Scrapping_NLP/Scraping_booking_reto06.ipynb` (independiente del resto)

Requisitos externos:

- `1.API_Reto6.ipynb` necesita una **clave de la API meteorológica**, que no está en el repositorio.
- `Mapping_elasticsearch.ipynb` necesita un **Elasticsearch en marcha** y un fichero `config.py` con `ELASTIC_PASSWORD` y `CERT_PATH`, que tampoco se incluye.
- El scraping depende de la estructura actual de la web de Booking y puede dejar de funcionar si cambia.

## Limitaciones

- Los datos de reservas son de un solo cliente y periodo; no se puede generalizar a otros negocios.
- Los clusters tienen silueta baja (≈0,15): describen tendencias, no grupos bien separados.
- Los coeficientes del modelo son una **aproximación** de la importancia de las variables, porque se aplicó PCA antes de entrenar.
- Una predicción de cancelación es una probabilidad, no una certeza.

## Autores

Este proyecto se desarrolló en equipo (Equipo Naranja) dentro del Grado en Business Data Analytics de Mondragon Unibertsitatea, curso 2025-2026:

- Iker Torrecilla
- Maitane Ostolaza
- Peio Garate
- Eneko Anguiano
- Iñigo Barrenetxea
- Ander Okina

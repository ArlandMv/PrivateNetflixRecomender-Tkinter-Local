# Netflix Recommender v1

Netflix Recommender v1 — local, privado, Python básico.

## Hoja de ruta

- **v1 (actual)** — cosine ponderado a mano sobre dicts de tokens. Dependencias: stdlib + pandas. Sin librerías de ML. Objetivo: entender el scoring por contenido y la separación UI / motor.
- **v2 (previsto)** — pestaña "EDA" (`ttk.Notebook`): perfil del dataset (shape, dtypes, nulos, duplicados, géneros, países, tipo, años, ratings) con `matplotlib` embebido vía `FigureCanvasTkAgg`.
- **v3 (previsto, tras el curso de PyTorch)** — segundo motor `TorchTfidfVectorizer` (PyTorch) + cosine matvec + `torch.topk`, elegible junto a v1 en un desplegable. Mismo contrato público de `NetflixRecommender`.

## Por qué por etapas

v1 es Python básico para que la fórmula se lea. v2 añade análisis exploratorio sin cambiar el contrato. v3 mete un motor TF-IDF en PyTorch detrás de los mismos métodos (`build`, `recommend`, `find_title`, `suggest_titles`). Cada etapa reutiliza el contrato anterior; no hace falta reescribir Tkinter.

## Estructura

- `netflixData.csv` — catálogo incluido en el repo (Kaggle 2021)
- `recommender.py` — carga, canoniza, tokeniza, cosine ponderado
- `app.py` — UI Tkinter, hilos, Treeview y panel de detalle
- `requirements.txt` — solo pandas
- `README.md` — este archivo

## Requisitos

- Python 3.10+
- pandas (numpy llega con pandas; en v1 no se importa numpy)

## Instalación

```text
python -m venv .venv
```

Activar el entorno:

- Windows: `.venv\Scripts\activate`
- macOS / Linux: `source .venv/bin/activate`

Luego:

```text
pip install -r requirements.txt
```

## Dataset

`netflixData.csv` ya está en la raíz del repo (junto a `app.py`). Tras clonar no hace falta descargarlo para ejecutar v1.

Origen: [Netflix Movies and TV Shows 2021](https://www.kaggle.com/datasets/satpreetmakhija/netflix-movies-and-tv-shows-2021) (Kaggle). Los nombres de columna se canonizan solos. Valen los dos layouts habituales: `type` / `listed_in` / `rating` y `Series or Movie` / `IMDb Score` / `Summary`. Si falta un campo canónico, queda vacío. Si el rating es sobre todo TV-MA o PG-13, pasa a `content_rating` e `imdb_rating` queda vacío.

## Ejecución

```text
python app.py
```

## Uso

Elige un título (escribe y abre el desplegable), ajusta tipo / N / IMDb mínimo y pulsa **Recomendar**. Selecciona una fila a la izquierda para ver director, reparto y sinopsis a la derecha.

## Fórmula de scoring (v1)

Cada título es un diccionario de tokens con pesos fijos: géneros 3, tags 2, país / director / reparto / descripción 1. Tokens: palabras alfanuméricas en minúsculas de más de dos letras. La similitud es el cosine entre esos dos dicts (no hay matriz N×N):

`score = sum_t (w_q[t] * w_c[t]) / (||w_q|| * ||w_c||)`

El título consulta no entra en el ranking. Los filtros (Movie / TV Show, IMDb mínimo) se aplican después de ordenar por score.

## Arquitectura

```text
CSV → canonicalize → tokenize → weighted dicts → cosine at query time → sort/filter → Treeview
```

`app.py` no puntúa filas. Arranca hilos, consulta un `queue.Queue` con `after(100, ...)` y pinta el resultado. `recommender.py` concentra datos y scoring. Los resultados viven en `results_frame` para que v2 pueda envolverlos en un notebook.

## Privacidad

Sin red en runtime, sin telemetría, sin APIs externas. El catálogo viaja con el clone y se lee solo en disco. Las sugerencias usan `difflib` en local; no se envía nada a un modelo remoto.

## Limitaciones (v1)

- Solo contenido (sin historial ni interacciones usuario–ítem)
- Cómodo con ~5k títulos; el cosine se calcula al consultar
- La columna de rating puede ser clasificación parental en vez de IMDb
- Los pesos de tokens son a mano, no aprendidos

## Problemas frecuentes

- **Título desconocido:** `recommend()` lanza `ValueError`. Usa una sugerencia del desplegable o una grafía más cercana (`find_title`: exacto y luego `difflib`).
- **La primera carga tarda:** `build()` lee el CSV y arma los dicts en un hilo de fondo; la ventana sigue respondiendo. Las recomendaciones también van fuera del hilo de la UI.
- **CSV borrado o movido:** la app avisa y no arranca el hilo de carga. Restaura `netflixData.csv` junto a `app.py` (está versionado en este repo).

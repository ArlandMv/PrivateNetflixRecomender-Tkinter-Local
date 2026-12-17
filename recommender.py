"""Motor de recomendaciones v1: cosine ponderado sobre dicts de tokens."""

from __future__ import annotations

import difflib
import logging
import math
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CANONICAL_COLUMNS = [
    "title",
    "type",
    "genres",
    "tags",
    "country",
    "release_year",
    "imdb_rating",
    "duration",
    "description",
    "director",
    "cast",
]

# Alias ya normalizados (minúsculas, no alfanuméricos → _).
_ALIAS_TO_CANONICAL: dict[str, str] = {
    "title": "title",
    "name": "title",
    "type": "type",
    "content_type": "type",
    "series_or_movie": "type",
    "genre": "genres",
    "genres": "genres",
    "listed_in": "genres",
    "tags": "tags",
    "tag": "tags",
    "country": "country",
    "countries": "country",
    "country_availability": "country",
    "release_year": "release_year",
    "release_date": "release_year",
    "year": "release_year",
    "imdb_rating": "imdb_rating",
    "numeric_rating": "imdb_rating",
    "imdb": "imdb_rating",
    "imdb_score": "imdb_rating",
    "duration": "duration",
    "runtime": "duration",
    "description": "description",
    "overview": "description",
    "summary": "description",
    "director": "director",
    "cast": "cast",
    "actors": "cast",
}

_FIELD_WEIGHTS: dict[str, float] = {
    "genres": 3.0,
    "tags": 2.0,
    "country": 1.0,
    "director": 1.0,
    "cast": 1.0,
    "description": 1.0,
}

RESULT_COLUMNS = [
    "title",
    "type",
    "genres",
    "release_year",
    "imdb_rating",
    "score",
    "description",
    "director",
    "cast",
]


def _normalize_col(name: str) -> str:
    """Normaliza un nombre de columna para emparejar alias."""
    lowered = str(name).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")


def _tokenize(text: str) -> list[str]:
    """Tokeniza en alfanuméricos y descarta tokens de longitud ≤ 2."""
    if not text:
        return []
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2]


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    """Coseno entre dos dicts {token: peso}. Devuelve 0.0 si alguna norma es 0."""
    if not a or not b:
        return 0.0
    dot = 0.0
    smaller, larger = (a, b) if len(a) <= len(b) else (b, a)
    for token, weight in smaller.items():
        other = larger.get(token)
        if other is not None:
            dot += weight * other
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mapea columnas de variantes Kaggle 2021 a nombres canónicos."""
    rename: dict[str, str] = {}
    taken: set[str] = set()
    for col in df.columns:
        canonical = _ALIAS_TO_CANONICAL.get(_normalize_col(col))
        if canonical is None or canonical in taken:
            continue
        rename[col] = canonical
        taken.add(canonical)
    out = df.rename(columns=rename)
    for name in CANONICAL_COLUMNS:
        if name not in out.columns:
            out[name] = pd.NA
    return out


def _handle_rating(df: pd.DataFrame) -> pd.DataFrame:
    """Si imdb_rating es sobre todo categórico (TV-MA, PG-13), muévelo a content_rating."""
    original = df["imdb_rating"]
    numeric = pd.to_numeric(original, errors="coerce")
    non_null = original.notna() & (original.astype(str).str.strip() != "")
    if non_null.any():
        fail_ratio = numeric[non_null].isna().mean()
        if fail_ratio > 0.5:
            logger.info(
                "Columna de rating mayormente no numérica (%.0f%%); "
                "se guarda en content_rating e imdb_rating queda vacío.",
                fail_ratio * 100,
            )
            df["content_rating"] = original
            df["imdb_rating"] = pd.NA
            return df
    df["imdb_rating"] = numeric
    return df


def _coerce_release_year(value: object) -> object:
    """Extrae un año entero desde número, fecha o texto."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return pd.NA
    if pd.isna(value):
        return pd.NA
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric) and 1000 <= float(numeric) <= 2100:
        return int(numeric)
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.notna(parsed):
        return int(parsed.year)
    match = re.search(r"(?:18|19|20)\d{2}", str(value))
    if match:
        return int(match.group(0))
    return pd.NA


def _normalize_type(value: object) -> object:
    """Unifica Series → TV Show para el filtro de la UI."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    lowered = text.lower()
    if lowered in {"series", "tv show", "tvshow", "tv"}:
        return "TV Show"
    if lowered == "movie":
        return "Movie"
    return text


def _cell_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _build_weights(row: pd.Series) -> dict[str, float]:
    """Construye el dict ponderado de tokens para una fila."""
    weights: dict[str, float] = {}
    for field, field_weight in _FIELD_WEIGHTS.items():
        for token in _tokenize(_cell_text(row.get(field))):
            weights[token] = weights.get(token, 0.0) + field_weight
    return weights


def _combined_features(row: pd.Series) -> str:
    parts: list[str] = []
    for field in _FIELD_WEIGHTS:
        text = _cell_text(row.get(field)).strip()
        if text:
            parts.append(text)
    return " ".join(parts)


class NetflixRecommender:
    """Recomendador basado en contenido (cosine ponderado, sin librerías ML)."""

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.df: pd.DataFrame | None = None
        self._weights: list[dict[str, float]] = []
        self._title_index: dict[str, int] = {}
        self._titles: list[str] = []
        self._built = False

    def build(self) -> None:
        """Carga el CSV, canoniza columnas, tokeniza y arma pesos por título."""
        df = self._read_csv()
        df = _canonicalize_columns(df)
        df = _handle_rating(df)
        df["type"] = df["type"].map(_normalize_type)
        df["release_year"] = df["release_year"].map(_coerce_release_year)
        df["combined_features"] = df.apply(_combined_features, axis=1)
        df = df.reset_index(drop=True)

        self._weights = [_build_weights(row) for _, row in df.iterrows()]
        titles = df["title"].fillna("").astype(str).tolist()
        self._titles = titles
        self._title_index = {}
        for idx, title in enumerate(titles):
            key = title.strip().lower()
            if key and key not in self._title_index:
                self._title_index[key] = idx

        self.df = df
        self._built = True
        rated = int(df["imdb_rating"].notna().sum())
        logger.info("Dataset cargado: %s filas; %s con imdb_rating numérico.", len(df), rated)

    def _read_csv(self) -> pd.DataFrame:
        try:
            return pd.read_csv(self.csv_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            logger.warning("Fallo utf-8-sig; reintento con latin-1 (%s).", self.csv_path)
            return pd.read_csv(self.csv_path, encoding="latin-1")

    def find_title(self, query: str, cutoff: float = 0.6) -> int | None:
        """Resuelve un título: coincidencia exacta (sin mayúsculas) o difflib."""
        self._ensure_built()
        needle = query.strip()
        if not needle:
            return None
        exact = self._title_index.get(needle.lower())
        if exact is not None:
            return exact
        matches = difflib.get_close_matches(needle, self._titles, n=1, cutoff=cutoff)
        if not matches:
            return None
        return self._title_index.get(matches[0].strip().lower())

    def suggest_titles(self, query: str = "", limit: int = 80) -> list[str]:
        """Sugiere títulos para el Combobox (prefijo vacío = primeros N)."""
        self._ensure_built()
        if limit <= 0:
            return []
        if not query.strip():
            return self._titles[:limit]
        lowered = query.strip().lower()
        out: list[str] = []
        for title in self._titles:
            if lowered in title.lower():
                out.append(title)
                if len(out) >= limit:
                    break
        return out

    def recommend(
        self,
        title: str,
        n: int = 10,
        media_type: str | None = None,
        min_rating: float | None = None,
    ) -> pd.DataFrame:
        """Devuelve las n recomendaciones más similares (sin incluir el título consulta)."""
        self._ensure_built()
        assert self.df is not None
        if n <= 0:
            return pd.DataFrame(columns=RESULT_COLUMNS)

        query_idx = self.find_title(title)
        if query_idx is None:
            raise ValueError(
                f'Título no encontrado: "{title}". '
                "Prueba con otra grafía o elige una sugerencia de la lista."
            )

        query_weights = self._weights[query_idx]
        scored: list[tuple[int, float]] = []
        for idx, candidate in enumerate(self._weights):
            if idx == query_idx:
                continue
            scored.append((idx, _cosine_dict(query_weights, candidate)))
        scored.sort(key=lambda item: item[1], reverse=True)

        type_filter = media_type.strip().lower() if media_type else None
        rows: list[dict[str, object]] = []
        for idx, score in scored:
            row = self.df.iloc[idx]
            if type_filter is not None:
                row_type = _cell_text(row["type"]).strip().lower()
                if row_type != type_filter:
                    continue
            if min_rating is not None:
                rating = row["imdb_rating"]
                if pd.isna(rating) or float(rating) < float(min_rating):
                    continue
            rows.append(
                {
                    "title": row["title"],
                    "type": row["type"],
                    "genres": row["genres"],
                    "release_year": row["release_year"],
                    "imdb_rating": row["imdb_rating"],
                    "score": score,
                    "description": row["description"],
                    "director": row["director"],
                    "cast": row["cast"],
                }
            )
            if len(rows) >= n:
                break
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)

    def _ensure_built(self) -> None:
        if not self._built or self.df is None:
            raise RuntimeError("Llama a build() antes de recomendar o buscar títulos.")

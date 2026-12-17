"""Interfaz Tkinter del recomendador Netflix (v1). Solo UI e hilos."""

from __future__ import annotations

import logging
import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from recommender import NetflixRecommender

logger = logging.getLogger(__name__)

DEFAULT_CSV = Path("netflixData.csv")


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text in {"", "nan", "<NA>", "None", "NaT"}


def _is_number(value: object) -> bool:
    if _is_missing(value):
        return False
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _fmt(value: object) -> str:
    if _is_missing(value):
        return "—"
    return str(value)


class RecommenderApp(tk.Tk):
    """Ventana principal: filtros, Treeview y panel de detalle."""

    def __init__(self, csv_path: Path | str = DEFAULT_CSV) -> None:
        super().__init__()
        self.csv_path = Path(csv_path)
        self.engine: NetflixRecommender | None = None
        self._queue: queue.Queue[tuple] = queue.Queue()
        self._busy = False
        self._detail_rows: list[dict] = []

        self.title("Netflix Recommender — v1 (basic Python, local)")
        self.geometry("1120x680")
        self.minsize(900, 520)

        self.title_var = tk.StringVar()
        self.type_var = tk.StringVar(value="Todos")
        self.n_var = tk.IntVar(value=10)
        self.imdb_var = tk.DoubleVar(value=0.0)
        self.status_var = tk.StringVar(value="Listo.")

        self._build_ui()

        if not self.csv_path.exists():
            self.btn_recommend.configure(state="disabled")
            self.status_var.set("Falta netflixData.csv en la raíz del proyecto.")
            messagebox.showwarning(
                "Dataset no encontrado",
                "No se encontró netflixData.csv en la carpeta del proyecto.\n\n"
                "Descárgalo desde:\n"
                "https://www.kaggle.com/datasets/satpreetmakhija/netflix-movies-and-tv-shows-2021\n\n"
                "Colócalo junto a app.py con el nombre exacto netflixData.csv y vuelve a abrir la app.",
            )
        else:
            self._start_load()

        self.after(100, self._poll_queue)

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")

        ttk.Label(top, text="Título").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.title_combo = ttk.Combobox(top, textvariable=self.title_var, width=42)
        self.title_combo.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        self.title_combo.configure(postcommand=self._refresh_suggestions)

        ttk.Label(top, text="Tipo").grid(row=0, column=2, sticky="w", padx=(0, 6))
        self.type_combo = ttk.Combobox(
            top,
            textvariable=self.type_var,
            values=("Todos", "Movie", "TV Show"),
            state="readonly",
            width=12,
        )
        self.type_combo.grid(row=0, column=3, padx=(0, 12))

        ttk.Label(top, text="N").grid(row=0, column=4, sticky="w", padx=(0, 6))
        self.n_spin = ttk.Spinbox(top, from_=1, to=50, textvariable=self.n_var, width=6)
        self.n_spin.grid(row=0, column=5, padx=(0, 12))

        ttk.Label(top, text="IMDb mín").grid(row=0, column=6, sticky="w", padx=(0, 6))
        self.imdb_spin = ttk.Spinbox(
            top,
            from_=0.0,
            to=10.0,
            increment=0.5,
            textvariable=self.imdb_var,
            width=6,
            state="disabled",
        )
        self.imdb_spin.grid(row=0, column=7, padx=(0, 12))

        self.btn_recommend = ttk.Button(top, text="Recomendar", command=self._on_recommend)
        self.btn_recommend.grid(row=0, column=8)
        top.columnconfigure(1, weight=1)

        # Marco nombrado para que v2 envuelva resultados en un Notebook.
        self.results_frame = ttk.Frame(self, padding=(10, 0))
        self.results_frame.pack(fill="both", expand=True)

        panes = ttk.Panedwindow(self.results_frame, orient="horizontal")
        panes.pack(fill="both", expand=True)

        left = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left, weight=3)
        panes.add(right, weight=2)

        columns = ("title", "type", "year", "imdb", "score", "genres")
        self.tree = ttk.Treeview(left, columns=columns, show="headings", selectmode="browse")
        headings = {
            "title": "Título",
            "type": "Tipo",
            "year": "Año",
            "imdb": "IMDb",
            "score": "Score",
            "genres": "Géneros",
        }
        widths = {"title": 220, "type": 80, "year": 60, "imdb": 60, "score": 70, "genres": 200}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col], stretch=col in {"title", "genres"})
        yscroll = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=yscroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        ttk.Label(right, text="Detalle").pack(anchor="w")
        self.detail = tk.Text(right, wrap="word", state="disabled", height=20)
        self.detail.pack(fill="both", expand=True, pady=(4, 0))

        status = ttk.Frame(self, padding=(10, 6))
        status.pack(fill="x")
        ttk.Label(status, textvariable=self.status_var).pack(anchor="w")

    def _refresh_suggestions(self) -> None:
        if self.engine is None:
            self.title_combo["values"] = ()
            return
        query = self.title_var.get()
        self.title_combo["values"] = self.engine.suggest_titles(query, limit=80)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy or self.engine is None else "normal"
        self.btn_recommend.configure(state=state)

    def _start_load(self) -> None:
        self._set_busy(True)
        self.status_var.set("Cargando dataset…")
        thread = threading.Thread(target=self._load_worker, daemon=True)
        thread.start()

    def _load_worker(self) -> None:
        try:
            engine = NetflixRecommender(self.csv_path)
            engine.build()
            self._queue.put(("loaded", engine, None))
        except Exception as exc:
            logger.exception("Error al cargar el dataset")
            self._queue.put(("error", None, exc))

    def _on_recommend(self) -> None:
        if self.engine is None or self._busy:
            return
        title = self.title_var.get().strip()
        if not title:
            messagebox.showinfo("Título vacío", "Elige o escribe un título para recomendar.")
            return
        try:
            n = int(self.n_var.get())
        except (tk.TclError, ValueError):
            n = 10
        n = max(1, min(50, n))
        type_choice = self.type_var.get().strip()
        media_type = None if type_choice in {"", "Todos"} else type_choice
        min_rating = None
        if str(self.imdb_spin.cget("state")) != "disabled":
            try:
                min_rating = float(self.imdb_var.get())
            except (tk.TclError, ValueError):
                min_rating = 0.0
        self._set_busy(True)
        self.status_var.set("Calculando recomendaciones…")
        thread = threading.Thread(
            target=self._recommend_worker,
            args=(title, n, media_type, min_rating),
            daemon=True,
        )
        thread.start()

    def _recommend_worker(
        self,
        title: str,
        n: int,
        media_type: str | None,
        min_rating: float | None,
    ) -> None:
        try:
            assert self.engine is not None
            df = self.engine.recommend(title, n=n, media_type=media_type, min_rating=min_rating)
            self._queue.put(("results", df, None))
        except Exception as exc:
            logger.exception("Error al recomendar")
            self._queue.put(("error", None, exc))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload, err = self._queue.get_nowait()
                if kind == "loaded":
                    self._on_loaded(payload)
                elif kind == "results":
                    self._on_results(payload)
                elif kind == "error":
                    self._on_error(err)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _on_loaded(self, engine: NetflixRecommender) -> None:
        self.engine = engine
        assert engine.df is not None
        has_imdb = bool(engine.df["imdb_rating"].notna().any())
        self.imdb_spin.configure(state="normal" if has_imdb else "disabled")
        self._refresh_suggestions()
        self._set_busy(False)
        self.status_var.set(f"Listo. {len(engine.df)} títulos cargados.")

    def _on_results(self, df) -> None:
        self.tree.delete(*self.tree.get_children())
        self._detail_rows = df.to_dict("records")
        for i, row in enumerate(self._detail_rows):
            year = row.get("release_year")
            imdb = row.get("imdb_rating")
            score = row.get("score")
            self.tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    _fmt(row.get("title")),
                    _fmt(row.get("type")),
                    str(int(year)) if _is_number(year) else _fmt(year),
                    f"{float(imdb):.1f}" if _is_number(imdb) else _fmt(imdb),
                    f"{float(score):.3f}" if _is_number(score) else _fmt(score),
                    _fmt(row.get("genres")),
                ),
            )
        self._set_detail("")
        if self._detail_rows:
            self.tree.selection_set("0")
            self.tree.focus("0")
            self._show_detail(0)
        self._set_busy(False)
        self.status_var.set(f"{len(self._detail_rows)} recomendaciones.")

    def _on_error(self, err: BaseException | None) -> None:
        self._set_busy(False)
        message = str(err) if err else "Error desconocido."
        self.status_var.set(message)
        messagebox.showerror("Error", message)

    def _on_select(self, _event: object = None) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        try:
            idx = int(selection[0])
        except ValueError:
            return
        self._show_detail(idx)

    def _show_detail(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._detail_rows):
            return
        row = self._detail_rows[idx]
        year = row.get("release_year")
        imdb = row.get("imdb_rating")
        score = row.get("score")
        year_s = str(int(year)) if _is_number(year) else _fmt(year)
        imdb_s = f"{float(imdb):.1f}" if _is_number(imdb) else _fmt(imdb)
        score_s = f"{float(score):.3f}" if _is_number(score) else _fmt(score)
        lines = [
            f"Título: {_fmt(row.get('title'))}",
            f"Tipo: {_fmt(row.get('type'))}",
            f"Año: {year_s}",
            f"IMDb: {imdb_s}",
            f"Score: {score_s}",
            f"Géneros: {_fmt(row.get('genres'))}",
            f"Director: {_fmt(row.get('director'))}",
            f"Reparto: {_fmt(row.get('cast'))}",
            "",
            "Sinopsis:",
            _fmt(row.get("description")),
        ]
        self._set_detail("\n".join(lines))

    def _set_detail(self, text: str) -> None:
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        if text:
            self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = RecommenderApp()
    app.mainloop()


if __name__ == "__main__":
    main()

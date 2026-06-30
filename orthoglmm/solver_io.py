"""IO helpers for solver progress, checkpoints, and streamed outputs."""

from __future__ import annotations

import csv
from pathlib import Path
import queue
import sys
import threading

import pandas as pd


def resolve_checkpoint_path(args) -> Path:
    if getattr(args, "checkpoint_path", None):
        return Path(args.checkpoint_path)
    out_csv = Path(args.out_csv)
    return out_csv.parent / "checkpoints" / f"{out_csv.stem}.checkpoint.csv"


def legacy_checkpoint_path(args) -> Path:
    return Path(args.out_csv).with_suffix(".checkpoint.csv")


def find_resume_checkpoint(args, preferred: Path) -> Path | None:
    if preferred.exists():
        return preferred
    legacy = legacy_checkpoint_path(args)
    if legacy.exists():
        print(
            f"WARNING: using legacy sibling checkpoint {legacy}; future checkpoints will be written to {preferred}",
            file=sys.stderr,
        )
        return legacy
    return None


def load_resume_rows(args, checkpoint_path: Path | None) -> tuple[list[dict], set[str], int]:
    """Load checkpoint rows and completed OG ids for resume mode."""

    if not args.resume or checkpoint_path is None:
        return [], set(), 0

    resume_path = find_resume_checkpoint(args, checkpoint_path)
    if resume_path is None:
        return [], set(), 0

    resume_df = pd.read_csv(resume_path)
    rows = resume_df.to_dict("records")
    done_ogs = set(resume_df["orthogroup_id"].astype(str).unique())
    print(
        f"[solver] Resume: loaded {len(rows)} rows ({len(done_ogs)} OGs) from {resume_path}"
    )
    return rows, done_ogs, len(rows)


def write_checkpoint(rows: list[dict], checkpoint_path: Path) -> None:
    """Atomically write checkpoint rows to avoid readers seeing partial files."""

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(
        f".{checkpoint_path.name}.tmp-{threading.get_ident()}"
    )
    try:
        pd.DataFrame(rows).to_csv(tmp_path, index=False)
        tmp_path.replace(checkpoint_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


class AsyncProgressLogger:
    """Best-effort nonblocking progress logger for solver loops."""

    def __init__(self, *, maxsize: int = 512, printer=print):
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._printer = printer
        self._thread = threading.Thread(target=self._log_writer, daemon=True)
        self.write_errors: list[str] = []

    def _log_writer(self) -> None:
        while True:
            msg = self._queue.get()
            if msg is None:
                break
            try:
                self._printer(msg)
            except Exception as exc:  # pragma: no cover - defensive progress I/O
                self.write_errors.append(str(exc))

    def start(self) -> "AsyncProgressLogger":
        self._thread.start()
        return self

    def put(self, msg: str) -> bool:
        try:
            self._queue.put_nowait(msg)
        except queue.Full:
            return False
        return True

    def close(self, *, timeout: float = 10.0) -> None:
        self._queue.put(None)
        self._thread.join(timeout=timeout)


def write_solver_outputs(df: pd.DataFrame, out_csv: Path, out_format: str) -> list[str]:
    """Write solver results in the requested format and return output paths."""

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if out_format in ("csv", "both"):
        df.to_csv(out_csv, index=False)
        written.append(str(out_csv))
    if out_format in ("parquet", "both"):
        pq_path = (
            out_csv if out_csv.suffix == ".parquet" else out_csv.with_suffix(".parquet")
        )
        df.to_parquet(pq_path, index=False)
        written.append(str(pq_path))
    return written


class StreamingResultWriter:
    """Bounded-memory writer for matrix scan result rows."""

    def __init__(
        self, out_csv: Path, out_format: str, *, batch_size: int = 50000
    ) -> None:
        self.out_csv = Path(out_csv)
        self.out_format = str(out_format)
        self.batch_size = max(1, int(batch_size))
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self._csv_tmp = self.out_csv.with_name(f".{self.out_csv.name}.tmp")
        self._pq_path = (
            self.out_csv
            if self.out_csv.suffix == ".parquet"
            else self.out_csv.with_suffix(".parquet")
        )
        self._pq_tmp = self._pq_path.with_name(f".{self._pq_path.name}.tmp")
        self._pq_parts_dir = self._pq_path.with_name(f".{self._pq_path.stem}.parts.tmp")
        self._buffer: list[dict] = []
        self._columns: list[str] = []
        self._csv_rows = 0
        self._pq_parts: list[Path] = []
        self.rows_written = 0
        for path in (self._csv_tmp, self._pq_tmp):
            if path.exists():
                path.unlink()
        if self._pq_parts_dir.exists():
            for part in self._pq_parts_dir.glob("part-*.parquet"):
                part.unlink()
            self._pq_parts_dir.rmdir()

    @property
    def enabled(self) -> bool:
        return self.out_format in {"csv", "parquet", "both"}

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        self._buffer.extend(rows)
        self.rows_written += len(rows)
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def _ensure_columns(self, rows: list[dict]) -> None:
        new_cols = [
            str(col)
            for row in rows
            for col in row.keys()
            if str(col) not in self._columns
        ]
        if not new_cols:
            return
        self._columns.extend(dict.fromkeys(new_cols))
        if self._csv_rows and self.out_format in {"csv", "both"}:
            rewritten = self._csv_tmp.with_name(f".{self._csv_tmp.name}.rewrite")
            with (
                self._csv_tmp.open("r", newline="", encoding="utf-8") as src,
                rewritten.open("w", newline="", encoding="utf-8") as dst,
            ):
                reader = csv.DictReader(src)
                writer = csv.DictWriter(dst, fieldnames=self._columns)
                writer.writeheader()
                for row in reader:
                    writer.writerow({col: row.get(col, "") for col in self._columns})
            rewritten.replace(self._csv_tmp)

    def flush(self) -> None:
        if not self._buffer:
            return
        rows = self._buffer
        self._buffer = []
        self._ensure_columns(rows)
        frame = pd.DataFrame(rows)
        if self._columns:
            frame = frame.reindex(columns=self._columns)
        if self.out_format in {"csv", "both"}:
            frame.to_csv(
                self._csv_tmp,
                index=False,
                mode="a" if self._csv_rows else "w",
                header=not self._csv_rows,
            )
            self._csv_rows += len(frame)
        if self.out_format in {"parquet", "both"}:
            self._pq_parts_dir.mkdir(parents=True, exist_ok=True)
            part = self._pq_parts_dir / f"part-{len(self._pq_parts):05d}.parquet"
            frame.to_parquet(part, index=False)
            self._pq_parts.append(part)

    def close(self) -> list[str]:
        self.flush()
        written: list[str] = []
        if self.out_format in {"csv", "both"}:
            if self._csv_tmp.exists():
                self._csv_tmp.replace(self.out_csv)
            else:
                pd.DataFrame(columns=self._columns).to_csv(self.out_csv, index=False)
            written.append(str(self.out_csv))
        if self.out_format in {"parquet", "both"}:
            if self._pq_parts:
                frames = [pd.read_parquet(part) for part in self._pq_parts]
                pd.concat(frames, ignore_index=True).reindex(
                    columns=self._columns
                ).to_parquet(self._pq_tmp, index=False)
            else:
                pd.DataFrame(columns=self._columns).to_parquet(
                    self._pq_tmp, index=False
                )
            self._pq_tmp.replace(self._pq_path)
            written.append(str(self._pq_path))
            if self._pq_parts_dir.exists():
                for part in self._pq_parts_dir.glob("part-*.parquet"):
                    part.unlink()
                self._pq_parts_dir.rmdir()
        return written

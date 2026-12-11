"""Reading a study table from CSV into a validated, typed structure.

The library never guesses about clinical semantics: callers name the time,
event, group and covariate columns explicitly (the CLI does the same), so a
mis-labelled column fails loudly instead of silently inverting the analysis.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Iterable, Sequence

_TRUE = {"1", "1.0", "true", "t", "yes", "y", "event", "dead", "death", "deceased"}
_FALSE = {"0", "0.0", "false", "f", "no", "n", "censor", "censored", "alive"}


class DataError(ValueError):
    """Raised when the input table cannot be interpreted as survival data."""


def parse_event(value: str) -> int:
    """Interpret a conventional 0/1 (or TRUE/FALSE) event indicator."""
    text = value.strip().lower()
    if text in _TRUE:
        return 1
    if text in _FALSE:
        return 0
    try:
        number = float(text)
    except ValueError as exc:
        raise DataError(f"unrecognised event value {value!r}; use 0/1 or TRUE/FALSE") from exc
    if number not in (0.0, 1.0):
        raise DataError(f"event indicator must be 0 or 1, got {value!r}")
    return int(number)


@dataclass
class Row:
    time: float
    event: int
    group: str
    covariates: dict[str, str]


@dataclass
class Dataset:
    rows: list[Row]
    group_column: str
    covariate_columns: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def times(self) -> list[float]:
        return [r.time for r in self.rows]

    @property
    def events(self) -> list[int]:
        return [r.event for r in self.rows]

    @property
    def groups(self) -> list[str]:
        return [r.group for r in self.rows]

    @property
    def group_labels(self) -> list[str]:
        """Distinct group labels, sorted, so reports are reproducible."""
        return sorted({r.group for r in self.rows})

    def subset(self, label: str) -> "Dataset":
        rows = [r for r in self.rows if r.group == label]
        return Dataset(rows, self.group_column, self.covariate_columns)

    def split_by_group(self) -> dict[str, "Dataset"]:
        return {label: self.subset(label) for label in self.group_labels}


def load_csv(
    path: str,
    time_column: str = "time",
    event_column: str = "event",
    group_column: str = "group",
    covariate_columns: Sequence[str] = (),
) -> Dataset:
    """Load a survival table and validate every field that will be used."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DataError(f"{path}: empty file")
        fields = [f.strip() for f in reader.fieldnames]
        for name in (time_column, event_column, group_column):
            if name not in fields:
                raise DataError(
                    f"{path}: missing column {name!r}; found {', '.join(fields)}"
                )
        for name in covariate_columns:
            if name not in fields:
                raise DataError(
                    f"{path}: missing covariate column {name!r}; found {', '.join(fields)}"
                )

        rows: list[Row] = []
        for lineno, raw in enumerate(reader, start=2):
            record = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            if not any(record.values()):
                continue
            try:
                time = float(record[time_column])
            except (TypeError, ValueError) as exc:
                raise DataError(f"{path}:{lineno}: time {record[time_column]!r} is not numeric") from exc
            if time < 0.0:
                raise DataError(f"{path}:{lineno}: negative survival time {time}")
            event = parse_event(record[event_column])
            group = record[group_column] or "all"
            rows.append(
                Row(
                    time=time,
                    event=event,
                    group=group,
                    covariates={c: record[c] for c in covariate_columns},
                )
            )

    if not rows:
        raise DataError(f"{path}: no data rows")
    if not any(r.event for r in rows):
        raise DataError(f"{path}: no events observed; survival estimates are undefined")
    return Dataset(rows, group_column, list(covariate_columns))


def write_csv(path: str, header: Iterable[str], records: Iterable[Iterable[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(header))
        for record in records:
            writer.writerow(list(record))

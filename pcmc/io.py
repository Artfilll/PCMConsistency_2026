"""Импорт и экспорт данных в форматах JSON и CSV.

Форматы МПС
-----------
JSON (одна матрица):
    {"name": "M23", "labels": ["A", "B", "C"],
     "matrix": [[1, "1/3", "1/5"], [3, 1, "1/2"], [5, 2, 1]]}
  либо только верхний треугольник:
    {"name": "M23", "n": 3, "upper": ["1/3", "1/5", "1/2"]}
JSON (коллекция): {"matrices": [ <матрица>, <матрица>, ... ]}
CSV: квадратная таблица чисел; первая строка может содержать подписи.
Элементы можно задавать дробями вида "1/3".

Таблица «объект–признак» (для ранжирования альтернатив), CSV:
    первая строка — имена признаков, далее строки значений; первый столбец
    может содержать имена объектов (если он нечисловой).
"""

from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .pcm import from_upper, validate


def parse_number(x) -> float:
    """Число из int/float или строки ("3", "0.25", "1/3")."""
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", ".")
    if "/" in s:
        return float(Fraction(s))
    return float(s)


def _is_number(x) -> bool:
    try:
        parse_number(x)
        return True
    except (ValueError, ZeroDivisionError):
        return False


def matrix_from_dict(d: dict) -> tuple[str, list[str], np.ndarray]:
    """МПС из словаря: имя, подписи, матрица."""
    name = d.get("name", "unnamed")
    if "matrix" in d:
        a = np.array([[parse_number(x) for x in row] for row in d["matrix"]], dtype=float)
    elif "upper" in d:
        n = int(d["n"])
        a = from_upper(n, [parse_number(x) for x in d["upper"]])
    else:
        raise ValueError(f"{name}: нужен ключ 'matrix' или пара 'n'+'upper'")
    validate(a)
    labels = d.get("labels") or [f"E{i + 1}" for i in range(a.shape[0])]
    return name, list(labels), a


def matrix_to_dict(name: str, a: np.ndarray, labels=None) -> dict:
    """Словарь для записи МПС в JSON."""
    return {
        "name": name,
        "labels": list(labels) if labels is not None else [f"E{i + 1}" for i in range(a.shape[0])],
        "matrix": [[round(float(x), 10) for x in row] for row in a],
    }


def load_matrices(path: str | Path) -> list[tuple[str, list[str], np.ndarray]]:
    """Читает одну или несколько МПС из .json или .csv."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "matrices" in data:
            return [matrix_from_dict(m) for m in data["matrices"]]
        if isinstance(data, dict) and "criteria" in data:
            return [matrix_from_dict(data["criteria"])] + [matrix_from_dict(m) for m in data.get("alternatives", [])]
        if isinstance(data, list):
            return [matrix_from_dict(m) for m in data]
        return [matrix_from_dict(data)]
    if path.suffix.lower() == ".csv":
        return [load_matrix_csv(path)]
    raise ValueError(f"Неподдерживаемый формат файла: {path.suffix} (нужен .json или .csv)")


def load_matrix_csv(path: str | Path) -> tuple[str, list[str], np.ndarray]:
    """Читает МПС из CSV с разделителем «,» или «;»."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;")
    rows = [r for r in csv.reader(text.splitlines(), dialect) if any(c.strip() for c in r)]
    labels = None
    if not all(_is_number(c) for c in rows[0]):
        labels = [c.strip() for c in rows[0]]
        rows = rows[1:]
    # строки могут начинаться с подписи
    if rows and not _is_number(rows[0][0]):
        rows = [r[1:] for r in rows]
        if labels and len(labels) == len(rows) + 1:
            labels = labels[1:]
    a = np.array([[parse_number(c) for c in r] for r in rows], dtype=float)
    validate(a)
    return path.stem, labels or [f"E{i + 1}" for i in range(a.shape[0])], a


def load_table_csv(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    """Читает таблицу «объект–признак»: объекты, признаки, значения."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;")
    rows = [r for r in csv.reader(text.splitlines(), dialect) if any(c.strip() for c in r)]
    header, body = [c.strip() for c in rows[0]], rows[1:]
    has_names = not _is_number(body[0][0])
    if has_names:
        objects = [r[0].strip() for r in body]
        attrs = header if len(header) == len(body[0]) - 1 else header[1:]
        values = [[parse_number(c) for c in r[1:]] for r in body]
    else:
        objects = [f"g{i + 1}" for i in range(len(body))]
        attrs = header
        values = [[parse_number(c) for c in r] for r in body]
    return objects, attrs, np.array(values, dtype=float)


def save_json(obj, path: str | Path) -> None:
    """Записывает объект в JSON."""
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

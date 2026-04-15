"""
Agent 1 — The Data Engineer (Data Ingestion, Schema & Cleaning)
================================================================
Responsibilities:
  • Handle the /upload route by loading CSV files into a Pandas DataFrame
  • Generate a schema: filename, number of rows, column names, data types,
    and a preview of the first 5 rows
  • Perform data cleaning when requested: convert dirty numeric columns
    (commas, currency symbols, spaces) into proper numeric values using
    pd.to_numeric(..., errors="coerce") and safely handle missing values
  • Validate all inputs and handle errors gracefully
  • No external APIs — all processing is strictly local
"""

from __future__ import annotations

import re
import traceback
from pathlib import Path
from typing import Any

import pandas as pd


class DataEngineer:
    """Stateful data-management agent that owns the current dataframe."""

    # Regex to strip common currency symbols, commas, whitespace
    _CLEAN_PATTERN = re.compile(r'[$€£¥₹,\s]+')

    def __init__(self, upload_dir: Path):
        self.upload_dir = upload_dir
        self.upload_dir.mkdir(exist_ok=True)
        self.df: pd.DataFrame | None = None
        self.filename: str = ""

    # ── Public Interface ────────────────────────────────────────

    def ingest(self, file_storage) -> dict[str, Any]:
        """
        Save the uploaded file, read it into a DataFrame, and return
        the schema dict.  Raises ValueError on bad input.

        Parameters
        ----------
        file_storage : werkzeug.datastructures.FileStorage
            The uploaded file from Flask's request.files.

        Returns
        -------
        dict  with keys: filename, rows, columns, fields, head
        """
        # Input validation
        filename = file_storage.filename or ""
        if not filename:
            raise ValueError("Empty filename")
        if not filename.lower().endswith(".csv"):
            raise ValueError("Only .csv files are supported")

        filepath = self.upload_dir / filename
        file_storage.save(str(filepath))

        try:
            self.df = pd.read_csv(filepath)
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV: {exc}")

        if self.df.empty:
            raise ValueError("The CSV file is empty or has no parsable data")

        self.filename = filename
        return self._build_schema()

    def get_clean_column(self, col_name: str) -> pd.Series:
        """
        Return a cleaned copy of the requested column.
        If the column looks textual but contains numbers hidden behind
        currency signs / commas, coerce them to numeric automatically.
        """
        if self.df is None:
            raise RuntimeError("No dataset loaded")
        if col_name not in self.df.columns:
            raise KeyError(f"Column '{col_name}' not found in dataset")

        series = self.df[col_name].copy()

        if not pd.api.types.is_numeric_dtype(series):
            series = self._coerce_numeric(series)
        return series

    def get_clean_df(self, columns: list[str] | None = None) -> pd.DataFrame:
        """
        Return a cleaned copy of the full dataframe (or the requested
        subset of columns).  Numeric coercion is applied to every
        column that can be converted.
        """
        if self.df is None:
            raise RuntimeError("No dataset loaded")

        df = self.df.copy()
        cols = columns if columns else df.columns.tolist()

        for col in cols:
            if col not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                converted = self._coerce_numeric(df[col])
                # Only replace if the conversion recovered >50% non-NaN values
                if converted.notna().sum() > 0.5 * len(converted):
                    df[col] = converted

        return df[cols] if columns else df

    # ── Internal helpers ────────────────────────────────────────

    # Suffix multipliers for financial shorthand
    _SUFFIXES = {'T': 1e12, 'B': 1e9, 'M': 1e6, 'K': 1e3}

    @classmethod
    def _coerce_numeric(cls, series: pd.Series) -> pd.Series:
        """
        Strip currency symbols ($, €, £, ¥, ₹), commas, and whitespace,
        then coerce to numeric with errors='coerce' to safely handle
        values that can't be converted (they become NaN).

        Also handles suffix multipliers: B (billion), M (million),
        K (thousand), T (trillion).  E.g. "$394.3B" → 394_300_000_000.
        """
        cleaned = series.astype(str).str.replace(
            cls._CLEAN_PATTERN, '', regex=True
        )
        # Handle percentage signs
        cleaned = cleaned.str.replace('%', '', regex=False)

        # Apply suffix multipliers (e.g. "394.3B" → 394.3 * 1e9)
        def _apply_suffix(val: str):
            if not val:
                return val
            last = val[-1].upper()
            if last in cls._SUFFIXES:
                num = pd.to_numeric(val[:-1], errors='coerce')
                if pd.notna(num):
                    return str(num * cls._SUFFIXES[last])
            return val

        cleaned = cleaned.apply(_apply_suffix)
        return pd.to_numeric(cleaned, errors='coerce')

    @staticmethod
    def _dtype_friendly(dtype) -> str:
        """Map pandas dtypes to human-readable type names."""
        s = str(dtype)
        if "int" in s:      return "Integer"
        if "float" in s:    return "Float"
        if "bool" in s:     return "Boolean"
        if "datetime" in s: return "DateTime"
        return "String"

    def _build_schema(self) -> dict[str, Any]:
        """
        Build a JSON-serialisable schema containing:
          - filename, rows, columns count
          - fields: list of {name, dtype}
          - head: first 5 rows as list of dicts
        """
        df = self.df
        return {
            "filename": self.filename,
            "rows":     int(df.shape[0]),
            "columns":  int(df.shape[1]),
            "fields": [
                {"name": col, "dtype": self._dtype_friendly(df[col].dtype)}
                for col in df.columns
            ],
            "head": df.head(5).fillna("").to_dict(orient="records"),
        }

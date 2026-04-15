"""
Agent 2 — The Data Analyst (Query Interpretation & Stats)
==========================================================
Responsibilities:
  • Handle user queries received through the /ask route
  • Interpret natural language input
  • Determine: TEXT-stats response or CHART request?
  • TEXT  → compute summaries using df.describe(), df.isnull().sum(),
            df.corr(), etc.
  • CHART → extract chart_type (pie, bar, scatter, line, histogram, auto),
            identify target_num and target_cat using case-insensitive and
            partial matching, validate column types, apply fallback logic
            (first numeric / first categorical when not explicitly specified)
  • No external APIs — all processing is strictly local
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd


# ── Data classes for structured inter-agent messages ────────────

@dataclass
class TextResult:
    """Payload when the answer is a text / statistics block."""
    content: str                          # Markdown-formatted answer


@dataclass
class ChartRequest:
    """Payload when the answer requires a chart from Agent 3."""
    chart_type: Literal["bar", "histogram", "scatter", "line", "pie", "auto"]
    target_num: str                       # Primary numeric column
    target_cat: str | None = None         # Optional categorical column
    second_num: str | None = None         # For scatter: second numeric axis
    title_hint: str = ""                  # Suggested chart title


class DataAnalyst:
    """Stateless query-interpretation agent."""

    # Keywords → intent buckets
    _TEXT_INTENTS: dict[str, list[str]] = {
        "describe":     ["describe", "summary", "statistic", "stats", "overview"],
        "shape":        ["shape", "size", "how many rows", "how many columns",
                         "row count", "column count", "dimensions"],
        "columns":      ["columns", "column names", "fields", "list columns",
                         "what columns", "show columns"],
        "missing":      ["null", "missing", "nan", "empty values", "blanks"],
        "head":         ["head", "first", "preview", "sample", "top rows",
                         "show data"],
        "correlation":  ["correlation", "corr", "correlate", "relationship between"],
        "unique":       ["unique", "distinct", "cardinality"],
        "dtypes":       ["dtype", "data type", "types", "column types"],
        "info":         ["info", "information", "metadata"],
        "value_counts": ["value count", "frequency", "distribution of",
                         "most common", "top values"],
        "mean":         ["mean", "average", "avg"],
        "median":       ["median", "middle value"],
        "sum":          ["total", "sum of", "grand total"],
        "min":          ["minimum", "lowest", "smallest", "min of"],
        "max":          ["maximum", "highest", "largest", "max of", "biggest"],
    }

    _CHART_KEYWORDS = [
        "plot", "chart", "graph", "visuali", "bar", "hist",
        "scatter", "line", "pie", "show me a", "draw", "create a",
        "generate a", "make a", "display a",
    ]

    # ── Public interface ────────────────────────────────────────

    def interpret(
        self,
        question: str,
        df: pd.DataFrame,
        filename: str,
    ) -> TextResult | ChartRequest:
        """
        Decide what the user wants and return either a TextResult
        (ready for Agent 4 to format) or a ChartRequest (for Agent 3).
        """
        if df is None or df.empty:
            return TextResult(content="⚠️ No dataset loaded. Please upload a CSV first.")

        q = question.lower().strip()

        if not q:
            return TextResult(content="⚠️ Empty question. Please ask something about your data.")

        # ── 1. Check chart intents first (more specific) ────────
        if any(kw in q for kw in self._CHART_KEYWORDS):
            return self._handle_chart(q, df)

        # ── 2. Check text-stat intents ──────────────────────────
        for intent, keywords in self._TEXT_INTENTS.items():
            if any(kw in q for kw in keywords):
                return self._handle_text(intent, q, df, filename)

        # ── 3. Fallback help message ────────────────────────────
        return TextResult(
            content=(
                f"I can answer questions about your **{filename}** dataset "
                f"({df.shape[0]:,} rows × {df.shape[1]} cols).\n\n"
                f"**Try asking:**\n"
                f"- *describe* — statistical summary\n"
                f"- *shape* — row/column counts\n"
                f"- *columns* — list all columns\n"
                f"- *missing values* — null value counts\n"
                f"- *correlation* — correlation matrix\n"
                f"- *unique values* — distinct counts\n"
                f"- *mean/median/sum/min/max of [column]*\n"
                f"- *plot a bar/pie/histogram/scatter/line chart*"
            )
        )

    # ── Text-stat handlers ──────────────────────────────────────

    @classmethod
    def _handle_text(
        cls, intent: str, q: str, df: pd.DataFrame, filename: str
    ) -> TextResult:

        if intent == "describe":
            desc = df.describe(include='all').round(2)
            return TextResult(
                content=f"📊 **Statistical Summary of {filename}:**\n```\n{desc.to_string()}\n```"
            )

        if intent == "shape":
            return TextResult(
                content=(
                    f"The dataset **{filename}** has "
                    f"**{df.shape[0]:,} rows** and **{df.shape[1]} columns**."
                )
            )

        if intent == "columns":
            col_info = "\n".join(
                f"  • **{col}** ({df[col].dtype})" for col in df.columns
            )
            return TextResult(
                content=f"📋 **Columns in {filename}:**\n{col_info}"
            )

        if intent == "missing":
            nulls = df.isnull().sum()
            total_null = nulls.sum()
            return TextResult(
                content=(
                    f"🔍 **Missing Values** (Total: {total_null:,}):\n"
                    f"```\n{nulls.to_string()}\n```"
                )
            )

        if intent == "head":
            return TextResult(
                content=f"👀 **First 5 rows of {filename}:**\n```\n{df.head().to_string()}\n```"
            )

        if intent == "correlation":
            numeric = df.select_dtypes(include="number")
            if numeric.empty:
                return TextResult(content="⚠️ No numeric columns found for correlation analysis.")
            corr = numeric.corr().round(3)
            return TextResult(
                content=f"🔗 **Correlation Matrix:**\n```\n{corr.to_string()}\n```"
            )

        if intent == "unique":
            uniques = {col: int(df[col].nunique()) for col in df.columns}
            return TextResult(
                content=f"🔢 **Unique Value Counts:**\n```\n{json.dumps(uniques, indent=2)}\n```"
            )

        if intent == "dtypes":
            dtype_info = "\n".join(
                f"  • **{col}**: {df[col].dtype}" for col in df.columns
            )
            return TextResult(content=f"📐 **Column Data Types:**\n{dtype_info}")

        if intent == "info":
            mem = df.memory_usage(deep=True).sum()
            mem_str = f"{mem / 1024:.1f} KB" if mem < 1_048_576 else f"{mem / 1_048_576:.1f} MB"
            return TextResult(
                content=(
                    f"ℹ️ **Dataset Info:**\n"
                    f"  • Filename: **{filename}**\n"
                    f"  • Rows: **{df.shape[0]:,}**\n"
                    f"  • Columns: **{df.shape[1]}**\n"
                    f"  • Memory: **{mem_str}**\n"
                    f"  • Missing values: **{df.isnull().sum().sum():,}**"
                )
            )

        if intent == "value_counts":
            # Try to find a mentioned column
            mentioned = cls._match_columns(q, df.columns.tolist())
            if mentioned:
                col = mentioned[0]
            else:
                # Fallback: first categorical column
                cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
                col = cat_cols[0] if cat_cols else df.columns[0]
            vc = df[col].value_counts().head(15)
            return TextResult(
                content=f"📊 **Top values in '{col}':**\n```\n{vc.to_string()}\n```"
            )

        # Single-stat intents (mean, median, sum, min, max)
        if intent in ("mean", "median", "sum", "min", "max"):
            return cls._handle_single_stat(intent, q, df)

        return TextResult(content="Could not process that text request.")

    @classmethod
    def _handle_single_stat(
        cls, stat: str, q: str, df: pd.DataFrame
    ) -> TextResult:
        """Compute a single aggregate stat for a specific or all numeric columns."""
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            return TextResult(content="⚠️ No numeric columns found.")

        # Try to find a mentioned column
        mentioned = cls._match_columns(q, numeric_cols)
        target_cols = mentioned if mentioned else numeric_cols

        stat_fn = {
            "mean":   lambda s: s.mean(),
            "median": lambda s: s.median(),
            "sum":    lambda s: s.sum(),
            "min":    lambda s: s.min(),
            "max":    lambda s: s.max(),
        }[stat]

        results = {}
        for col in target_cols:
            val = stat_fn(df[col])
            results[col] = round(float(val), 4) if pd.notna(val) else "N/A"

        emoji = {"mean": "📏", "median": "📐", "sum": "➕", "min": "⬇️", "max": "⬆️"}
        label = stat.capitalize()
        formatted = "\n".join(f"  • **{k}**: {v}" for k, v in results.items())
        return TextResult(content=f"{emoji.get(stat, '📊')} **{label}:**\n{formatted}")

    # ── Column matching helpers ──────────────────────────────────

    @staticmethod
    def _match_columns(q: str, columns: list[str]) -> list[str]:
        """
        Case-insensitive + partial matching of column names against
        the user query.  E.g. "val" in query matches column "Value",
        "ind" matches "Industry".

        Longer column names are checked first so "Employees" is
        preferred over a hypothetical "Emp" column.
        """
        q_lower = q.lower()
        # Sort by name length descending to prefer longer (more specific) matches
        sorted_cols = sorted(columns, key=lambda c: len(c), reverse=True)
        matched: list[str] = []
        for col in sorted_cols:
            col_low = col.lower()
            # Full match: column name appears in query
            if col_low in q_lower:
                matched.append(col)
                continue
            # Partial match: first 3+ chars of column appear as a token
            # in the query (avoids false positives from 1-2 char names)
            if len(col_low) >= 3 and col_low[:3] in q_lower:
                matched.append(col)
        return matched

    # ── Chart-intent handler ────────────────────────────────────

    @classmethod
    def _handle_chart(cls, q: str, df: pd.DataFrame) -> ChartRequest:
        """
        Parse the user's chart request: determine chart_type, target_num,
        target_cat, and second_num using case-insensitive partial matching
        with fallback logic.
        """
        # ── Determine chart type ────────────────────────────────
        chart_type: str = "auto"
        if "bar" in q:        chart_type = "bar"
        elif "scatter" in q:  chart_type = "scatter"
        elif "line" in q:     chart_type = "line"
        elif "pie" in q:      chart_type = "pie"
        elif "hist" in q:     chart_type = "histogram"

        # ── Column classification ───────────────────────────────
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        all_cols = df.columns.tolist()

        # Case-insensitive + partial matching against query
        mentioned = cls._match_columns(q, all_cols)

        # ── Identify target numeric column ──────────────────────
        target_num = None
        for col in mentioned:
            if col in numeric_cols:
                target_num = col
                break

        # Fallback: first numeric column
        if target_num is None:
            if not numeric_cols:
                return ChartRequest(
                    chart_type=chart_type,
                    target_num="",
                    title_hint="Error: No numeric columns available",
                )
            target_num = numeric_cols[0]

        # ── Identify categorical column ─────────────────────────
        target_cat = None
        for col in mentioned:
            if col in cat_cols and col != target_num:
                target_cat = col
                break

        # Fallback: first categorical column
        if target_cat is None and cat_cols:
            target_cat = cat_cols[0]

        # ── Identify second numeric column (for scatter) ────────
        second_num = None
        if chart_type == "scatter":
            for col in mentioned:
                if col in numeric_cols and col != target_num:
                    second_num = col
                    break
            # Fallback for scatter: pick second numeric column
            if second_num is None and len(numeric_cols) >= 2:
                for col in numeric_cols:
                    if col != target_num:
                        second_num = col
                        break

        # ── Auto-detect chart type from data shape ──────────────
        if chart_type == "auto":
            if target_cat and target_num:
                n_unique = df[target_cat].nunique()
                chart_type = "pie" if n_unique <= 8 else "bar"
            elif target_num:
                chart_type = "histogram"
            else:
                chart_type = "bar"

        return ChartRequest(
            chart_type=chart_type,
            target_num=target_num,
            target_cat=target_cat,
            second_num=second_num,
            title_hint=f"{chart_type.title()} of {target_num}"
                       + (f" by {target_cat}" if target_cat else ""),
        )

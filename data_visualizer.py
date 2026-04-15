"""
Agent 3 — The Data Visualizer (Matplotlib / Seaborn Expert)
============================================================
Responsibilities:
  • Receive ChartRequest parameters (chart_type, target_num, target_cat)
    from Agent 2
  • Apply mandatory dark-mode styling:
      plt.style.use("dark_background")
      sns.set_theme with custom dark palette
  • Render the chart with Matplotlib / Seaborn
  • Save the figure using fig.savefig(..., dpi=120, bbox_inches="tight",
    facecolor="#0f0a1e") in the /static/charts directory
  • Return only the generated filename
  • No external APIs — all processing is strictly local
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from .data_analyst import ChartRequest


# ── Constants: Dark-mode palette ────────────────────────────────

_DARK_THEME_RC = {
    "axes.facecolor":  "#1e1b4b",
    "grid.color":      "#334155",
    "grid.alpha":      0.3,
    "text.color":      "white",
    "axes.labelcolor": "white",
    "xtick.color":     "white",
    "ytick.color":     "white",
    "figure.facecolor": "#0f0a1e",
}

_FIG_FACECOLOR = "#0f0a1e"

# Curated color palette — vibrant yet harmonious on dark backgrounds
_PALETTE = [
    "#7c3aed", "#a78bfa", "#ddd6fe",  # Purples
    "#6366f1", "#818cf8",              # Indigos
    "#3b82f6", "#60a5fa",              # Blues
    "#06b6d4", "#22d3ee",              # Cyans
    "#10b981", "#34d399",              # Greens
]
_ACCENT_COLOR  = "#7c3aed"
_ACCENT_LIGHT  = "#a78bfa"
_EDGE_COLOR    = "#1e1b4b"


@dataclass
class ChartResult:
    """Return value after a chart is successfully generated."""
    filename: str          # e.g. "chart_1714934400_pie.png"
    chart_path: Path       # Absolute path on disk


class DataVisualizer:
    """Stateless chart-generation agent."""

    def __init__(self, chart_dir: Path):
        self.chart_dir = chart_dir
        self.chart_dir.mkdir(parents=True, exist_ok=True)

    # ── Public interface ────────────────────────────────────────

    def render(
        self,
        req: ChartRequest,
        df: pd.DataFrame,
    ) -> ChartResult:
        """
        Generate a chart image from the ChartRequest.

        Parameters
        ----------
        req : ChartRequest  (from Agent 2)
        df  : pd.DataFrame  (already cleaned by Agent 1)

        Returns
        -------
        ChartResult with filename and absolute path.

        Raises
        ------
        ValueError – when the request is invalid (missing columns, etc.)
        """
        # ── Input validation ────────────────────────────────────
        if not req.target_num:
            raise ValueError("No numeric column specified for charting.")
        if req.target_num not in df.columns:
            raise ValueError(f"Column '{req.target_num}' not found in dataset.")
        if req.target_cat and req.target_cat not in df.columns:
            raise ValueError(f"Column '{req.target_cat}' not found in dataset.")

        # ── Apply mandatory dark-mode styling ───────────────────
        plt.style.use("dark_background")
        sns.set_theme(
            style="darkgrid",
            rc=_DARK_THEME_RC,
            palette=_PALETTE,
        )

        fig, ax = plt.subplots(figsize=(9, 5.5))
        fig.patch.set_facecolor(_FIG_FACECOLOR)
        ax.set_facecolor("#1e1b4b")

        try:
            renderer = {
                "histogram": self._draw_histogram,
                "bar":       self._draw_bar,
                "pie":       self._draw_pie,
                "scatter":   self._draw_scatter,
                "line":      self._draw_line,
            }.get(req.chart_type)

            if renderer is None:
                raise ValueError(f"Unknown chart type: {req.chart_type}")

            renderer(ax, req, df)

            # ── Save ────────────────────────────────────────────
            fig.tight_layout(pad=1.5)
            chart_name = f"chart_{int(time.time())}_{req.chart_type}.png"
            chart_path = self.chart_dir / chart_name

            fig.savefig(
                str(chart_path),
                dpi=120,
                bbox_inches="tight",
                facecolor=_FIG_FACECOLOR,
            )
            return ChartResult(filename=chart_name, chart_path=chart_path)

        finally:
            plt.close(fig)

    # ── Individual chart renderers ──────────────────────────────

    @staticmethod
    def _draw_histogram(ax, req: ChartRequest, df: pd.DataFrame):
        data = df[req.target_num].dropna()
        if data.empty:
            raise ValueError(f"Column '{req.target_num}' has no valid numeric data.")

        ax.hist(
            data, bins=min(30, max(10, len(data) // 20)),
            color=_ACCENT_COLOR, edgecolor=_EDGE_COLOR, alpha=0.85,
            linewidth=0.8,
        )
        # Add a subtle KDE-like edge line
        ax.set_title(
            f"Distribution of {req.target_num}",
            fontsize=15, fontweight="bold", color="white", pad=12,
        )
        ax.set_xlabel(req.target_num, fontsize=11, labelpad=8)
        ax.set_ylabel("Frequency", fontsize=11, labelpad=8)
        ax.grid(axis='y', alpha=0.15)

    @staticmethod
    def _draw_bar(ax, req: ChartRequest, df: pd.DataFrame):
        if req.target_cat:
            grouped = df.groupby(req.target_cat)[req.target_num].mean()
            top = grouped.nlargest(12).sort_values(ascending=True)

            bars = ax.barh(
                top.index.astype(str), top.values,
                color=_PALETTE[:len(top)], edgecolor=_EDGE_COLOR,
                linewidth=0.6, height=0.6,
            )
            ax.set_title(
                f"Top {len(top)}: Mean {req.target_num} by {req.target_cat}",
                fontsize=15, fontweight="bold", color="white", pad=12,
            )
            ax.set_xlabel(f"Mean {req.target_num}", fontsize=11, labelpad=8)
            # Add value labels
            for bar in bars:
                width = bar.get_width()
                ax.text(
                    width * 1.01, bar.get_y() + bar.get_height() / 2,
                    f'{width:,.1f}', va='center', fontsize=8,
                    color=_ACCENT_LIGHT,
                )
        else:
            data = df[req.target_num].dropna().head(25)
            ax.bar(
                range(len(data)), data.values,
                color=_ACCENT_COLOR, edgecolor=_EDGE_COLOR, linewidth=0.6,
            )
            ax.set_title(
                f"Bar chart of {req.target_num}",
                fontsize=15, fontweight="bold", color="white", pad=12,
            )
            ax.set_xlabel("Index", fontsize=11, labelpad=8)
            ax.set_ylabel(req.target_num, fontsize=11, labelpad=8)
        ax.grid(axis='x' if req.target_cat else 'y', alpha=0.15)

    @staticmethod
    def _draw_pie(ax, req: ChartRequest, df: pd.DataFrame):
        if not req.target_cat:
            raise ValueError(
                f"A categorical column is required for pie charts. "
                f"Try: 'Plot a pie chart of {req.target_num} by <Category>'"
            )

        grouped = df.groupby(req.target_cat)[req.target_num].sum()
        top = grouped.nlargest(8)

        # If there are more categories, aggregate them into "Other"
        if len(grouped) > 8:
            other_sum = grouped.sum() - top.sum()
            if other_sum > 0:
                top["Other"] = other_sum

        colors = _PALETTE[:len(top)]
        wedges, texts, autotexts = ax.pie(
            top.values, labels=top.index.astype(str),
            autopct='%1.1f%%', colors=colors,
            textprops={'color': "white", 'fontsize': 9},
            pctdistance=0.78, labeldistance=1.08,
            wedgeprops={'edgecolor': _FIG_FACECOLOR, 'linewidth': 1.5},
            startangle=90,
        )
        for autotext in autotexts:
            autotext.set_fontsize(8)
            autotext.set_fontweight("bold")

        ax.set_ylabel("")
        ax.set_title(
            f"Share of {req.target_num} by {req.target_cat}",
            fontsize=15, fontweight="bold", color="white", pad=16,
        )

    @staticmethod
    def _draw_scatter(ax, req: ChartRequest, df: pd.DataFrame):
        if not req.second_num:
            raise ValueError(
                "Need a second numeric column for a scatter plot. "
                "Try: 'scatter plot of <col1> vs <col2>'"
            )
        if req.second_num not in df.columns:
            raise ValueError(f"Column '{req.second_num}' not found in dataset.")

        x_data = df[req.target_num].dropna()
        y_data = df[req.second_num].dropna()
        # Align indices
        common_idx = x_data.index.intersection(y_data.index)
        x_data = x_data.loc[common_idx]
        y_data = y_data.loc[common_idx]

        if x_data.empty:
            raise ValueError("No valid data points for scatter plot.")

        ax.scatter(
            x_data, y_data,
            c=_ACCENT_COLOR, alpha=0.6, edgecolors=_ACCENT_LIGHT,
            linewidth=0.4, s=40,
        )
        ax.set_xlabel(req.target_num, fontsize=11, labelpad=8)
        ax.set_ylabel(req.second_num, fontsize=11, labelpad=8)
        ax.set_title(
            f"{req.target_num} vs {req.second_num}",
            fontsize=15, fontweight="bold", color="white", pad=12,
        )
        ax.grid(alpha=0.15)

    @staticmethod
    def _draw_line(ax, req: ChartRequest, df: pd.DataFrame):
        data = df[req.target_num].dropna()
        if data.empty:
            raise ValueError(f"Column '{req.target_num}' has no valid data for line plot.")

        # Limit to at most 100 points for readability
        data = data.head(100)

        ax.plot(
            data.values, color=_ACCENT_COLOR, linewidth=2, alpha=0.9,
        )
        ax.fill_between(
            range(len(data)), data.values, alpha=0.12,
            color=_ACCENT_COLOR,
        )
        ax.set_title(
            f"Line plot of {req.target_num}",
            fontsize=15, fontweight="bold", color="white", pad=12,
        )
        ax.set_xlabel("Index", fontsize=11, labelpad=8)
        ax.set_ylabel(req.target_num, fontsize=11, labelpad=8)
        ax.grid(alpha=0.15)

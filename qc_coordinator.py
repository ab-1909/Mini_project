"""
Agent 4 — The QC Coordinator (API Response Formatting)
=======================================================
Responsibilities:
  • Receive outputs from Agent 2 (TextResult) and/or Agent 3 (ChartResult)
  • Convert text outputs into markdown blocks
  • Attach chart URLs in the format /static/charts/filename.png
  • Return a strictly structured JSON response:
      {"type": "chart" | "text", "answer": "```markdown\\n...\\n```", "charts": [...]}
  • Validate all inputs and handle errors gracefully
  • Ensure consistent, deterministic outputs
  • No external APIs — all processing is strictly local
"""

from __future__ import annotations

from typing import Any

from .data_analyst import TextResult, ChartRequest
from .data_visualizer import ChartResult


class QCCoordinator:
    """Stateless response-formatting agent."""

    @staticmethod
    def _wrap_markdown(text: str) -> str:
        """
        Wrap text content in a markdown code block so the frontend
        can render it with proper formatting.  If the text already
        contains triple-backtick blocks, return it as-is to avoid
        nested fences.
        """
        if "```" in text:
            return text
        return f"```markdown\n{text}\n```"

    @staticmethod
    def format_text(result: TextResult) -> dict[str, Any]:
        """
        Wrap a TextResult from Agent 2 into the standard API response.

        Returns
        -------
        dict with structure:
          {"type": "text", "answer": "<markdown content>", "charts": []}
        """
        if not isinstance(result, TextResult):
            return QCCoordinator.format_error("Invalid text result received.")

        answer = result.content if result.content else "No data available."
        answer = QCCoordinator._wrap_markdown(answer)

        return {
            "type":   "text",
            "answer": answer,
            "charts": [],
        }

    @staticmethod
    def format_chart(
        chart_result: ChartResult,
        answer_text: str = "Here is the chart you requested:",
    ) -> dict[str, Any]:
        """
        Wrap a ChartResult from Agent 3 into the standard API response.

        Chart URL is always /static/charts/<filename>.png.

        Returns
        -------
        dict with structure:
          {"type": "chart", "answer": "<markdown text>", "charts": ["/static/charts/..."]}
        """
        if not isinstance(chart_result, ChartResult):
            return QCCoordinator.format_error("Invalid chart result received.")

        if not chart_result.filename:
            return QCCoordinator.format_error("Chart generation failed — no filename returned.")

        answer_text = QCCoordinator._wrap_markdown(answer_text)

        chart_url = f"/static/charts/{chart_result.filename}"
        return {
            "type":   "chart",
            "answer": answer_text,
            "charts": [chart_url],
        }

    @staticmethod
    def format_error(message: str) -> dict[str, Any]:
        """
        Wrap an error into a text-type response so the frontend
        always gets a consistent shape.

        Returns
        -------
        dict with structure:
          {"type": "text", "answer": "⚠️ <message>", "charts": []}
        """
        answer = f"⚠️ {message}"
        answer = QCCoordinator._wrap_markdown(answer)
        return {
            "type":   "text",
            "answer": answer,
            "charts": [],
        }

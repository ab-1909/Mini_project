"""
4-Agent Local Data Analysis Pipeline
=====================================
All processing is strictly local — no external APIs.

Agent 1: DataEngineer     — Data prep, cleaning, schema generation
Agent 2: DataAnalyst      — Query interpretation, stats execution
Agent 3: DataVisualizer   — Matplotlib/Seaborn chart generation (dark-mode)
Agent 4: QCCoordinator    — API response formatting (JSON + markdown)
"""

from .data_engineer import DataEngineer
from .data_analyst import DataAnalyst
from .data_visualizer import DataVisualizer
from .qc_coordinator import QCCoordinator

__all__ = ["DataEngineer", "DataAnalyst", "DataVisualizer", "QCCoordinator"]

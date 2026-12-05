"""Reporting, chart generation, model comparison, and automatic academic PDF generation."""
from .charts import (
    draw_architecture_comparison_diagram,
    draw_cleaning_pipeline_diagram,
    plot_cleaning_charts,
    plot_comparison_charts,
    plot_training_artifacts,
)
from .comparison import compare_and_rank, discover_experiments
from .pdf_report import generate_academic_pdf, shape_arabic

__all__ = [
    "draw_architecture_comparison_diagram",
    "draw_cleaning_pipeline_diagram",
    "plot_cleaning_charts",
    "plot_comparison_charts",
    "plot_training_artifacts",
    "compare_and_rank",
    "discover_experiments",
    "generate_academic_pdf",
    "shape_arabic",
]

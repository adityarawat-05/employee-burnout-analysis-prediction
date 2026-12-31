"""Reusable exploratory-analysis helpers."""

from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def save_eda_figure(fig: plt.Figure, output_path: Union[str, Path]) -> None:
    """Save a chart with readable dimensions and no excess margins."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def burn_rate_by_category(
    df: pd.DataFrame,
    category: str,
    output_path: Union[str, Path],
) -> None:
    """Create a categorical burn-rate box plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x=category, y="Burn Rate", ax=ax)
    ax.set_title(f"Burn Rate by {category}")
    ax.set_xlabel(category)
    ax.set_ylabel("Burn Rate")
    save_eda_figure(fig, output_path)

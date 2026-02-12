"""
Interactive dashboard for exploring trial results.

Launches a Panel-based web server that displays per-node metric
comparisons, module rankings, and allows drilling down into
individual query results.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def make_trial_summary_md(trial_dir: str) -> str:
    """Generate a Markdown summary of trial results.

    Args:
        trial_dir: Path to the completed trial directory.

    Returns:
        Markdown-formatted string with the trial summary.
    """
    trial_path = Path(trial_dir)
    summary_path = trial_path / "summary.csv"

    if not summary_path.exists():
        return "# No summary found\n\nTrial summary.csv not found."

    summary_df = pd.read_csv(summary_path)
    lines = [f"# Trial Summary: {trial_path.name}\n"]

    for _, row in summary_df.iterrows():
        lines.append(f"## Node Line: {row.get('node_line_name', 'N/A')}")
        lines.append(f"- Nodes evaluated: {row.get('num_nodes', 'N/A')}")
        lines.append("")

    # Look for per-node summaries
    for node_line_dir in sorted(trial_path.iterdir()):
        if not node_line_dir.is_dir():
            continue
        for node_dir in sorted(node_line_dir.iterdir()):
            if not node_dir.is_dir():
                continue
            node_summary = node_dir / "summary.csv"
            if node_summary.exists():
                df = pd.read_csv(node_summary)
                lines.append(f"### {node_dir.name}")
                lines.append(df.to_markdown(index=False))
                lines.append("")

    return "\n".join(lines)


def run_dashboard(trial_dir: str, port: int = 7690) -> None:
    """Launch an interactive Panel dashboard for trial results.

    Args:
        trial_dir: Path to the completed trial directory.
        port: Port for the Panel server (default 7690).
    """
    try:
        import panel as pn
    except ImportError:
        logger.error(
            "Panel is not installed. Install with: pip install panel bokeh"
        )
        raise

    trial_path = Path(trial_dir)
    if not trial_path.exists():
        raise FileNotFoundError(f"Trial directory not found: {trial_dir}")

    pn.extension()

    # Build dashboard components
    summary_md = make_trial_summary_md(trial_dir)
    summary_pane = pn.pane.Markdown(summary_md)

    # Config viewer
    config_path = trial_path / "config.yaml"
    config_text = ""
    if config_path.exists():
        config_text = config_path.read_text()
    config_pane = pn.pane.Markdown(f"```yaml\n{config_text}\n```")

    # Node result views
    node_tabs = _build_node_tabs(trial_path)

    # Assemble dashboard
    tabs = pn.Tabs(
        ("Summary", summary_pane),
        ("Node Results", node_tabs),
        ("Configuration", config_pane),
    )

    template = pn.template.FastListTemplate(
        title=f"AutoRAG Trial: {trial_path.name}",
        main=[tabs],
    )

    logger.info("Starting dashboard on port %d", port)
    template.show(port=port)


def _build_node_tabs(trial_path: Path) -> "pn.Tabs":
    """Build per-node result tabs for the dashboard."""
    import panel as pn

    tabs = pn.Tabs()

    for node_line_dir in sorted(trial_path.iterdir()):
        if not node_line_dir.is_dir():
            continue
        for node_dir in sorted(node_line_dir.iterdir()):
            if not node_dir.is_dir():
                continue
            summary_path = node_dir / "summary.csv"
            if summary_path.exists():
                df = pd.read_csv(summary_path)
                table = pn.widgets.DataFrame(df, name=node_dir.name)
                tabs.append((node_dir.name, table))

    if not tabs.objects:
        tabs.append(("No Results", pn.pane.Markdown("No node results found.")))

    return tabs

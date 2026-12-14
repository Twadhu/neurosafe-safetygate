"""Responsive, escaped HTML for live dashboard metrics."""

from collections.abc import Iterable
from html import escape

METRIC_CSS = """
<style>
.ns-metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
    gap: 12px;
    margin: 4px 0 12px;
}
.ns-metric-card {
    min-width: 0;
    background: #101c2b;
    border: 1px solid #263a50;
    border-radius: 12px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
}
.ns-metric-label, .ns-metric-value {
    white-space: normal;
    overflow-wrap: anywhere;
    line-height: 1.3;
}
.ns-metric-label { color: #b8c9db; font-size: 0.85rem; }
.ns-metric-value {
    color: #eef6ff;
    font-size: 1.35rem;
    font-weight: 650;
    font-variant-numeric: tabular-nums;
}
</style>
"""


def metric_grid(items: Iterable[tuple[str, object]]) -> str:
    """Render complete labels and values without trusting incoming telemetry as HTML."""
    cards = []
    for label, value in items:
        cards.append(
            '<div class="ns-metric-card">'
            f'<div class="ns-metric-label">{escape(str(label))}</div>'
            f'<div class="ns-metric-value">{escape(str(value))}</div></div>'
        )
    return '<div class="ns-metric-grid">' + "".join(cards) + "</div>"

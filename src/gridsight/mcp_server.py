from __future__ import annotations

import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from gridsight.certified_model import ModelTask
from gridsight.live_scoring import score_live


def build_server(database: Path, model_root: Path, region: str = "VIC1") -> FastMCP:
    """Expose the operator-configured lake and model runs over local stdio."""
    server = FastMCP(
        "GridSight AU",
        instructions=(
            "Use saved backtest metrics for historical evaluation. "
            "Use live forecast status for the next interval. "
            "A null prediction means the server withheld the forecast."
        ),
    )
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=read_only)
    def get_model_results(task: ModelTask) -> dict:
        """Return held-out metrics, split dates and certified dataset lineage for a model."""
        path = model_root / task.value / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics.get("task") != task.value or metrics.get("region") != region.upper():
            raise ValueError("Configured model metrics do not match the requested task and region")
        return metrics

    @server.tool(annotations=read_only)
    def get_live_forecast(task: ModelTask) -> dict:
        """Read the lake and return a forecast or the precise reason it was withheld."""
        return score_live(database, model_root / task.value / "model.joblib", task, region)

    return server

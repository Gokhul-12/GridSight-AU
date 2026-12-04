import asyncio
import json
import sys

import pytest

from gridsight.lake import connect_lake

mcp = pytest.importorskip("mcp")


def test_mcp_stdio_exposes_only_read_only_tools(tmp_path):
    database = tmp_path / "lake.sqlite"
    with connect_lake(database):
        pass
    original_db = database.read_bytes()
    model_dir = tmp_path / "demand"
    model_dir.mkdir()
    metrics = {"task": "demand", "region": "VIC1", "mae_mw": 88.5}
    (model_dir / "metrics.json").write_text(json.dumps(metrics))

    async def exercise():
        server = mcp.StdioServerParameters(
            command=sys.executable,
            args=[
                "-m", "gridsight.cli", "serve-mcp", "--database", str(database),
                "--model-root", str(tmp_path),
            ],
        )
        async with (
            mcp.stdio_client(server) as (reader, writer),
            mcp.ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {"get_model_results", "get_live_forecast"}
            assert all(tool.annotations.readOnlyHint for tool in tools)

            results = await client.call_tool("get_model_results", {"task": "demand"})
            assert not results.isError
            assert json.loads(results.content[0].text) == metrics
            forecast = await client.call_tool("get_live_forecast", {"task": "demand"})
            assert not forecast.isError
            status = json.loads(forecast.content[0].text)
            assert status["status"] == "missing_input"
            assert status["prediction"] is None
            invalid = await client.call_tool("get_model_results", {"task": "../other"})
            assert invalid.isError

    async def bounded_test():
        await asyncio.wait_for(exercise(), timeout=15)

    asyncio.run(bounded_test())
    assert database.read_bytes() == original_db

"""agent/mcp_server.py: belge_ara MCP araci, bellek ici MCP istemcisiyle cagrilir."""
import asyncio
import json

from agent.mcp_server import build_server
from agent_fakes import ALL_INVOICES, make_tools
from mcp import Client


def _run(coro):
    return asyncio.run(coro)


def test_mcp_server_lists_belge_ara_with_schema():
    tools, _ = make_tools()

    async def main():
        async with Client(build_server(tools)) as client:
            return (await client.list_tools()).tools

    listed = _run(main())
    assert [t.name for t in listed] == ["belge_ara"]
    schema = listed[0].input_schema
    assert schema["required"] == ["sorgu"]
    assert set(schema["properties"]) == {"sorgu", "sadece_fatura", "top_k"}


def test_mcp_belge_ara_uses_same_search_as_agent():
    tools, search = make_tools()

    async def main():
        async with Client(build_server(tools)) as client:
            return await client.call_tool("belge_ara", {"sorgu": "fatura", "sadece_fatura": True})

    result = _run(main())
    assert result.is_error is False
    payload = json.loads(result.content[0].text)
    assert [b["source_doc"] for b in payload["belgeler"]] == ALL_INVOICES
    assert search.calls[0]["query"] == "fatura"


def test_mcp_belge_ara_validates_arguments():
    tools, search = make_tools()

    async def main():
        async with Client(build_server(tools)) as client:
            return await client.call_tool("belge_ara", {"sadece_fatura": True})  # sorgu eksik

    result = _run(main())
    assert result.is_error is True
    assert search.calls == []

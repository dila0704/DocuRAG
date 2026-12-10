"""
belge_ara aracini bir MCP (Model Context Protocol) sunucusu olarak acar.

MCP, bir yapay zeka istemcisinin (orn. Claude Desktop, Claude Code) disaridaki
araclari standart bir yolla kesfetmesini ve cagirmasini saglar. Bu sunucu
ajanla AYNI AgentTools.belge_ara fonksiyonunu kullanir -- arama mantigi tek
yerde kalir.

Calistirma (stdio): python scripts/mcp_server.py
Sunucu stdout'u protokol mesajlari icin kullanir; loglar stderr'e gider.
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from agent.tools import AgentTools

SERVER_INSTRUCTIONS = (
    "DocuRAG belge arsivinde (OCR'dan gecmis faturalar, sozlesmeler, dilekceler, "
    "talepler) arama yapar. Sonuclar belge bazindadir ve belgeden cikarilmis "
    "alanlari (belge_no, tarih, tutar, taraflar, konu) icerir."
)


def build_server(tools: AgentTools | None = None) -> MCPServer:
    """belge_ara aracini iceren MCP sunucusunu kurar (testlerde sahte AgentTools verilir)."""
    tools = tools or AgentTools()
    server = MCPServer("docurag", instructions=SERVER_INSTRUCTIONS)

    @server.tool(
        name="belge_ara",
        description=(
            "Belgelerde hibrit (anlamsal + anahtar kelime) arama yapar. "
            "sadece_fatura=true ise yalnizca fatura olarak siniflandirilmis belgeler doner. "
            "top_k 1-20 arasidir."
        ),
    )
    def belge_ara(sorgu: str, sadece_fatura: bool = False, top_k: int = 10) -> dict:
        return tools.belge_ara(sorgu, sadece_fatura=sadece_fatura, top_k=top_k)

    return server

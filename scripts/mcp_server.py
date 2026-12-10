"""
DocuRAG belge_ara MCP sunucusu (stdio).

    python scripts/mcp_server.py

Claude Desktop / Claude Code gibi bir MCP istemcisine eklemek icin bkz.
README -> "MCP sunucusu". Depo secimi API ile aynidir: VECTOR_DB_TYPE /
DATABASE_URL (.env) yoksa yerel FAISS indeksi kullanilir.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dotenv import load_dotenv  # noqa: E402
from agent.mcp_server import build_server  # noqa: E402


def main() -> None:
    # stdout MCP protokolune ait; loglar stderr'e.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # MCP istemcisi sunucuyu herhangi bir klasorden baslatabilir; ayarlardaki
    # goreli yollar (./data/processed/...) repo kokune gore cozulsun.
    os.chdir(REPO_DIR)
    load_dotenv(REPO_DIR / ".env")  # VECTOR_DB_TYPE / DATABASE_URL / API anahtarlari
    build_server().run()


if __name__ == "__main__":
    main()

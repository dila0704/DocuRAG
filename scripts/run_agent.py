"""
Geciken fatura ajanini komut satirindan calistirir.

    python scripts/run_agent.py
    python scripts/run_agent.py "Vadesi gecen faturalari bul" --bugun 2026-12-10 --max-adim 8

Ajan mail taslagini hazirlayinca durur ve onay ister:
  o = onayla (taslak data/processed/mail_taslaklari/ altina kaydedilir, GONDERILMEZ)
  r = reddet
  d = duzelt (bir not yazarsiniz, ajan taslagi o nota gore yeniden yazar)

Gercek LLM cagrisi yapar (.env'de gecerli ANTHROPIC_API_KEY gerekir).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import uuid
from datetime import date
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dotenv import load_dotenv  # noqa: E402
from langgraph.types import Command  # noqa: E402

from agent.graph import build_agent, initial_state, load_agent_config, run_config  # noqa: E402
from agent.tools import AgentTools  # noqa: E402

DEFAULT_SORU = "Vadesi geçmiş faturaları bul ve finans ekibine ödeme hatırlatması taslağı hazırla."
SECIM = {"o": "onayla", "r": "reddet", "d": "duzelt"}


def _ask_decision() -> dict:
    while True:
        secim = input("\nKarar? [o]nayla / [r]eddet / [d]üzelt: ").strip().lower()[:1]
        if secim in SECIM:
            karar = {"karar": SECIM[secim]}
            if secim == "d":
                karar["not"] = input("Düzeltme notu: ")
            return karar
        print("Lütfen o, r ya da d yazın.")


def _print_steps(adimlar: list[dict], start: int) -> None:
    for i, adim in enumerate(adimlar[start:], start=start + 1):
        print(f"  [{i}] {adim['arac']} {adim.get('argumanlar')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocuRAG geciken fatura ajani")
    parser.add_argument("soru", nargs="?", default=DEFAULT_SORU)
    parser.add_argument("--bugun", type=date.fromisoformat, default=None,
                        help="Karsilastirma tarihi (YYYY-MM-DD). Varsayilan: bugun.")
    parser.add_argument("--max-adim", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.chdir(REPO_DIR)  # ayarlardaki goreli yollar repo kokune gore
    load_dotenv(REPO_DIR / ".env")  # VECTOR_DB_TYPE / DATABASE_URL / API anahtarlari

    cfg = load_agent_config()
    max_adim = args.max_adim or int(cfg["max_adim"])
    tools = AgentTools(bugun=args.bugun, varsayilan_vade_gun=int(cfg["varsayilan_vade_gun"]), alici=cfg["alici"])
    agent = build_agent(tools, max_adim=max_adim, taslak_dizini=cfg["taslak_dizini"])
    config = run_config(uuid.uuid4().hex, max_adim=max_adim)

    print(f"Soru: {args.soru}\nKontrol tarihi: {tools.bugun.isoformat()} | adım sınırı: {max_adim}\n")
    result = agent.invoke(initial_state(args.soru), config)
    shown = 0
    while True:
        _print_steps(result.get("adimlar", []), shown)
        shown = len(result.get("adimlar", []))
        interrupts = result.get("__interrupt__")
        if not interrupts:
            break
        payload = interrupts[0].value
        taslak = payload["taslak"]
        print("\n" + "=" * 70)
        print(payload["mesaj"])
        print(f"Kime: {taslak['alici']}\nKonu: {taslak['konu']}\n")
        print(taslak["govde"])
        print("=" * 70)
        result = agent.invoke(Command(resume=_ask_decision()), config)

    print(f"\nSonuç ({result.get('durum')}): {result.get('sonuc')}")


if __name__ == "__main__":
    main()

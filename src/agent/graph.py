"""
Geciken fatura ajaninin LangGraph akisi.

    START -> planla --(belge_ara / tarih_kontrol)--> arac --> planla ...
                    --(mail_taslagi)--> mail --> onay (interrupt: kullanici karari)
                                                   |-- onayla  -> taslak dosyaya yazilir -> END
                                                   |-- reddet  -> END
                                                   '-- duzelt  -> mail (notla yeniden) -> onay
                    --(bitir)--> bitir -> END
                    --(adim siniri doldu)--> sinir -> END

- Planlayici: mevcut llm_factory.LLMClient.generate_structured() ile bir
  sonraki araci JSON olarak secer (saglayicidan bagimsiz; testlerde
  FakeLLMClient).
- Adim siniri: her arac calismasi (hatali olanlar dahil) bir adim sayilir;
  max_adim'e ulasilinca ajan durur. LangGraph'in recursion_limit'i ikinci
  bir emniyet olarak da verilir (bkz. run_config).
- Onay: langgraph.types.interrupt() grafigi durdurur, durum checkpointer'da
  saklanir; Command(resume={...}) ile kaldigi yerden devam eder.
- Son ozet mesaji LLM'e degil KODA yazdirilir (sayi uydurma riski yok).
"""
from __future__ import annotations

import json
import logging
import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent import dates
from agent.tools import AgentTools, save_draft
from llm_factory import LLMClient
from llm_json_utils import UNTRUSTED_CONTENT_NOTICE, wrap_untrusted

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
DEFAULT_TASLAK_DIZINI = "./data/processed/mail_taslaklari"
DEFAULT_AGENT_CONFIG: dict[str, Any] = {
    "max_adim": 8,
    "varsayilan_vade_gun": 30,
    "alici": "Finans Ekibi <finans@example.com>",
    "taslak_dizini": DEFAULT_TASLAK_DIZINI,
}

ARACLAR = ("belge_ara", "tarih_kontrol", "mail_taslagi", "bitir")
KARARLAR = ("onayla", "reddet", "duzelt")
MAX_SONUC_KARAKTER = 3000

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "arac": {"type": "string", "enum": list(ARACLAR)},
        "sorgu": {"type": ["string", "null"], "description": "belge_ara icin arama sorgusu."},
        "belgeler": {
            "type": "array", "items": {"type": "string"},
            "description": "tarih_kontrol / mail_taslagi icin source_doc adlari.",
        },
        "gerekce": {"type": "string", "description": "Bu adimi neden sectigin, tek cumle."},
    },
    "required": ["arac", "gerekce"],
}

PLAN_SYSTEM_PROMPT = """Sen sirket faturalarini takip eden bir ajansin. Her adimda ASAGIDAKI ARACLARDAN TAM OLARAK BIRINI secersin:

- belge_ara(sorgu): yuklu FATURALARDA arama yapar, belge listesi (source_doc, belge_no, tarih, tutar...) dondurur.
- tarih_kontrol(belgeler): verilen source_doc'larin vadesini bugunle KODLA karsilastirir; her biri icin durum (gecikmis / bugun_son_gun / vadesi_gelmedi / belirsiz) ve gecikme gununu dondurur.
- mail_taslagi(belgeler): tarih_kontrol'de "gecikmis" cikan faturalar icin finans ekibine hatirlatma TASLAGI hazirlar (gonderilmez, kullanici onaylar).
- bitir: yapilacak baska is yoksa (orn. gecikmis fatura yok).

KURALLAR:
- Tarih karsilastirmasini ASLA kendin yapma; her zaman tarih_kontrol aracini kullan.
- Tipik sira: belge_ara -> tarih_kontrol (bulunan TUM faturalar tek seferde) -> gecikmis varsa mail_taslagi, yoksa bitir.
- Ayni araci ayni argumanlarla tekrar cagirma.
- Yalnizca araclardan gelen source_doc adlarini kullan.
""" + UNTRUSTED_CONTENT_NOTICE


class AgentState(TypedDict, total=False):
    soru: str
    adimlar: Annotated[list[dict], operator.add]  # her dugum kendi adimini EKLER
    adim_sayisi: int
    kontroller: dict[str, dict]                     # source_doc -> tarih_kontrol sonucu
    plan: dict                                      # planlayicinin son karari
    taslak: dict | None
    taslak_belgeleri: list[str]
    duzeltme_notu: str | None
    durum: str
    sonuc: str
    kayit_yolu: str | None


def load_agent_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """settings.yaml'daki 'agent' blogunu varsayilanlarla birlestirir."""
    try:
        with open(config_path, encoding="utf-8") as f:
            raw = (yaml.safe_load(f) or {}).get("agent") or {}
    except FileNotFoundError:
        raw = {}
    return {**DEFAULT_AGENT_CONFIG, **raw}


def _as_list(value: Any) -> list[str]:
    """LLM 'belgeler' alanini bazen tek bir string olarak dondurebilir."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return []


def _history_block(adimlar: list[dict]) -> str:
    if not adimlar:
        return "(henuz adim yok)"
    parts = []
    for i, adim in enumerate(adimlar, start=1):
        sonuc = json.dumps(adim.get("sonuc"), ensure_ascii=False)
        if len(sonuc) > MAX_SONUC_KARAKTER:
            sonuc = sonuc[:MAX_SONUC_KARAKTER] + "...(kisaltildi)"
        parts.append(
            f"Adim {i}: {adim['arac']} {json.dumps(adim.get('argumanlar'), ensure_ascii=False)}\n"
            f"Sonuc: {wrap_untrusted(sonuc)}"
        )
    return "\n\n".join(parts)


def summarize(kontroller: dict[str, dict]) -> str:
    """Kontrol sonuclarinin kodla yazilmis ozeti (LLM yok)."""
    if not kontroller:
        return "Hiç fatura kontrol edilmedi."
    sayilar: dict[str, int] = {}
    for k in kontroller.values():
        sayilar[k["durum"]] = sayilar.get(k["durum"], 0) + 1
    etiket = {
        dates.DURUM_GECIKMIS: "gecikmiş",
        dates.DURUM_BUGUN: "bugün son gün",
        dates.DURUM_VADESI_GELMEDI: "vadesi gelmemiş",
        dates.DURUM_BELIRSIZ: "tarihi okunamadı",
    }
    parca = ", ".join(f"{n} {etiket.get(d, d)}" for d, n in sayilar.items())
    return f"{len(kontroller)} belge kontrol edildi: {parca}."


def build_agent(
    tools: AgentTools,
    client: LLMClient | None = None,
    max_adim: int = 8,
    taslak_dizini: str | Path = DEFAULT_TASLAK_DIZINI,
    checkpointer: Any = None,
):
    """Derlenmis (compile edilmis) LangGraph ajanini dondurur.

    client verilmezse tools.llm (get_llm_client()) kullanilir. checkpointer
    verilmezse bellek ici InMemorySaver kurulur -- interrupt/resume icin sart.
    """
    if max_adim < 1:
        raise ValueError("max_adim en az 1 olmali.")

    def llm() -> LLMClient:
        return client or tools.llm

    # -- dugumler

    def planla(state: AgentState) -> dict:
        if state.get("adim_sayisi", 0) >= max_adim:
            return {"plan": {"arac": "__sinir__"}}
        user_message = (
            f"Kullanicinin istegi: {state['soru']}\n\n"
            f"Simdiye kadarki adimlar:\n{_history_block(state.get('adimlar', []))}\n\n"
            "Siradaki araci sec."
        )
        try:
            plan = llm().generate_structured(
                system_prompt=PLAN_SYSTEM_PROMPT,
                user_message=user_message,
                schema=PLAN_SCHEMA,
                tool_name="sonraki_adim",
                tool_description="Ajanin siradaki adimini secer.",
                max_tokens=300,
                temperature=0.0,
            )
        except ValueError as exc:  # JSON hic ayristirilamadi
            plan = {"arac": "__gecersiz__", "hata": str(exc)}
        if not isinstance(plan, dict) or plan.get("arac") not in ARACLAR:
            plan = {"arac": "__gecersiz__", "ham": plan if isinstance(plan, dict) else str(plan)}
        logger.info("planla: %s", plan)
        return {"plan": plan}

    def arac(state: AgentState) -> dict:
        plan = state["plan"]
        adi = plan["arac"]
        kontroller = dict(state.get("kontroller") or {})
        if adi == "belge_ara":
            argumanlar = {"sorgu": plan.get("sorgu") or state["soru"]}
            sonuc: Any = tools.belge_ara(argumanlar["sorgu"], sadece_fatura=True)
        elif adi == "tarih_kontrol":
            belgeler = _as_list(plan.get("belgeler"))
            argumanlar = {"belgeler": belgeler}
            sonuc = tools.tarih_kontrol(belgeler)
            for k in sonuc["sonuclar"]:
                kontroller[k["source_doc"]] = k
        else:
            argumanlar = {}
            sonuc = {"hata": f"Gecersiz arac secimi: {plan}. Gecerli araclar: {', '.join(ARACLAR)}."}
        return {
            "adimlar": [{"arac": adi, "argumanlar": argumanlar, "sonuc": sonuc}],
            "adim_sayisi": state.get("adim_sayisi", 0) + 1,
            "kontroller": kontroller,
        }

    def mail(state: AgentState) -> dict:
        adim_sayisi = state.get("adim_sayisi", 0)
        if adim_sayisi >= max_adim:
            return {"taslak": None, "plan": {"arac": "__sinir__"}}

        kontroller = state.get("kontroller") or {}
        istenen = state.get("taslak_belgeleri") or _as_list(state["plan"].get("belgeler")) or list(kontroller)
        # Sadece KODUN gecikmis dedigi faturalar taslaga girer; LLM baska bir
        # belge adi verse bile elenir.
        kalemler = [
            kontroller[d] for d in dict.fromkeys(istenen)
            if d in kontroller and kontroller[d]["fatura_mi"] and kontroller[d]["durum"] == dates.DURUM_GECIKMIS
        ]
        if not kalemler:
            sonuc = {"hata": "Taslak icin tarih_kontrol'de 'gecikmis' cikmis bir fatura yok. "
                             "Once tarih_kontrol calistir ya da bitir."}
            return {
                "adimlar": [{"arac": "mail_taslagi", "argumanlar": {"belgeler": istenen}, "sonuc": sonuc}],
                "adim_sayisi": adim_sayisi + 1,
                "taslak": None,
            }

        taslak = tools.mail_taslagi(kalemler, duzeltme_notu=state.get("duzeltme_notu"))
        return {
            "adimlar": [{
                "arac": "mail_taslagi",
                "argumanlar": {"belgeler": taslak["belgeler"]},
                "sonuc": {"konu": taslak["konu"], "paragraf_kaynagi": taslak["paragraf_kaynagi"]},
            }],
            "adim_sayisi": adim_sayisi + 1,
            "taslak": taslak,
            "taslak_belgeleri": taslak["belgeler"],
            "durum": "onay_bekliyor",
        }

    def onay(state: AgentState) -> dict:
        cevap = interrupt({
            "mesaj": "Mail taslağı hazır. Gönderilmeyecek; yalnızca onaylarsanız taslak olarak kaydedilecek.",
            "taslak": state["taslak"],
            "secenekler": list(KARARLAR),
        })
        karar = cevap.get("karar") if isinstance(cevap, dict) else cevap
        if karar == "onayla":
            yol = save_draft(state["taslak"] or {}, taslak_dizini)
            return {
                "durum": "onaylandi",
                "kayit_yolu": str(yol),
                "sonuc": f"{summarize(state.get('kontroller') or {})} Taslak onaylandı ve kaydedildi "
                         f"(e-posta GÖNDERİLMEDİ): {yol}",
            }
        if karar == "reddet":
            return {"durum": "reddedildi", "sonuc": f"{summarize(state.get('kontroller') or {})} Taslak reddedildi."}
        if karar == "duzelt":
            notu = (cevap.get("not") if isinstance(cevap, dict) else None) or ""
            return {"durum": "duzeltiliyor", "duzeltme_notu": notu.strip() or None}
        return {"durum": "onay_bekliyor"}  # anlasilmayan cevap: tekrar sor

    def sinir(state: AgentState) -> dict:
        return {
            "durum": "adim_siniri",
            "sonuc": f"Adım sınırına ({max_adim}) ulaşıldı, ajan durduruldu. "
                     f"{summarize(state.get('kontroller') or {})}",
        }

    def bitir(state: AgentState) -> dict:
        return {"durum": "bitti", "sonuc": summarize(state.get("kontroller") or {})}

    # -- yonlendirme

    def plandan_sonra(state: AgentState) -> str:
        adi = state["plan"]["arac"]
        if adi == "__sinir__":
            return "sinir"
        if adi == "bitir":
            return "bitir"
        if adi == "mail_taslagi":
            return "mail"
        return "arac"

    def mailden_sonra(state: AgentState) -> str:
        if state.get("taslak"):
            return "onay"
        if state.get("plan", {}).get("arac") == "__sinir__":
            return "sinir"
        return "planla"

    def onaydan_sonra(state: AgentState) -> str:
        durum = state.get("durum")
        if durum == "duzeltiliyor":
            return "mail"
        if durum == "onay_bekliyor":
            return "onay"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("planla", planla)
    graph.add_node("arac", arac)
    graph.add_node("mail", mail)
    graph.add_node("onay", onay)
    graph.add_node("sinir", sinir)
    graph.add_node("bitir", bitir)

    graph.add_edge(START, "planla")
    graph.add_conditional_edges("planla", plandan_sonra, ["arac", "mail", "sinir", "bitir"])
    graph.add_edge("arac", "planla")
    graph.add_conditional_edges("mail", mailden_sonra, ["onay", "planla", "sinir"])
    graph.add_conditional_edges("onay", onaydan_sonra, ["mail", "onay", END])
    graph.add_edge("sinir", END)
    graph.add_edge("bitir", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def run_config(thread_id: str, max_adim: int = 8) -> dict:
    """invoke() icin config: thread_id (checkpointer anahtari) + recursion_limit.

    Her adim en fazla ~3 dugum gecisi; duzelt dongusu icin pay birakilir.
    Bu sinir bizim max_adim kontrolumuz bir sekilde atlanirsa devreye girer.
    """
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 4 * max_adim + 10}


def initial_state(soru: str) -> AgentState:
    return {"soru": soru, "adimlar": [], "adim_sayisi": 0, "kontroller": {}, "taslak": None, "durum": "calisiyor"}

"""agent/tools.py: belge_ara, tarih_kontrol, mail_taslagi (sahte depo + FakeLLMClient)."""
import json
import re
from pathlib import Path

import pytest
from agent import dates, tools as agent_tools
from agent_fakes import ALL_INVOICES, BUGUN, FakeStore, make_tools


class BoomLLM:
    model_name = "boom"

    def generate_structured(self, **kwargs):
        raise ConnectionError("LLM yok")


# -- belge_ara -----------------------------------------------------------------

def test_belge_ara_wraps_search_and_groups_by_document():
    tools, search = make_tools()
    result = tools.belge_ara("fatura", sadece_fatura=True)

    docs = [b["source_doc"] for b in result["belgeler"]]
    assert docs == ALL_INVOICES  # tekrar yok, sozlesme yok, sira korunur
    assert search.calls[0]["store"] is tools.store
    first = result["belgeler"][0]
    assert first["belge_no"] == "FTR-1" and first["tutar"] == "2.350 TL"


def test_belge_ara_without_invoice_filter_returns_all_documents():
    tools, search = make_tools()
    result = tools.belge_ara("kira", top_k=20)
    assert "sozlesme_kira.png" in [b["source_doc"] for b in result["belgeler"]]
    assert search.calls[0]["metadata_filter"] is None


@pytest.mark.parametrize("top_k, expected", [(0, 1), (500, 20), (7, 7)])
def test_belge_ara_clamps_top_k(top_k, expected):
    tools, search = make_tools()
    tools.belge_ara("x", top_k=top_k)
    assert search.calls[0]["top_k"] == expected


def test_belge_ara_rejects_empty_query_without_searching():
    tools, search = make_tools()
    assert tools.belge_ara("   ")["hata"]
    assert search.calls == []


def test_belge_ara_with_no_documents():
    tools, _ = make_tools(store=FakeStore(empty=True))
    assert tools.belge_ara("fatura") == {"belgeler": [], "not": "Henüz yüklenmiş belge yok."}


# -- tarih_kontrol -------------------------------------------------------------

def test_tarih_kontrol_computes_status_in_code():
    tools, _ = make_tools()
    result = tools.tarih_kontrol(ALL_INVOICES + ["sozlesme_kira.png"])
    by_doc = {r["source_doc"]: r for r in result["sonuclar"]}

    assert result["bugun"] == BUGUN.isoformat()
    kirtasiye = by_doc["fatura_kirtasiye.png"]
    assert (kirtasiye["vade_tarihi"], kirtasiye["gecikme_gun"], kirtasiye["durum"]) == ("2026-09-04", 97, "gecikmis")
    assert kirtasiye["satici"] == "Kirtasiye Dunyasi Ltd."
    assert kirtasiye["belge_no"] == "FTR-1"  # eski yukleme ("ESKI") degil, en guncel

    ofis = by_doc["fatura_ofis.png"]  # vade ikinci chunk'ta yaziyor
    assert ofis["vade_kaynagi"] == "faturadaki vade (30 gün)"
    assert ofis["vade_tarihi"] == "2026-09-19"
    assert ofis["satici"] == "Kaya Ofis Malzemeleri Ltd. Şti."  # Turkce yazilis korunur

    assert by_doc["fatura_yeni.png"]["durum"] == dates.DURUM_VADESI_GELMEDI
    assert by_doc["fatura_hasarli.png"]["durum"] == dates.DURUM_BELIRSIZ
    assert by_doc["sozlesme_kira.png"]["fatura_mi"] is False
    assert all(by_doc[d]["fatura_mi"] for d in ALL_INVOICES)


def test_tarih_kontrol_uses_configured_default_term():
    tools, _ = make_tools(varsayilan_vade_gun=120)
    r = tools.tarih_kontrol(["fatura_kirtasiye.png"])["sonuclar"][0]
    assert r["vade_tarihi"] == "2026-12-03"
    assert r["gecikme_gun"] == 7


def test_tarih_kontrol_reports_unknown_documents_and_dedupes():
    tools, _ = make_tools()
    result = tools.tarih_kontrol(["yok.png", "fatura_yeni.png", "fatura_yeni.png"])
    assert result["bulunamayan"] == ["yok.png"]
    assert [r["source_doc"] for r in result["sonuclar"]] == ["fatura_yeni.png"]


def test_tarih_kontrol_with_empty_store():
    tools, _ = make_tools(store=FakeStore(empty=True))
    assert tools.tarih_kontrol(["a.png"])["bulunamayan"] == ["a.png"]


# -- mail_taslagi --------------------------------------------------------------

def _overdue_items(tools):
    sonuclar = tools.tarih_kontrol(["fatura_kirtasiye.png", "fatura_ofis.png"])["sonuclar"]
    return [r for r in sonuclar if r["durum"] == "gecikmis"]


def test_mail_taslagi_numbers_come_from_code_and_llm_writes_paragraph(fake_llm_client):
    llm = fake_llm_client([json.dumps({"paragraf": "Aşağıdaki faturaların vadesi geçmiştir, kontrolünüzü rica ederim."})])
    tools, _ = make_tools(llm_client=llm)
    taslak = tools.mail_taslagi(_overdue_items(tools))

    assert taslak["gonderildi"] is False
    assert taslak["alici"] == "Finans Ekibi <finans@example.com>"
    assert taslak["konu"] == "Vadesi geçmiş 2 fatura için ödeme hatırlatması"
    assert taslak["paragraf_kaynagi"] == "llm"
    assert taslak["belgeler"] == ["fatura_kirtasiye.png", "fatura_ofis.png"]
    govde = taslak["govde"]
    assert govde.startswith("Merhaba Finans Ekibi,")
    assert "kontrolünüzü rica ederim" in govde
    assert "FTR-1 | Kirtasiye Dunyasi Ltd. | 2.350 TL | fatura tarihi 05.08.2026, vade 04.09.2026" in govde
    assert "97 gün gecikmiş" in govde
    assert "Kontrol tarihi: 10.12.2026" in govde
    # Belge metni LLM'e guvenilmez icerik olarak isaretli gider
    assert "<belge_icerigi>" in llm.calls[0]["user_message"]


@pytest.mark.parametrize("paragraf, neden", [
    ("Toplam 6.190 TL ödenmeli.", "rakam"),
    ("", "boş"),
    ("uzun " * 300, "uzun"),
])
def test_mail_taslagi_falls_back_to_template(fake_llm_client, paragraf, neden):
    tools, _ = make_tools(llm_client=fake_llm_client([json.dumps({"paragraf": paragraf})]))
    taslak = tools.mail_taslagi(_overdue_items(tools))
    assert taslak["paragraf_kaynagi"].startswith("sablon")
    assert neden in taslak["paragraf_kaynagi"]
    assert agent_tools.SABLON_PARAGRAF in taslak["govde"]
    assert "6.190" not in taslak["govde"]


def test_mail_taslagi_falls_back_when_llm_unreachable():
    tools, _ = make_tools(llm_client=BoomLLM())
    taslak = tools.mail_taslagi(_overdue_items(tools))
    assert taslak["paragraf_kaynagi"] == "sablon (LLM'e ulaşılamadı)"


def test_mail_taslagi_passes_user_correction_to_llm(fake_llm_client):
    llm = fake_llm_client([json.dumps({"paragraf": "Kısa bir hatırlatma."})])
    tools, _ = make_tools(llm_client=llm)
    tools.mail_taslagi(_overdue_items(tools), duzeltme_notu="daha resmi yaz")
    assert "daha resmi yaz" in llm.calls[0]["user_message"]


def test_mail_taslagi_requires_items():
    tools, _ = make_tools()
    with pytest.raises(ValueError):
        tools.mail_taslagi([])


def test_save_draft_marks_not_sent(tmp_path):
    taslak = {"alici": "Finans <f@example.com>", "konu": "K", "govde": "Merhaba", "belgeler": ["a.png"]}
    path = agent_tools.save_draft(taslak, tmp_path / "taslaklar")
    content = path.read_text(encoding="utf-8")
    assert content.startswith("DURUM: ONAYLANDI - GÖNDERİLMEDİ")
    assert "Konu: K" in content and "Merhaba" in content


def test_agent_package_has_no_mail_sending_code():
    """Ajan yalnizca taslak uretir: e-posta gonderebilecek hicbir kutuphane/cagri yok."""
    agent_dir = Path(agent_tools.__file__).parent
    forbidden = re.compile(r"smtplib|sendmail|send_message|email\.mime|requests\.post|httpx\.post")
    for path in agent_dir.glob("*.py"):
        assert not forbidden.search(path.read_text(encoding="utf-8")), path.name

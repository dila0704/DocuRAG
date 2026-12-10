"""agent/graph.py: LangGraph akisi -- planlayici, adim siniri, onay (interrupt/resume).

Planlayicinin ve mail paragrafinin LLM yanitlari FakeLLMClient ile sirayla verilir;
gercek LLM cagrisi yapilmaz.
"""
import json
from pathlib import Path

import pytest
from agent import graph as agent_graph
from agent_fakes import ALL_INVOICES, OVERDUE, make_tools
from langgraph.types import Command


def plan(arac, **kwargs):
    return json.dumps({"arac": arac, "gerekce": "test", **kwargs})


PARAGRAF = json.dumps({"paragraf": "Aşağıdaki faturaların vadesi geçti, bilginize."})


def make_agent(fake_llm_client, responses, tmp_path, max_adim=8):
    llm = fake_llm_client(responses)
    tools, search = make_tools(llm_client=llm)
    agent = agent_graph.build_agent(tools, max_adim=max_adim, taslak_dizini=tmp_path / "taslaklar")
    return agent, llm, search


def start(agent, thread="t1", max_adim=8, soru="Vadesi geçen faturaları bul"):
    config = agent_graph.run_config(thread, max_adim=max_adim)
    return agent.invoke(agent_graph.initial_state(soru), config), config


HAPPY_PATH = [
    plan("belge_ara", sorgu="fatura"),
    plan("tarih_kontrol", belgeler=ALL_INVOICES),
    plan("mail_taslagi", belgeler=OVERDUE),
    PARAGRAF,
]


def test_agent_pauses_for_approval_then_saves_draft_without_sending(fake_llm_client, tmp_path):
    agent, llm, search = make_agent(fake_llm_client, HAPPY_PATH, tmp_path)
    result, config = start(agent)

    # Mail taslagindan sonra graf DURDU ve onay bekliyor
    interrupt = result["__interrupt__"][0].value
    assert result["durum"] == "onay_bekliyor"
    assert interrupt["secenekler"] == ["onayla", "reddet", "duzelt"]
    assert interrupt["taslak"]["belgeler"] == OVERDUE
    assert interrupt["taslak"]["gonderildi"] is False
    assert not (tmp_path / "taslaklar").exists()  # onaydan once hicbir sey kaydedilmez
    assert [a["arac"] for a in result["adimlar"]] == ["belge_ara", "tarih_kontrol", "mail_taslagi"]
    assert search.calls[0]["metadata_filter"] is not None  # ajan sadece faturalarda arar

    result = agent.invoke(Command(resume={"karar": "onayla"}), config)

    assert result["durum"] == "onaylandi"
    saved = list((tmp_path / "taslaklar").glob("*.txt"))
    assert len(saved) == 1 and str(saved[0]) == result["kayit_yolu"]
    assert "GÖNDERİLMEDİ" in saved[0].read_text(encoding="utf-8")
    assert "GÖNDERİLMEDİ" in result["sonuc"]
    assert result["sonuc"].startswith("4 belge kontrol edildi: 2 gecikmiş, 1 vadesi gelmemiş, 1 tarihi okunamadı.")
    assert len(llm.calls) == 4


def test_planner_sees_tool_results_as_untrusted_content(fake_llm_client, tmp_path):
    agent, llm, _ = make_agent(fake_llm_client, HAPPY_PATH, tmp_path)
    start(agent)
    second_planner_call = llm.calls[1]["user_message"]
    assert "Adim 1: belge_ara" in second_planner_call
    assert "<belge_icerigi>" in second_planner_call and "FTR-1" in second_planner_call
    assert "ASLA kendin yapma" in llm.calls[0]["system_prompt"]


def test_reject_ends_without_saving(fake_llm_client, tmp_path):
    agent, _, _ = make_agent(fake_llm_client, HAPPY_PATH, tmp_path)
    _, config = start(agent)
    result = agent.invoke(Command(resume={"karar": "reddet"}), config)
    assert result["durum"] == "reddedildi"
    assert "reddedildi" in result["sonuc"]
    assert not (tmp_path / "taslaklar").exists()


def test_correction_regenerates_draft_and_asks_again(fake_llm_client, tmp_path):
    responses = HAPPY_PATH + [json.dumps({"paragraf": "Resmi bir dille: faturaların vadesi geçmiştir."})]
    agent, llm, _ = make_agent(fake_llm_client, responses, tmp_path)
    _, config = start(agent)

    result = agent.invoke(Command(resume={"karar": "duzelt", "not": "daha resmi yaz"}), config)

    interrupt = result["__interrupt__"][0].value
    assert "Resmi bir dille" in interrupt["taslak"]["govde"]
    assert "daha resmi yaz" in llm.calls[-1]["user_message"]
    assert interrupt["taslak"]["belgeler"] == OVERDUE  # ayni faturalar

    result = agent.invoke(Command(resume={"karar": "onayla"}), config)
    assert result["durum"] == "onaylandi"
    assert "Resmi bir dille" in Path(result["kayit_yolu"]).read_text(encoding="utf-8")


def test_unknown_decision_asks_again(fake_llm_client, tmp_path):
    agent, _, _ = make_agent(fake_llm_client, HAPPY_PATH, tmp_path)
    _, config = start(agent)
    result = agent.invoke(Command(resume={"karar": "gonder"}), config)
    assert result["__interrupt__"]  # yine onay bekliyor
    assert not (tmp_path / "taslaklar").exists()
    result = agent.invoke(Command(resume={"karar": "reddet"}), config)
    assert result["durum"] == "reddedildi"


def test_step_limit_stops_a_looping_planner(fake_llm_client, tmp_path):
    responses = [plan("belge_ara", sorgu="fatura")] * 10
    agent, llm, search = make_agent(fake_llm_client, responses, tmp_path, max_adim=3)
    result, _ = start(agent, max_adim=3)

    assert result["durum"] == "adim_siniri"
    assert "Adım sınırına (3)" in result["sonuc"]
    assert result["adim_sayisi"] == 3
    assert len(search.calls) == 3
    assert len(llm.calls) == 3  # sinira gelince planlayici artik cagrilmaz
    assert "__interrupt__" not in result


def test_invalid_tool_choice_counts_as_step_and_is_reported(fake_llm_client, tmp_path):
    responses = [json.dumps({"arac": "mail_gonder", "gerekce": "x"}), plan("bitir")]
    agent, llm, _ = make_agent(fake_llm_client, responses, tmp_path)
    result, _ = start(agent)
    assert result["adimlar"][0]["arac"] == "__gecersiz__"
    assert "Gecersiz arac" in result["adimlar"][0]["sonuc"]["hata"]
    assert result["adim_sayisi"] == 1
    assert result["durum"] == "bitti"
    assert "Gecersiz arac" in llm.calls[1]["user_message"]  # planlayici hatayi gorur


def test_unparseable_planner_output_is_handled(fake_llm_client, tmp_path):
    responses = ["bu json degil", "hala degil", plan("bitir")]
    agent, _, _ = make_agent(fake_llm_client, responses, tmp_path)
    result, _ = start(agent)
    assert result["adimlar"][0]["arac"] == "__gecersiz__"
    assert result["durum"] == "bitti"


def test_mail_before_date_check_is_refused(fake_llm_client, tmp_path):
    responses = [plan("mail_taslagi", belgeler=OVERDUE), plan("bitir")]
    agent, _, _ = make_agent(fake_llm_client, responses, tmp_path)
    result, _ = start(agent)
    assert "gecikmis" in result["adimlar"][0]["sonuc"]["hata"]
    assert result["durum"] == "bitti"
    assert "__interrupt__" not in result


def test_draft_only_contains_invoices_code_marked_overdue(fake_llm_client, tmp_path):
    # LLM vadesi gelmemis faturayi, sozlesmeyi ve olmayan bir belgeyi de eklemeye calisiyor
    responses = [
        plan("tarih_kontrol", belgeler=ALL_INVOICES + ["sozlesme_kira.png"]),
        plan("mail_taslagi", belgeler=["fatura_yeni.png", "sozlesme_kira.png", "uydurma.png", "fatura_ofis.png"]),
        PARAGRAF,
    ]
    agent, _, _ = make_agent(fake_llm_client, responses, tmp_path)
    result, _ = start(agent)
    assert result["__interrupt__"][0].value["taslak"]["belgeler"] == ["fatura_ofis.png"]


def test_no_overdue_invoices_finishes_with_code_summary(fake_llm_client, tmp_path):
    responses = [plan("tarih_kontrol", belgeler=["fatura_yeni.png"]), plan("bitir")]
    agent, _, _ = make_agent(fake_llm_client, responses, tmp_path)
    result, _ = start(agent)
    assert result["durum"] == "bitti"
    assert result["sonuc"] == "1 belge kontrol edildi: 1 vadesi gelmemiş."


def test_string_document_argument_is_accepted(fake_llm_client, tmp_path):
    responses = [plan("tarih_kontrol", belgeler="fatura_yeni.png"), plan("bitir")]
    agent, _, _ = make_agent(fake_llm_client, responses, tmp_path)
    result, _ = start(agent)
    assert result["adimlar"][0]["argumanlar"] == {"belgeler": ["fatura_yeni.png"]}


def test_step_limit_also_applies_to_correction_loop(fake_llm_client, tmp_path):
    responses = [plan("tarih_kontrol", belgeler=OVERDUE), plan("mail_taslagi", belgeler=OVERDUE), PARAGRAF]
    agent, llm, _ = make_agent(fake_llm_client, responses, tmp_path, max_adim=2)
    _, config = start(agent, max_adim=2)
    result = agent.invoke(Command(resume={"karar": "duzelt", "not": "x"}), config)
    assert result["durum"] == "adim_siniri"
    assert len(llm.calls) == 3  # duzeltme icin yeni LLM cagrisi yapilmadi


def test_threads_are_isolated(fake_llm_client, tmp_path):
    agent, _, _ = make_agent(fake_llm_client, HAPPY_PATH + HAPPY_PATH, tmp_path)
    _, config_a = start(agent, thread="a")
    _, config_b = start(agent, thread="b")
    assert agent.invoke(Command(resume={"karar": "reddet"}), config_a)["durum"] == "reddedildi"
    assert agent.invoke(Command(resume={"karar": "onayla"}), config_b)["durum"] == "onaylandi"


def test_run_config_and_validation():
    assert agent_graph.run_config("x", max_adim=8) == {"configurable": {"thread_id": "x"}, "recursion_limit": 42}
    tools, _ = make_tools()
    with pytest.raises(ValueError):
        agent_graph.build_agent(tools, max_adim=0)


def test_load_agent_config_defaults_and_override(tmp_path):
    assert agent_graph.load_agent_config(tmp_path / "yok.yaml") == agent_graph.DEFAULT_AGENT_CONFIG
    cfg_path = tmp_path / "s.yaml"
    cfg_path.write_text("agent:\n  varsayilan_vade_gun: 45\n", encoding="utf-8")
    cfg = agent_graph.load_agent_config(cfg_path)
    assert cfg["varsayilan_vade_gun"] == 45 and cfg["max_adim"] == 8


def test_repo_settings_define_agent_block():
    cfg = agent_graph.load_agent_config()
    assert cfg["varsayilan_vade_gun"] == 30
    assert cfg["alici"].startswith("Finans Ekibi")

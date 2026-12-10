"""agent/dates.py: vade ve gecikme hesabi (saf kod, LLM yok)."""
from datetime import date

import pytest
from agent import dates

BUGUN = date(2026, 12, 10)


@pytest.mark.parametrize("value, expected", [
    ("20.08.2026", date(2026, 8, 20)),
    (" 5.8.2026 ", date(2026, 8, 5)),
    ("20/08/2026", date(2026, 8, 20)),
    ("20-08-2026", date(2026, 8, 20)),
    ("2026-08-20", date(2026, 8, 20)),
    ("29.02.2028", date(2028, 2, 29)),   # artik yil
])
def test_parse_date_valid_formats(value, expected):
    assert dates.parse_date(value) == expected


@pytest.mark.parametrize("value", [
    None, "", "2026/0.../..", "31.02.2026", "29.02.2027", "13.13.2026", "20.08.26", "Tarih: 20.08.2026",
])
def test_parse_date_rejects_invalid_or_partial(value):
    assert dates.parse_date(value) is None


def test_normalize_maps_turkish_letters_and_keeps_length():
    text = "Son Ödeme Tarihi: İŞÇĞÜı"
    assert dates.normalize(text) == "son odeme tarihi: iscgui"
    assert len(dates.normalize(text)) == len(text)


def test_find_invoice_date_ignores_due_date_label():
    text = "Son Odeme Tarihi: 30.09.2026\nTarih: 20.08.2026"
    assert dates.find_invoice_date(text) == date(2026, 8, 20)
    assert dates.find_invoice_date("Fatura Tarihi: 01.07.2026") == date(2026, 7, 1)
    assert dates.find_invoice_date("Tarih yok") is None


@pytest.mark.parametrize("text, expected", [
    ("Son Ödeme Tarihi: 30.09.2026", date(2026, 9, 30)),
    ("SON ODEME: 2026-09-30", date(2026, 9, 30)),
    ("Vade Tarihi - 30/09/2026", date(2026, 9, 30)),
    ("Odeme Vadesi: 30 gun", None),
])
def test_find_due_date(text, expected):
    assert dates.find_due_date(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Odeme Vadesi: 30 gun", 30),
    ("Ödeme vadesi: 45 gün", 45),
    ("Vade: 0 gün", 0),
    ("Vade: 9999 gün", None),   # buyuk ihtimalle OCR hatasi
    ("Toplam: 30 TL", None),
])
def test_find_term_days(text, expected):
    assert dates.find_term_days(text) == expected


def test_check_due_uses_explicit_due_date_first():
    text = "Tarih: 20.08.2026\nOdeme Vadesi: 30 gun\nSon Odeme Tarihi: 01.12.2026"
    r = dates.check_due(text, BUGUN)
    assert r.vade_tarihi == "2026-12-01"
    assert r.vade_kaynagi == "faturadaki son ödeme tarihi"
    assert r.gecikme_gun == 9
    assert r.durum == dates.DURUM_GECIKMIS


def test_check_due_uses_term_days_from_text():
    r = dates.check_due("Tarih: 20.08.2026\nOdeme Vadesi: 45 gun", BUGUN)
    assert r.fatura_tarihi == "2026-08-20"
    assert r.vade_tarihi == "2026-10-04"
    assert r.vade_kaynagi == "faturadaki vade (45 gün)"
    assert r.gecikme_gun == (BUGUN - date(2026, 10, 4)).days


def test_check_due_falls_back_to_default_term():
    r = dates.check_due("Tarih: 05.08.2026", BUGUN, varsayilan_vade_gun=30)
    assert r.vade_tarihi == "2026-09-04"
    assert r.vade_kaynagi.startswith("varsayılan vade (30 gün")
    assert r.gecikme_gun == 97
    assert r.durum == dates.DURUM_GECIKMIS


def test_check_due_default_term_is_configurable():
    r = dates.check_due("Tarih: 05.08.2026", BUGUN, varsayilan_vade_gun=200)
    assert r.durum == dates.DURUM_VADESI_GELMEDI
    assert r.gecikme_gun < 0


def test_check_due_today_is_last_day():
    r = dates.check_due("Tarih: 10.11.2026", BUGUN, varsayilan_vade_gun=30)
    assert r.vade_tarihi == "2026-12-10"
    assert r.gecikme_gun == 0
    assert r.durum == dates.DURUM_BUGUN


def test_check_due_one_day_late_crosses_year_boundary():
    r = dates.check_due("Tarih: 01.12.2026", date(2027, 1, 1), varsayilan_vade_gun=30)
    assert r.vade_tarihi == "2026-12-31"
    assert r.gecikme_gun == 1


def test_check_due_uses_field_when_text_has_no_date():
    r = dates.check_due("FATURA\nToplam: 100 TL", BUGUN, fatura_tarihi_alani="05.08.2026")
    assert r.fatura_tarihi == "2026-08-05"
    assert r.durum == dates.DURUM_GECIKMIS


def test_check_due_unreadable_date_is_unknown_not_guessed():
    r = dates.check_due("Tarih: 2026/0.../..", BUGUN, fatura_tarihi_alani="2026/0.../..")
    assert r.durum == dates.DURUM_BELIRSIZ
    assert r.vade_tarihi is None and r.gecikme_gun is None


def test_check_due_explicit_due_date_works_without_invoice_date():
    r = dates.check_due("Son odeme tarihi: 01.12.2026", BUGUN)
    assert r.fatura_tarihi is None
    assert r.gecikme_gun == 9


def test_format_tr():
    assert dates.format_tr("2026-09-04") == "04.09.2026"
    assert dates.format_tr(None) == "-"

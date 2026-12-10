"""
Fatura tarihi / vade / gecikme hesabi.

Bu modul BILEREK LLM kullanmaz: "bu fatura gecikmis mi?" sorusunun cevabi
bir dil modelinin tahminine degil, test edilebilir, her seferinde ayni
sonucu veren koda dayanir. LLM sadece hangi araci cagiracagina karar verir;
tarih karsilastirmasi burada yapilir.

Vade sirasi (ilk bulunan kullanilir):
  1. Metinde acik bir son odeme / vade TARIHI ("Son Odeme Tarihi: 20.09.2026")
  2. Metinde gun cinsinden vade ("Odeme Vadesi: 30 gun") -> fatura tarihi + N gun
  3. Hicbiri yoksa varsayilan vade (ayar: agent.varsayilan_vade_gun, 30 gun)

Okunamayan tarih ASLA tahmin edilmez: durum "belirsiz" olur.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta

DURUM_GECIKMIS = "gecikmis"
DURUM_BUGUN = "bugun_son_gun"
DURUM_VADESI_GELMEDI = "vadesi_gelmedi"
DURUM_BELIRSIZ = "belirsiz"

MAX_VADE_GUN = 365

# OCR ciktisi bazen Turkce karakterli ("Ödeme"), bazen ASCII ("Odeme")
# geliyor; aramadan once ikisini de ayni bicime indiriyoruz.
_TR_ASCII = str.maketrans("ıİöÖüÜşŞğĞçÇ", "iIoOuUsSgGcC")

_DATE = r"(\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{4}-\d{1,2}-\d{1,2})"
_DUE_DATE_RE = re.compile(r"(?:son odeme tarihi|son odeme|vade tarihi)\s*[:\-]?\s*" + _DATE)
_TERM_DAYS_RE = re.compile(r"(?:odeme vadesi|vade)\s*[:\-]?\s*(\d{1,4})\s*gun")
_INVOICE_DATE_RE = re.compile(r"(?:fatura tarihi|\btarih)\s*:\s*" + _DATE)


def normalize(text: str) -> str:
    """Turkce harfleri ASCII'ye cevirip kucuk harfe indirir."""
    return text.translate(_TR_ASCII).lower()


def parse_date(value: str | None) -> date | None:
    """'20.08.2026', '20/08/2026', '20-08-2026' veya '2026-08-20' bicimindeki
    tarihi okur. Bicim tutmuyorsa ya da tarih gecersizse (31.02.2026) None."""
    if not value:
        return None
    value = value.strip()
    try:
        m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", value)
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        m = re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", value)
        if m:
            return date(int(m[3]), int(m[2]), int(m[1]))
    except ValueError:
        return None
    return None


def find_invoice_date(text: str) -> date | None:
    """Metinde 'Tarih: ...' / 'Fatura Tarihi: ...' satirini arar."""
    m = _INVOICE_DATE_RE.search(normalize(text))
    return parse_date(m[1]) if m else None


def find_due_date(text: str) -> date | None:
    """Metinde acik bir son odeme / vade tarihi arar."""
    m = _DUE_DATE_RE.search(normalize(text))
    return parse_date(m[1]) if m else None


def find_term_days(text: str) -> int | None:
    """Metinde 'Odeme Vadesi: 30 gun' gibi gun cinsinden vade arar.
    0..MAX_VADE_GUN disindaki degerler (buyuk ihtimalle OCR hatasi) yok sayilir."""
    m = _TERM_DAYS_RE.search(normalize(text))
    if not m:
        return None
    days = int(m[1])
    return days if 0 <= days <= MAX_VADE_GUN else None


@dataclass(frozen=True)
class VadeSonucu:
    fatura_tarihi: str | None   # ISO (YYYY-MM-DD) ya da None
    vade_tarihi: str | None
    vade_kaynagi: str           # vadenin nereden geldigi, insan-okunur
    gecikme_gun: int | None     # pozitif: gecikmis gun sayisi
    durum: str                  # DURUM_* sabitlerinden biri

    def as_dict(self) -> dict:
        return asdict(self)


def check_due(
    text: str,
    bugun: date,
    varsayilan_vade_gun: int = 30,
    fatura_tarihi_alani: str | None = None,
) -> VadeSonucu:
    """Bir faturanin vadesini bulur ve bugunle karsilastirir.

    Args:
        text: faturanin tam metni (OCR).
        bugun: karsilastirma tarihi (testlerde sabit verilir).
        varsayilan_vade_gun: metinde vade yoksa kullanilacak gun sayisi.
        fatura_tarihi_alani: alan cikariminin buldugu 'tarih' -- metinde
            'Tarih:' satiri okunamazsa yedek olarak kullanilir.
    """
    fatura_tarihi = find_invoice_date(text) or parse_date(fatura_tarihi_alani)

    vade = find_due_date(text)
    if vade is not None:
        kaynak = "faturadaki son ödeme tarihi"
    else:
        gun = find_term_days(text)
        if gun is not None:
            kaynak = f"faturadaki vade ({gun} gün)"
        else:
            gun = varsayilan_vade_gun
            kaynak = f"varsayılan vade ({gun} gün, faturada vade yok)"
        vade = fatura_tarihi + timedelta(days=gun) if fatura_tarihi else None

    if vade is None:
        return VadeSonucu(
            fatura_tarihi=None, vade_tarihi=None,
            vade_kaynagi="fatura tarihi okunamadı", gecikme_gun=None, durum=DURUM_BELIRSIZ,
        )

    gecikme = (bugun - vade).days
    if gecikme > 0:
        durum = DURUM_GECIKMIS
    elif gecikme == 0:
        durum = DURUM_BUGUN
    else:
        durum = DURUM_VADESI_GELMEDI

    return VadeSonucu(
        fatura_tarihi=fatura_tarihi.isoformat() if fatura_tarihi else None,
        vade_tarihi=vade.isoformat(),
        vade_kaynagi=kaynak,
        gecikme_gun=gecikme,
        durum=durum,
    )


def format_tr(iso: str | None) -> str:
    """'2026-09-19' -> '19.09.2026' (mail metni icin)."""
    d = parse_date(iso)
    return d.strftime("%d.%m.%Y") if d else "-"

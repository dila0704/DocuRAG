"""
Ajanin araclari: belge_ara, tarih_kontrol, mail_taslagi.

- belge_ara     : mevcut pipeline.search_documents()'i SARAR (arama mantigi
                  degismez), sonuclari belge bazinda toplar.
- tarih_kontrol : vade/gecikme hesabini agent/dates.py'ye (saf kod) yaptirir.
                  Tarihleri LLM'in verdigi argumanlardan degil, depodaki
                  belgenin kendi metninden okur -- LLM bir tarih "uyduramaz".
- mail_taslagi  : konu, tutar, tarih ve gecikme gunlerini KOD yazar; LLM
                  sadece kisa bir aciklama paragrafi yazar. Paragrafta rakam
                  varsa (uydurma sayi riski) ya da LLM'e ulasilamazsa hazir
                  sablon paragraf kullanilir.

Hicbir arac e-posta GONDERMEZ; mail_taslagi sadece metin uretir,
save_draft() onaylanan taslagi dosyaya yazar.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import doc_store
from agent import dates
from llm_factory import LLMClient, get_llm_client
from llm_json_utils import UNTRUSTED_CONTENT_NOTICE, wrap_untrusted

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

FATURA_SINIFI = "fatura"
DEFAULT_ALICI = "Finans Ekibi <finans@example.com>"
MAX_PARAGRAF_UZUNLUGU = 800

SABLON_PARAGRAF = (
    "Aşağıda listelenen faturaların ödeme vadesi geçmiş görünüyor. "
    "Ödemelerin planlanmasını, ödeme yapılmış olanlar varsa kayıtların "
    "güncellenmesini rica ederim."
)

MAIL_SCHEMA = {
    "type": "object",
    "properties": {
        "paragraf": {
            "type": "string",
            "description": "Finans ekibine yazilan 2-4 cumlelik kisa aciklama. Hic rakam icermez.",
        },
    },
    "required": ["paragraf"],
}

MAIL_SYSTEM_PROMPT = """Sen bir sirketin ic yazismalarini hazirlayan asistansin. Sirketimizin ALICI oldugu (yani bizim odememiz gereken) bazi faturalarin vadesi gecmis. Finans ekibine gonderilecek bir hatirlatma e-postasinin GIRIS PARAGRAFINI yazacaksin.

KURALLAR:
- Turkce, kibar ve kisa yaz: 2-4 cumle.
- Paragrafta HICBIR RAKAM kullanma (tutar, tarih, gun sayisi, fatura numarasi yazma). Bu ayrintilar paragrafin altinda ayri bir liste olarak eklenecek.
- Hitap ("Merhaba ...") ve imza yazma; onlar otomatik eklenecek.
- Listede olmayan bir bilgiyi UYDURMA.
- Faturalarin odenip odenmedigini bilmiyoruz; odenmis olanlar varsa kayitlarin guncellenmesini iste.
""" + UNTRUSTED_CONTENT_NOTICE


def _is_invoice(chunk: dict) -> bool:
    return FATURA_SINIFI in (chunk.get("siniflar") or [])


def _labeled_value(text: str, label: str) -> str | None:
    """Metinde 'Etiket: deger' satirini bulup degeri ORIJINAL yaziliyla dondurur."""
    norm = dates.normalize(text)
    m = re.search(rf"\b{label}\s*:\s*(.+)", norm)
    if not m:
        return None
    # normalize() karakter sayisini koruyor (1'e 1 donusum); yine de emin degilsek
    # normalize edilmis degeri kullan.
    raw = text[m.start(1):m.end(1)] if len(norm) == len(text) else m[1]
    return raw.strip() or None


class AgentTools:
    """Araclarin bagimliliklarini (depo, arama fonksiyonu, LLM, bugunun tarihi)
    tek yerde toplar -- testlerde hepsi sahtesiyle degistirilebilir."""

    def __init__(
        self,
        store: doc_store.DocumentStore | None = None,
        search_fn: Callable[..., list[dict]] | None = None,
        llm_client: LLMClient | None = None,
        bugun: date | None = None,
        varsayilan_vade_gun: int = 30,
        alici: str = DEFAULT_ALICI,
    ):
        self._store = store
        self._search_fn = search_fn
        self._llm_client = llm_client
        self.bugun = bugun or date.today()
        self.varsayilan_vade_gun = varsayilan_vade_gun
        self.alici = alici

    # -- bagimliliklar (gecikmeli kurulum: agir modeller sadece gerekince yuklenir)

    @property
    def store(self) -> doc_store.DocumentStore:
        if self._store is None:
            self._store = doc_store.get_document_store()
        return self._store

    def _search(self, *args: Any, **kwargs: Any) -> list[dict]:
        if self._search_fn is None:
            import pipeline  # embedder/reranker modellerini yukler; sadece gerekince

            self._search_fn = pipeline.search_documents
        return self._search_fn(*args, **kwargs)

    @property
    def llm(self) -> LLMClient:
        if self._llm_client is None:
            self._llm_client = get_llm_client()
        return self._llm_client

    # -- belge_ara

    def belge_ara(self, sorgu: str, sadece_fatura: bool = False, top_k: int = 10) -> dict:
        """Belgelerde hibrit arama yapar, sonuclari belge bazinda dondurur."""
        sorgu = (sorgu or "").strip()
        if not sorgu:
            return {"hata": "sorgu bos olamaz.", "belgeler": []}
        top_k = max(1, min(int(top_k), 20))

        try:
            results = self._search(
                sorgu, top_k=top_k, store=self.store,
                metadata_filter=_is_invoice if sadece_fatura else None,
            )
        except FileNotFoundError:
            return {"belgeler": [], "not": "Henüz yüklenmiş belge yok."}

        belgeler: dict[str, dict] = {}
        for chunk in results:
            source_doc = chunk.get("source_doc")
            if not source_doc or source_doc in belgeler:
                continue
            alanlar = chunk.get("alanlar") or {}
            belgeler[source_doc] = {
                "source_doc": source_doc,
                "siniflar": chunk.get("siniflar") or [],
                "belge_no": alanlar.get("belge_no"),
                "tarih": alanlar.get("tarih"),
                "tutar": alanlar.get("tutar"),
                "taraflar": alanlar.get("taraflar") or [],
                "konu": alanlar.get("konu"),
            }
        logger.info("belge_ara: sorgu=%r sadece_fatura=%s -> %d belge", sorgu, sadece_fatura, len(belgeler))
        return {"belgeler": list(belgeler.values())}

    # -- tarih_kontrol

    def _load_document(self, source_doc: str) -> tuple[str, dict] | None:
        """Belgenin en guncel yuklemesine ait tum chunk'larin metnini birlestirir."""
        try:
            _, metadata = self.store.load()
        except FileNotFoundError:
            return None
        chunks = [m for m in metadata.values() if m.get("source_doc") == source_doc]
        if not chunks:
            return None
        latest = max(c.get("ingested_at", "") for c in chunks)
        chunks = sorted(
            (c for c in chunks if c.get("ingested_at", "") == latest),
            key=lambda c: c.get("chunk_id", 0),
        )
        text = "\n".join(c.get("text", "") for c in chunks)
        return text, chunks[0]

    def tarih_kontrol(self, belgeler: list[str]) -> dict:
        """Verilen belgelerin vadesini bugunle karsilastirir (kodla, LLM'siz)."""
        sonuclar: list[dict] = []
        bulunamayan: list[str] = []
        for source_doc in dict.fromkeys(belgeler or []):  # sirayi koruyarak tekrarlari at
            loaded = self._load_document(source_doc)
            if loaded is None:
                bulunamayan.append(source_doc)
                continue
            text, meta = loaded
            alanlar = meta.get("alanlar") or {}
            vade = dates.check_due(
                text, bugun=self.bugun, varsayilan_vade_gun=self.varsayilan_vade_gun,
                fatura_tarihi_alani=alanlar.get("tarih"),
            )
            sonuclar.append({
                "source_doc": source_doc,
                "fatura_mi": _is_invoice(meta),
                "belge_no": alanlar.get("belge_no"),
                "satici": _labeled_value(text, "satici"),
                "tutar": alanlar.get("tutar"),
                **vade.as_dict(),
            })
        logger.info(
            "tarih_kontrol: bugun=%s %d belge kontrol edildi, %d bulunamadi",
            self.bugun.isoformat(), len(sonuclar), len(bulunamayan),
        )
        return {"bugun": self.bugun.isoformat(), "sonuclar": sonuclar, "bulunamayan": bulunamayan}

    # -- mail_taslagi

    def _paragraph(self, kalemler: list[dict], duzeltme_notu: str | None) -> tuple[str, str]:
        """(paragraf, kaynak) dondurur; kaynak 'llm' ya da 'sablon (<neden>)'."""
        ozet = "\n".join(
            f"- {k.get('satici') or 'satıcı bilinmiyor'}: {k.get('belge_no') or 'numarasız fatura'}"
            for k in kalemler
        )
        user_message = "Vadesi gecmis faturalar:\n" + wrap_untrusted(ozet)
        if duzeltme_notu:
            user_message += f"\n\nKullanicinin duzeltme istegi (bunu uygula, kurallari bozmadan): {duzeltme_notu}"
        try:
            result = self.llm.generate_structured(
                system_prompt=MAIL_SYSTEM_PROMPT,
                user_message=user_message,
                schema=MAIL_SCHEMA,
                tool_name="mail_paragrafi",
                tool_description="Hatirlatma e-postasinin giris paragrafini dondurur.",
                max_tokens=400,
                temperature=0.2,
            )
        except Exception:
            logger.exception("mail_taslagi: LLM cagrisi basarisiz, sablon paragraf kullaniliyor.")
            return SABLON_PARAGRAF, "sablon (LLM'e ulaşılamadı)"

        paragraf = result.get("paragraf") if isinstance(result, dict) else None
        if not isinstance(paragraf, str) or not paragraf.strip():
            return SABLON_PARAGRAF, "sablon (LLM boş paragraf döndürdü)"
        paragraf = paragraf.strip()
        if re.search(r"\d", paragraf):
            # Rakamlar listeyi kod yaziyor; paragraftaki bir rakam dogrulanamaz.
            logger.warning("mail_taslagi: LLM paragrafinda rakam var, sablona donuldu: %r", paragraf)
            return SABLON_PARAGRAF, "sablon (LLM paragrafında doğrulanamayan rakam vardı)"
        if len(paragraf) > MAX_PARAGRAF_UZUNLUGU:
            return SABLON_PARAGRAF, "sablon (LLM paragrafı çok uzundu)"
        return paragraf, "llm"

    def mail_taslagi(self, kalemler: list[dict], duzeltme_notu: str | None = None) -> dict:
        """tarih_kontrol sonuclarindan (sadece gecikmis faturalar) finans ekibine
        bir hatirlatma taslagi hazirlar. GONDERMEZ."""
        if not kalemler:
            raise ValueError("Taslak için en az bir gecikmiş fatura gerekir.")

        satirlar = []
        for k in kalemler:
            satirlar.append(
                f"• {k.get('belge_no') or k['source_doc']} | {k.get('satici') or 'satıcı bilinmiyor'} | "
                f"{k.get('tutar') or 'tutar okunamadı'} | fatura tarihi {dates.format_tr(k.get('fatura_tarihi'))}, "
                f"vade {dates.format_tr(k.get('vade_tarihi'))} – {k.get('vade_kaynagi')} | "
                f"{k.get('gecikme_gun')} gün gecikmiş"
            )
        paragraf, paragraf_kaynagi = self._paragraph(kalemler, duzeltme_notu)
        alici_adi = self.alici.split("<")[0].strip() or "Finans Ekibi"
        govde = (
            f"Merhaba {alici_adi},\n\n{paragraf}\n\n"
            + "\n".join(satirlar)
            + f"\n\n(Kontrol tarihi: {self.bugun.strftime('%d.%m.%Y')})\n\n"
            "Saygılarımla,\nDocuRAG Fatura Asistanı"
        )
        return {
            "alici": self.alici,
            "konu": f"Vadesi geçmiş {len(kalemler)} fatura için ödeme hatırlatması",
            "govde": govde,
            "belgeler": [k["source_doc"] for k in kalemler],
            "paragraf_kaynagi": paragraf_kaynagi,
            "gonderildi": False,
        }


def save_draft(taslak: dict, directory: str | Path) -> Path:
    """Onaylanan taslagi dosyaya yazar. E-posta GONDERILMEZ -- dosyanin ilk
    satiri bunu acikca soyler."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"taslak_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.txt"
    path.write_text(
        "DURUM: ONAYLANDI - GÖNDERİLMEDİ (yalnızca taslak)\n"
        f"Kime: {taslak['alici']}\nKonu: {taslak['konu']}\n"
        f"Belgeler: {json.dumps(taslak['belgeler'], ensure_ascii=False)}\n\n"
        f"{taslak['govde']}\n",
        encoding="utf-8",
    )
    return path

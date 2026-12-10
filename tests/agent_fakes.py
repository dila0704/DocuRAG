"""Ajan testlerinin ortak sahte depo/arama verisi (gercek model/LLM/DB yok)."""
from __future__ import annotations

from datetime import date

from agent.tools import AgentTools

BUGUN = date(2026, 12, 10)


def _chunk(cid, source_doc, text, siniflar, alanlar, ingested_at="2026-09-01T10:00:00+00:00", chunk_id=0):
    return {
        "id": cid, "chunk_id": chunk_id, "text": text, "source_doc": source_doc,
        "siniflar": siniflar, "alanlar": alanlar, "ingested_at": ingested_at,
    }


def make_metadata() -> dict[int, dict]:
    chunks = [
        # Vade yok -> varsayilan 30 gun -> 04.09.2026 -> 97 gun gecikmis
        _chunk(1, "fatura_kirtasiye.png",
               "FATURA\nFatura No: FTR-1\nTarih: 05.08.2026\nSatici: Kirtasiye Dunyasi Ltd.\nToplam Tutar: 2.350 TL",
               ["fatura"], {"tarih": "05.08.2026", "tutar": "2.350 TL", "belge_no": "FTR-1", "taraflar": []}),
        # Metinde "Odeme Vadesi: 30 gun" -> 19.09.2026; iki chunk'a bolunmus
        _chunk(2, "fatura_ofis.png",
               "FATURA\nFatura No: FTR-2\nTarih: 20.08.2026\nSatıcı: Kaya Ofis Malzemeleri Ltd. Şti.",
               ["fatura"], {"tarih": "20.08.2026", "tutar": "3.840,00 TL", "belge_no": "FTR-2", "taraflar": []}),
        _chunk(3, "fatura_ofis.png", "Genel Toplam: 3.840,00 TL\nOdeme Vadesi: 30 gun",
               ["fatura"], {"tarih": "20.08.2026", "tutar": "3.840,00 TL", "belge_no": "FTR-2", "taraflar": []},
               chunk_id=1),
        # Yeni fatura -> vadesi gelmedi
        _chunk(4, "fatura_yeni.png", "FATURA\nFatura No: FTR-3\nTarih: 01.12.2026\nSatici: Yeni Tedarik A.S.",
               ["fatura"], {"tarih": "01.12.2026", "tutar": "500 TL", "belge_no": "FTR-3", "taraflar": []}),
        # Tarihi okunamayan fatura -> belirsiz
        _chunk(5, "fatura_hasarli.png", "FATURA\nTarih: 2026/0.../..",
               ["fatura"], {"tarih": "2026/0.../..", "tutar": None, "belge_no": None, "taraflar": []}),
        # Fatura olmayan, eski tarihli belge -> taslaga girmemeli
        _chunk(6, "sozlesme_kira.png", "KIRA SOZLESMESI\nTarih: 15.07.2026\nAylik kira: 45.000 TL",
               ["sozlesme"], {"tarih": "15.07.2026", "tutar": "45.000 TL", "belge_no": None, "taraflar": []}),
        # Ayni belgenin ESKI yuklemesi: tarih_kontrol en guncel yuklemeyi kullanmali
        _chunk(7, "fatura_kirtasiye.png", "ESKI METIN\nTarih: 01.01.2020",
               ["fatura"], {"tarih": "01.01.2020", "tutar": "1 TL", "belge_no": "ESKI", "taraflar": []},
               ingested_at="2026-01-01T00:00:00+00:00"),
    ]
    return {c["id"]: c for c in chunks}


OVERDUE = ["fatura_kirtasiye.png", "fatura_ofis.png"]
ALL_INVOICES = ["fatura_kirtasiye.png", "fatura_ofis.png", "fatura_yeni.png", "fatura_hasarli.png"]


class FakeStore:
    backend = "fake"

    def __init__(self, metadata=None, empty=False):
        self.metadata = make_metadata() if metadata is None else metadata
        self.empty = empty

    def load(self):
        if self.empty:
            raise FileNotFoundError("bos")
        return None, self.metadata


class FakeSearch:
    """pipeline.search_documents yerine: skor sirasi = metadata sirasi."""

    def __init__(self, store: FakeStore):
        self.store = store
        self.calls: list[dict] = []

    def __call__(self, query, top_k=5, metadata_filter=None, store=None, **kwargs):
        self.calls.append({"query": query, "top_k": top_k, "metadata_filter": metadata_filter, "store": store})
        if self.store.empty:
            raise FileNotFoundError("bos")
        chunks = [c for c in self.store.metadata.values() if metadata_filter is None or metadata_filter(c)]
        return [{"score": 1.0 / (i + 1), **c} for i, c in enumerate(chunks[:top_k])]


def make_tools(llm_client=None, store=None, **kwargs) -> tuple[AgentTools, FakeSearch]:
    store = store or FakeStore()
    search = FakeSearch(store)
    tools = AgentTools(store=store, search_fn=search, llm_client=llm_client, bugun=BUGUN, **kwargs)
    return tools, search

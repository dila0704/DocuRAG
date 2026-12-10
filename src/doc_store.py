"""
Vektor + belge bilgisi deposu icin ortak arayuz (Asama 1: Deployment).

DocuRAG'in arama zinciri (retrieval.hybrid_search -> BM25 + RRF -> rerank
-> answer._enforce_grounding) bir "index" nesnesi ve bir id->metadata
sozlugu ile calisiyor. Bu modul, o ikiliyi NEREDEN geldigini soyutlar:

    FaissDocumentStore    -> mevcut davranis: .faiss + .meta.json dosyalari
                             (src/vector_store.py fonksiyonlari aynen kullanilir)
    PgVectorDocumentStore -> PostgreSQL + pgvector (src/pg_store.py)

Hangisinin kullanilacagi config/settings.yaml -> vector_db.type ile secilir;
VECTOR_DB_TYPE ortam degiskeni bu ayari ezer (Docker/bulut icin pratik).
Arama mantigi bu modulde YENIDEN YAZILMAZ: her iki depo da hybrid_search'e
ayni sekilde (index, metadata) verir.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Protocol

import yaml

import vector_store

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

SUPPORTED_BACKENDS = ("faiss", "pgvector")
DEFAULT_EMBEDDING_DIM = 384  # paraphrase-multilingual-MiniLM-L12-v2 (bkz. src/embedder.py)


class StoreUnavailableError(RuntimeError):
    """Depoya (orn. PostgreSQL) su an ulasilamiyor. API bunu 503'e cevirir."""


class DocumentStore(Protocol):
    """Pipeline ve API'nin ihtiyac duydugu en kucuk depo arayuzu."""

    backend: str

    def add_document(self, source_doc: str, embedded_chunks: list[dict], info: dict) -> int:
        """Bir belgenin embedding'li chunk'larini kaydeder, depodaki toplam chunk sayisini dondurur."""
        ...

    def load(self) -> tuple[Any, dict[int, dict]]:
        """(index, metadata) dondurur. Depo bossa FileNotFoundError firlatir."""
        ...

    def bm25_index(self) -> tuple | None:
        """Onbellekli (BM25Okapi, id_order) cifti; yoksa None (hybrid_search kendisi kurar)."""
        ...

    def delete_document(self, source_doc: str) -> bool:
        """Belgeyi siler; belge yoksa False dondurur."""
        ...

    def health(self) -> dict:
        """/health icin durum bilgisi."""
        ...


class FaissDocumentStore:
    """Mevcut FAISS dosya tabanli depo. Davranis, bu modulden onceki
    pipeline.ingest_document()/app/api.py kodlariyla birebir aynidir --
    sadece tek bir yerde toplanmistir. vector_store fonksiyonlari her
    cagrida modul uzerinden cagrilir (testlerdeki monkeypatch'ler calissin)."""

    backend = "faiss"

    def __init__(self, index_path: str | None = None):
        self._index_path = index_path

    @property
    def index_path(self) -> str:
        return self._index_path or vector_store.load_index_path()

    def add_document(self, source_doc: str, embedded_chunks: list[dict], info: dict) -> int:
        # NOT: FAISS yolunda ayni adla tekrar yuklenen belge, eskisinin
        # YANINA eklenir (onceki davranis bilerek korunuyor).
        index_path = self.index_path
        if os.path.exists(index_path + ".faiss"):
            index, metadata = vector_store.load_index(index_path)
            index, metadata = vector_store.add_chunks(index, metadata, embedded_chunks)
        else:
            index, metadata = vector_store.build_index(embedded_chunks)
        vector_store.save_index(index, metadata, index_path)
        return len(metadata)

    def load(self) -> tuple[Any, dict[int, dict]]:
        return vector_store.load_index(self.index_path)

    def bm25_index(self) -> tuple | None:
        return None

    def delete_document(self, source_doc: str) -> bool:
        index_path = self.index_path
        try:
            index, metadata = vector_store.load_index(index_path)
        except FileNotFoundError:
            return False
        if not any(m.get("source_doc") == source_doc for m in metadata.values()):
            return False
        index, metadata = vector_store.delete_by_source_doc(index, metadata, source_doc)
        vector_store.save_index(index, metadata, index_path)
        return True

    def health(self) -> dict:
        return {
            "vector_backend": self.backend,
            "database": "kullanilmiyor",
            "index_exists": os.path.exists(self.index_path + ".faiss"),
        }


def load_vector_db_config(config_path: str = vector_store.DEFAULT_CONFIG_PATH) -> dict:
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return config.get("vector_db", {}) or {}


def resolve_backend(config: dict | None = None) -> str:
    """VECTOR_DB_TYPE ortam degiskeni > settings.yaml vector_db.type > "faiss"."""
    config = config if config is not None else load_vector_db_config()
    backend = (os.getenv("VECTOR_DB_TYPE") or config.get("type") or "faiss").strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Bilinmeyen vector_db.type: {backend!r}. Desteklenenler: {', '.join(SUPPORTED_BACKENDS)}")
    return backend


def get_document_store(config: dict | None = None) -> DocumentStore:
    """Ayara gore uygun depoyu kurar (Factory)."""
    config = config if config is not None else load_vector_db_config()
    backend = resolve_backend(config)
    if backend == "faiss":
        # Yol her cagrida vector_store.load_index_path()'ten (ayni settings.yaml) okunur.
        return FaissDocumentStore()

    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        raise ValueError("vector_db.type=pgvector icin DATABASE_URL ortam degiskeni gerekli (bkz. .env.example).")
    # psycopg sadece pgvector seciliyse gerekli -- FAISS kullanan (orn.
    # Streamlit) kurulumlar bu bagimliliga zorlanmasin diye gecikmeli import.
    from pg_store import PgVectorDocumentStore

    dim = int(config.get("embedding_dim", DEFAULT_EMBEDDING_DIM))
    return PgVectorDocumentStore(dsn, embedding_dim=dim)

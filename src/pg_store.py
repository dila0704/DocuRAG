"""
PostgreSQL + pgvector tabanli belge/vektor deposu (Asama 1: Deployment).

Neden: FAISS index'i tek bir dosyada, tek process'in belleginde yasiyor --
birden fazla API kopyasi, yedekleme, eszamanli yazma (dosya kilidi) ve
"belge bilgisini SQL ile sorgulama" icin bir veritabani daha uygun.

Tasarim (Adapter deseni): PgVectorIndex, FAISS index'inin hybrid_search'in
kullandigi iki ozelligini taklit eder -- `.ntotal` ve
`.search(vektorler, k) -> (skorlar, id'ler)`. Boylece retrieval.hybrid_search,
BM25, RRF, cross-encoder ve answer._enforce_grounding HIC DEGISMEDEN
Postgres uzerinde calisir; sadece "en yakin vektorleri bul" adimi SQL'e
(`ORDER BY embedding <#> sorgu`) devredilir.

Tablolar:
    documents(id, source_doc UNIQUE, info JSONB, ingested_at)
    chunks(id, document_id -> documents ON DELETE CASCADE, chunk_id, text,
           metadata JSONB, embedding vector(dim))
    + chunks.embedding uzerinde HNSW indeksi (vector_ip_ops = ic carpim).

Embedding'ler normalize edildigi icin (bkz. embedder.py) ic carpim = kosinus
benzerligi; FAISS'teki IndexFlatIP ile ayni skor uretilir.
"""
from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

from doc_store import StoreUnavailableError
from retrieval import build_bm25_index

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# chunk metadata'sinda ayri sutunda tutulan alanlar; geri kalan her sey
# (siniflar, guven, etiketler, ingested_at, alanlar...) metadata JSONB'ye gider.
_COLUMN_FIELDS = ("chunk_id", "text", "source_doc", "embedding")

# HNSW aramasi en fazla ef_search kadar aday dondurur; istenen k'ya gore
# ayarlanir (pgvector'un izin verdigi ust sinir 1000).
_MIN_EF_SEARCH = 40
_MAX_EF_SEARCH = 1000

_POOL_TIMEOUT_S = 10.0


def schema_sql(embedding_dim: int) -> str:
    dim = int(embedding_dim)  # SQL'e gomuldugu icin kesinlikle int olmali
    if dim <= 0:
        raise ValueError("embedding_dim pozitif olmali.")
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    source_doc  TEXT NOT NULL UNIQUE,
    info        JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id    INTEGER NOT NULL,
    text        TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    embedding   vector({dim}) NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx ON chunks USING hnsw (embedding vector_ip_ops);
"""


class PgVectorIndex:
    """FAISS index'i gibi davranan salt-okunur adaptor (bkz. modul docstring'i)."""

    def __init__(self, pool: ConnectionPool, dim: int, ntotal: int):
        self._pool = pool
        self.d = dim
        self.ntotal = ntotal

    def search(self, query_vectors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """faiss.Index.search ile ayni sozlesme: (1, k) boyutlu skor ve id
        dizileri; bulunamayan yerler id=-1 ile doldurulur."""
        vectors = np.asarray(query_vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != 1:
            raise ValueError("PgVectorIndex.search su an tek sorgu vektoru destekliyor (shape=(1, d)).")
        if vectors.shape[1] != self.d:
            raise ValueError(f"Sorgu boyutu ({vectors.shape[1]}) index boyutuyla ({self.d}) uyusmuyor.")

        k = int(k)
        scores = np.full((1, k), -np.inf, dtype="float32")
        ids = np.full((1, k), -1, dtype="int64")
        if k <= 0:
            return scores, ids

        query = vectors[0]
        ef_search = str(min(max(k, _MIN_EF_SEARCH), _MAX_EF_SEARCH))
        with _connection(self._pool) as conn, conn.transaction():
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (ef_search,))
            # <#> pgvector'de NEGATIF ic carpimdir: kucuk = daha benzer.
            rows = conn.execute(
                "SELECT id, -(embedding <#> %s) AS score FROM chunks ORDER BY embedding <#> %s LIMIT %s",
                (query, query, k),
            ).fetchall()

        for position, (chunk_pk, score) in enumerate(rows):
            ids[0, position] = chunk_pk
            scores[0, position] = score
        return scores, ids


class _connection:
    """Havuzdan baglanti alir; baglanti/havuz hatalarini StoreUnavailableError'a cevirir."""

    def __init__(self, pool: ConnectionPool):
        self._pool = pool
        self._ctx: Any = None

    def __enter__(self) -> psycopg.Connection:
        try:
            self._ctx = self._pool.connection(timeout=_POOL_TIMEOUT_S)
            return self._ctx.__enter__()
        except (psycopg.OperationalError, PoolTimeout) as exc:
            raise StoreUnavailableError(f"Veritabanina ulasilamiyor: {exc}") from exc

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._ctx.__exit__(exc_type, exc, tb)
        except psycopg.OperationalError as op_exc:
            raise StoreUnavailableError(f"Veritabani baglantisi koptu: {op_exc}") from op_exc
        if isinstance(exc, psycopg.OperationalError):
            raise StoreUnavailableError(f"Veritabani hatasi: {exc}") from exc


def _fetch_one(conn: psycopg.Connection, query: str, params: tuple = ()) -> tuple:
    """Tek satir donmesi KESIN olan sorgular icin (COUNT, RETURNING)."""
    row = conn.execute(query, params).fetchone()
    if row is None:
        raise RuntimeError(f"Sorgu satir dondurmedi: {query.strip()[:60]}")
    return row


def _row_to_metadata(chunk_id: int, text: str, source_doc: str, extra: dict) -> dict:
    return {"chunk_id": chunk_id, "text": text, "source_doc": source_doc, **(extra or {})}


class PgVectorDocumentStore:
    """doc_store.DocumentStore arayuzunun PostgreSQL + pgvector uygulamasi."""

    backend = "pgvector"

    def __init__(self, dsn: str, embedding_dim: int, min_size: int = 1, max_size: int = 5):
        self.embedding_dim = int(embedding_dim)
        self._dsn = dsn
        # Sema bir kez, havuzdan ONCE kurulur: register_vector() "vector"
        # tipinin veritabaninda var olmasini bekler.
        self._ensure_schema()
        self._pool = ConnectionPool(
            dsn, min_size=min_size, max_size=max_size, configure=register_vector, open=True,
            timeout=_POOL_TIMEOUT_S,
        )
        self._cache_lock = threading.Lock()
        self._cache_revision: tuple[int, int] | None = None
        self._cache_metadata: dict[int, dict] = {}
        self._cache_bm25: tuple | None = None

    def _ensure_schema(self) -> None:
        try:
            with psycopg.connect(self._dsn, autocommit=True, connect_timeout=int(_POOL_TIMEOUT_S)) as conn:
                conn.execute(schema_sql(self.embedding_dim))
        except psycopg.OperationalError as exc:
            raise StoreUnavailableError(f"Veritabanina ulasilamiyor: {exc}") from exc

    def close(self) -> None:
        self._pool.close()

    # --- yazma ---------------------------------------------------------

    def add_document(self, source_doc: str, embedded_chunks: list[dict], info: dict) -> int:
        """Belgeyi kaydeder. Ayni source_doc zaten varsa eski chunk'lari
        SILINIP yenileri yazilir (tek transaction icinde -- yari yazilmis
        bir belge asla gorunmez)."""
        if not embedded_chunks:
            raise ValueError("embedded_chunks bos olamaz.")

        rows = []
        for chunk in embedded_chunks:
            embedding = np.asarray(chunk["embedding"], dtype="float32")
            if embedding.shape != (self.embedding_dim,):
                raise ValueError(
                    f"Embedding boyutu ({embedding.shape[-1]}) veritabani boyutuyla ({self.embedding_dim}) uyusmuyor."
                )
            extra = {k: v for k, v in chunk.items() if k not in _COLUMN_FIELDS}
            rows.append((int(chunk.get("chunk_id", 0)), chunk.get("text", ""), Jsonb(extra), embedding))

        with _connection(self._pool) as conn, conn.transaction():
            # ON CONFLICT ... DO UPDATE satiri kilitler: ayni ada es zamanli iki
            # yukleme birbirini bekler, chunk'lar karismaz.
            document_id = _fetch_one(
                conn,
                """
                INSERT INTO documents (source_doc, info, ingested_at) VALUES (%s, %s, now())
                ON CONFLICT (source_doc) DO UPDATE SET info = EXCLUDED.info, ingested_at = now()
                RETURNING id
                """,
                (source_doc, Jsonb(info)),
            )[0]
            deleted = conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,)).rowcount
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, chunk_id, text, metadata, embedding) VALUES (%s, %s, %s, %s, %s)",
                    [(document_id, *row) for row in rows],
                )
            total = _fetch_one(conn, "SELECT count(*) FROM chunks")[0]

        if deleted:
            logger.info("pg_store: '%s' yeniden yuklendi, eski %d chunk degistirildi.", source_doc, deleted)
        logger.info("pg_store: '%s' icin %d chunk yazildi (toplam=%d).", source_doc, len(rows), total)
        return int(total)

    def delete_document(self, source_doc: str) -> bool:
        with _connection(self._pool) as conn, conn.transaction():
            deleted = conn.execute("DELETE FROM documents WHERE source_doc = %s", (source_doc,)).rowcount
        return deleted > 0

    # --- okuma ---------------------------------------------------------

    def _revision(self, conn: psycopg.Connection) -> tuple[int, int]:
        """Icerik degisti mi? (chunk sayisi, en buyuk id). Ekleme max id'yi
        buyutur, silme sayiyi azaltir -- ikisi birlikte her degisikligi yakalar."""
        count, max_id = _fetch_one(conn, "SELECT count(*), coalesce(max(id), 0) FROM chunks")
        return int(count), int(max_id)

    def load(self) -> tuple[PgVectorIndex, dict[int, dict]]:
        """(adaptor index, id->metadata) dondurur. Metadata ve BM25 icin
        sonuclar onbellekte tutulur; veritabani degismediyse tekrar cekilmez."""
        with _connection(self._pool) as conn:
            revision = self._revision(conn)
            if revision[0] == 0:
                raise FileNotFoundError("Henuz indekslenmis belge yok.")
            with self._cache_lock:
                if revision != self._cache_revision:
                    rows = conn.execute(
                        """
                        SELECT c.id, c.chunk_id, c.text, d.source_doc, c.metadata
                        FROM chunks c JOIN documents d ON d.id = c.document_id
                        ORDER BY c.id
                        """
                    ).fetchall()
                    self._cache_metadata = {
                        int(pk): _row_to_metadata(chunk_id, text, source_doc, extra)
                        for pk, chunk_id, text, source_doc, extra in rows
                    }
                    self._cache_bm25 = build_bm25_index(self._cache_metadata)
                    self._cache_revision = revision
                metadata = self._cache_metadata
        return PgVectorIndex(self._pool, self.embedding_dim, ntotal=revision[0]), metadata

    def bm25_index(self) -> tuple | None:
        with self._cache_lock:
            return self._cache_bm25

    def health(self) -> dict:
        try:
            with _connection(self._pool) as conn:
                conn.execute("SELECT 1")
            database = "ok"
        except StoreUnavailableError:
            database = "erisilemiyor"
        return {"vector_backend": self.backend, "database": database}


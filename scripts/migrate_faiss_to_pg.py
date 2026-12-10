"""Mevcut FAISS index'ini (.faiss + .meta.json) PostgreSQL + pgvector'e tasir.

Embedding'ler YENIDEN HESAPLANMAZ (model calismaz, LLM cagrilmaz): vektorler
FAISS'ten oldugu gibi okunur. Ayni belge FAISS'e birden fazla kez yuklendiyse
sadece EN SON yuklemenin chunk'lari tasinir (pgvector deposunda bir belge adi
tekildir). Betik tekrar calistirilabilir (idempotent): ayni belge tekrar
yazilirsa eskisinin yerine gecer.

Kullanim (DATABASE_URL .env'de ya da ortamda tanimli olmali):

    python scripts/migrate_faiss_to_pg.py
    python scripts/migrate_faiss_to_pg.py --index-path data/processed/faiss_index

Docker icinde:

    docker compose exec api python scripts/migrate_faiss_to_pg.py --index-path /app/seed/faiss_index
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

import vector_store  # noqa: E402

logger = logging.getLogger("migrate_faiss_to_pg")

_CLASSIFICATION_KEYS = ("siniflar", "guven", "etiketler", "human_review")


def extract_vectors(index: faiss.IndexIDMap) -> dict[int, np.ndarray]:
    """IndexIDMap'teki her vektoru kendi id'siyle dondurur (silinmis id'ler
    nedeniyle id'ler ardisik olmayabilir -- pozisyon != id)."""
    inner = faiss.downcast_index(index.index)
    n = inner.ntotal
    if n == 0:
        return {}
    vectors = inner.reconstruct_n(0, n)
    ids = faiss.vector_to_array(index.id_map)
    return {int(doc_id): vectors[position] for position, doc_id in enumerate(ids)}


def plan_documents(metadata: dict[int, dict], vectors: dict[int, np.ndarray]) -> dict[str, tuple[list[dict], dict]]:
    """source_doc -> (embedding'li chunk listesi, belge bilgisi). Her belgenin
    sadece en son yuklemesine (en buyuk ingested_at) ait chunk'lar alinir."""
    latest = vector_store.group_latest_by_source_doc(metadata)
    plan: dict[str, tuple[list[dict], dict]] = {}
    for doc_id, fields in sorted(metadata.items()):
        source_doc = fields.get("source_doc", "bilinmiyor")
        newest = latest[source_doc]
        if fields.get("ingested_at", "") != newest.get("ingested_at", ""):
            continue  # ayni belgenin eski bir yuklemesi
        if doc_id not in vectors:
            logger.warning("id=%d icin vektor bulunamadi, atlandi.", doc_id)
            continue
        chunks, _ = plan.setdefault(source_doc, ([], {
            "classification": {k: newest.get(k) for k in _CLASSIFICATION_KEYS if k in newest},
            "ingested_at": newest.get("ingested_at"),
            "migrated_from": "faiss",
        }))
        chunks.append({**fields, "embedding": vectors[doc_id]})
    return plan


def migrate(index_path: str, store) -> dict[str, int]:
    """FAISS'teki belgeleri store'a (PgVectorDocumentStore) yazar; belge basina chunk sayisini dondurur."""
    index, metadata = vector_store.load_index(index_path)
    plan = plan_documents(metadata, extract_vectors(index))
    written = {}
    for source_doc, (chunks, info) in plan.items():
        store.add_document(source_doc, chunks, info)
        written[source_doc] = len(chunks)
        logger.info("tasindi: %s (%d chunk)", source_doc, len(chunks))
    skipped = len(metadata) - sum(written.values())
    logger.info("Tamamlandi: %d belge, %d chunk tasindi, %d eski/tekrar chunk atlandi.",
                len(written), sum(written.values()), skipped)
    return written


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="FAISS index'ini PostgreSQL + pgvector'e tasir.")
    parser.add_argument("--index-path", default=None, help="Uzantisiz FAISS yolu (varsayilan: settings.yaml vector_db.path)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        sys.exit("DATABASE_URL tanimli degil (bkz. .env.example).")

    from pg_store import PgVectorDocumentStore

    index_path = args.index_path or vector_store.load_index_path()
    index, _ = vector_store.load_index(index_path)
    store = PgVectorDocumentStore(dsn, embedding_dim=index.d)
    try:
        migrate(index_path, store)
    finally:
        store.close()


if __name__ == "__main__":
    main()

"""PostgreSQL + pgvector deposu testleri.

Gercek bir veritabani gerektirir; TEST_DATABASE_URL tanimli degilse ATLANIR
(yerelde: docker run -p 55432:5432 -e POSTGRES_PASSWORD=test pgvector/pgvector:pg16
ve TEST_DATABASE_URL=postgresql://postgres:test@localhost:55432/postgres).
CI'da bir Postgres servis konteyneriyle her zaman calisir (bkz.
.github/workflows/tests.yml). Tablolar her testten once bosaltilir -- BU
YUZDEN TEST_DATABASE_URL asla gercek verinin oldugu veritabanini gostermemeli.
"""
import os

import numpy as np
import pytest

import doc_store
import embedder
import pipeline
import retrieval
import vector_store

TEST_DSN = os.getenv("TEST_DATABASE_URL")
DIM = 16

needs_db = pytest.mark.skipif(not TEST_DSN, reason="TEST_DATABASE_URL tanimli degil (pgvector testleri atlandi)")


def _random_unit_vectors(n, dim=DIM, seed=0):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, dim)).astype("float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _chunks(source_doc, vectors, prefix="parca"):
    return [
        {"chunk_id": i, "text": f"{prefix} {source_doc} {i} kelime{i}", "source_doc": source_doc, "token_count": 5,
         "siniflar": ["fatura"], "guven": 0.9, "ingested_at": "2026-01-01T00:00:00+00:00", "embedding": v.tolist()}
        for i, v in enumerate(vectors)
    ]


@pytest.fixture
def pg_store():
    from pg_store import PgVectorDocumentStore

    store = PgVectorDocumentStore(TEST_DSN, embedding_dim=DIM)
    with store._pool.connection() as conn:
        # Farkli boyutla (orn. 384) kurulmus eski bir test semasi kalmasin.
        conn.execute("DROP TABLE IF EXISTS chunks, documents CASCADE")
    store._ensure_schema()
    yield store
    store.close()


def test_unreachable_database_raises_store_unavailable():
    pytest.importorskip("psycopg")
    from pg_store import PgVectorDocumentStore

    with pytest.raises(doc_store.StoreUnavailableError):
        PgVectorDocumentStore("postgresql://x:y@127.0.0.1:1/yok?connect_timeout=2", embedding_dim=DIM)


def test_schema_sql_rejects_bad_dimension():
    pytest.importorskip("psycopg")
    from pg_store import schema_sql

    assert "vector(384)" in schema_sql(384)
    with pytest.raises(ValueError):
        schema_sql(0)


@needs_db
def test_empty_store_load_raises_file_not_found(pg_store):
    with pytest.raises(FileNotFoundError):
        pg_store.load()


@needs_db
def test_add_and_load_roundtrip_keeps_metadata(pg_store):
    vectors = _random_unit_vectors(3)
    total = pg_store.add_document("a.png", _chunks("a.png", vectors), {"classification": {"siniflar": ["fatura"]}})

    index, metadata = pg_store.load()
    assert total == 3
    assert index.ntotal == 3
    first = metadata[min(metadata)]
    assert first["source_doc"] == "a.png"
    assert first["chunk_id"] == 0
    assert first["siniflar"] == ["fatura"]
    assert first["guven"] == 0.9
    assert "embedding" not in first


@needs_db
def test_adapter_returns_same_ranking_and_scores_as_faiss(pg_store):
    vectors = _random_unit_vectors(30)
    chunks = _chunks("a.png", vectors)
    pg_store.add_document("a.png", chunks, {})
    pg_index, pg_meta = pg_store.load()
    faiss_index, faiss_meta = vector_store.build_index(chunks)

    query = _random_unit_vectors(1, seed=42)
    pg_scores, pg_ids = pg_index.search(query, 10)
    faiss_scores, faiss_ids = faiss_index.search(query, 10)

    assert [pg_meta[int(i)]["text"] for i in pg_ids[0]] == [faiss_meta[int(i)]["text"] for i in faiss_ids[0]]
    np.testing.assert_allclose(pg_scores[0], faiss_scores[0], rtol=1e-4, atol=1e-5)


@needs_db
def test_adapter_pads_missing_results_like_faiss(pg_store):
    pg_store.add_document("a.png", _chunks("a.png", _random_unit_vectors(2)), {})
    index, _ = pg_store.load()
    _, ids = index.search(_random_unit_vectors(1, seed=1), 5)
    assert ids[0].tolist()[2:] == [-1, -1, -1]


@needs_db
def test_hybrid_search_unchanged_on_top_of_pgvector(pg_store):
    vectors = _random_unit_vectors(12)
    chunks = _chunks("a.png", vectors[:6]) + _chunks("b.png", vectors[6:])
    pg_store.add_document("a.png", chunks[:6], {})
    pg_store.add_document("b.png", chunks[6:], {})
    pg_index, pg_meta = pg_store.load()
    faiss_index, faiss_meta = vector_store.build_index(chunks)
    query_embedding = _random_unit_vectors(1, seed=7)[0].tolist()

    pg_results = retrieval.hybrid_search(pg_index, pg_meta, "kelime3", query_embedding, top_k=5,
                                         bm25_index=pg_store.bm25_index())
    faiss_results = retrieval.hybrid_search(faiss_index, faiss_meta, "kelime3", query_embedding, top_k=5)

    assert [r["text"] for r in pg_results] == [r["text"] for r in faiss_results]
    assert all(r["score_type"] == "rrf" for r in pg_results)


@needs_db
def test_reupload_same_name_replaces_previous_chunks(pg_store):
    pg_store.add_document("a.png", _chunks("a.png", _random_unit_vectors(3), prefix="eski"), {})
    pg_store.add_document("b.png", _chunks("b.png", _random_unit_vectors(1)), {})

    total = pg_store.add_document("a.png", _chunks("a.png", _random_unit_vectors(2), prefix="yeni"), {"v": 2})

    _, metadata = pg_store.load()
    a_texts = [m["text"] for m in metadata.values() if m["source_doc"] == "a.png"]
    assert total == 3
    assert len(a_texts) == 2
    assert all(t.startswith("yeni") for t in a_texts)
    with pg_store._pool.connection() as conn:
        assert conn.execute("SELECT count(*), max(info->>'v') FROM documents WHERE source_doc='a.png'").fetchone() == (1, "2")


@needs_db
def test_delete_document_cascades_to_chunks(pg_store):
    pg_store.add_document("a.png", _chunks("a.png", _random_unit_vectors(3)), {})
    pg_store.add_document("b.png", _chunks("b.png", _random_unit_vectors(1)), {})

    assert pg_store.delete_document("a.png") is True
    assert pg_store.delete_document("a.png") is False
    index, metadata = pg_store.load()
    assert index.ntotal == 1
    assert {m["source_doc"] for m in metadata.values()} == {"b.png"}


@needs_db
def test_load_cache_is_refreshed_after_changes(pg_store):
    pg_store.add_document("a.png", _chunks("a.png", _random_unit_vectors(2)), {})
    _, first = pg_store.load()
    _, second = pg_store.load()
    assert first is second  # degisiklik yok -> ayni onbellek nesnesi

    pg_store.add_document("b.png", _chunks("b.png", _random_unit_vectors(1)), {})
    _, third = pg_store.load()
    assert third is not first
    assert len(third) == 3


@needs_db
def test_dimension_mismatch_is_rejected_before_writing(pg_store):
    with pytest.raises(ValueError, match="boyut"):
        pg_store.add_document("a.png", _chunks("a.png", _random_unit_vectors(1, dim=DIM + 1)), {})
    with pytest.raises(FileNotFoundError):
        pg_store.load()


@needs_db
def test_health_reports_ok(pg_store):
    assert pg_store.health() == {"vector_backend": "pgvector", "database": "ok"}


@needs_db
def test_pipeline_search_documents_uses_pg_store(pg_store, monkeypatch):
    vectors = _random_unit_vectors(4)
    pg_store.add_document("a.png", _chunks("a.png", vectors), {})
    # Sorgu embedding'i = 3. parcanin vektoru -> dense tarafta ilk sirada olmali.
    monkeypatch.setattr(embedder, "embed_chunks", lambda chunks: [{**chunks[0], "embedding": vectors[2].tolist()}])

    results = pipeline.search_documents("kelime2", top_k=2, store=pg_store)

    assert results[0]["text"] == "parca a.png 2 kelime2"
    assert results[0]["dense_score"] == pytest.approx(1.0, abs=1e-4)


@needs_db
def test_migration_script_writes_into_pg(pg_store, tmp_path):
    import sys

    scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import migrate_faiss_to_pg

    chunks = _chunks("a.png", _random_unit_vectors(3)) + _chunks("b.png", _random_unit_vectors(2, seed=3))
    index, metadata = vector_store.build_index(chunks)
    vector_store.save_index(index, metadata, str(tmp_path / "idx"))

    assert migrate_faiss_to_pg.migrate(str(tmp_path / "idx"), pg_store) == {"a.png": 3, "b.png": 2}
    pg_index, _ = pg_store.load()
    assert pg_index.ntotal == 5

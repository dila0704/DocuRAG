import os
import sys

import numpy as np
import pytest

import doc_store
import vector_store

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import migrate_faiss_to_pg  # noqa: E402


def _unit(vec):
    vec = np.asarray(vec, dtype="float32")
    return vec / np.linalg.norm(vec)


def _chunks(source_doc, vectors, ingested_at="2026-01-01T00:00:00+00:00"):
    return [
        {"chunk_id": i, "text": f"{source_doc} parca {i}", "source_doc": source_doc,
         "siniflar": ["fatura"], "ingested_at": ingested_at, "embedding": _unit(v).tolist()}
        for i, v in enumerate(vectors)
    ]


# --- Factory / ayar ---------------------------------------------------------------

def test_resolve_backend_defaults_to_config_then_faiss(monkeypatch):
    monkeypatch.delenv("VECTOR_DB_TYPE", raising=False)
    assert doc_store.resolve_backend({"type": "pgvector"}) == "pgvector"
    assert doc_store.resolve_backend({}) == "faiss"


def test_env_overrides_config(monkeypatch):
    monkeypatch.setenv("VECTOR_DB_TYPE", "FAISS")
    assert doc_store.resolve_backend({"type": "pgvector"}) == "faiss"


def test_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("VECTOR_DB_TYPE", "chroma")
    with pytest.raises(ValueError, match="chroma"):
        doc_store.resolve_backend({})


def test_pgvector_without_database_url_raises_clear_error(monkeypatch):
    monkeypatch.setenv("VECTOR_DB_TYPE", "pgvector")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        doc_store.get_document_store({})


def test_faiss_store_is_default(monkeypatch):
    monkeypatch.delenv("VECTOR_DB_TYPE", raising=False)
    store = doc_store.get_document_store({"type": "faiss"})
    assert isinstance(store, doc_store.FaissDocumentStore)


# --- FaissDocumentStore (gercek FAISS, gecici klasor) ----------------------------

def test_faiss_store_add_load_delete_roundtrip(tmp_path):
    store = doc_store.FaissDocumentStore(str(tmp_path / "idx"))
    with pytest.raises(FileNotFoundError):
        store.load()
    assert store.health()["index_exists"] is False

    assert store.add_document("a.png", _chunks("a.png", [[1, 0, 0], [0, 1, 0]]), {}) == 2
    assert store.add_document("b.png", _chunks("b.png", [[0, 0, 1]]), {}) == 3

    index, metadata = store.load()
    assert index.ntotal == 3
    assert {m["source_doc"] for m in metadata.values()} == {"a.png", "b.png"}
    assert store.bm25_index() is None
    assert store.health() == {"vector_backend": "faiss", "database": "kullanilmiyor", "index_exists": True}

    assert store.delete_document("a.png") is True
    assert store.delete_document("a.png") is False
    index, metadata = store.load()
    assert index.ntotal == 1


def test_faiss_store_keeps_duplicates_on_reupload(tmp_path):
    # FAISS yolunda onceki davranis bilerek korunuyor: ayni ad tekrar eklenir.
    store = doc_store.FaissDocumentStore(str(tmp_path / "idx"))
    store.add_document("a.png", _chunks("a.png", [[1, 0, 0]]), {})
    assert store.add_document("a.png", _chunks("a.png", [[0, 1, 0]]), {}) == 2


def test_faiss_store_delete_without_index_returns_false(tmp_path):
    assert doc_store.FaissDocumentStore(str(tmp_path / "yok")).delete_document("a.png") is False


# --- FAISS -> pgvector tasima betigi (veritabanisiz) ------------------------------

class _RecordingStore:
    def __init__(self):
        self.documents = {}

    def add_document(self, source_doc, embedded_chunks, info):
        self.documents[source_doc] = (embedded_chunks, info)
        return sum(len(c) for c, _ in self.documents.values())


def test_extract_vectors_maps_ids_after_deletions(tmp_path):
    chunks = _chunks("a.png", [[1, 0, 0], [0, 1, 0]]) + _chunks("b.png", [[0, 0, 1]])
    index, metadata = vector_store.build_index(chunks)
    index, metadata = vector_store.delete_by_source_doc(index, metadata, "a.png")  # id 0,1 silindi

    vectors = migrate_faiss_to_pg.extract_vectors(index)

    assert list(vectors) == [2]
    np.testing.assert_allclose(vectors[2], _unit([0, 0, 1]), rtol=1e-6)


def test_migrate_moves_only_latest_upload_of_each_document(tmp_path):
    index_path = str(tmp_path / "idx")
    old = _chunks("a.png", [[1, 0, 0], [0, 1, 0]], ingested_at="2026-01-01T00:00:00+00:00")
    new = _chunks("a.png", [[0, 0, 1]], ingested_at="2026-02-01T00:00:00+00:00")
    other = _chunks("b.png", [[1, 1, 0]], ingested_at="2026-01-15T00:00:00+00:00")
    index, metadata = vector_store.build_index(old + new + other)
    vector_store.save_index(index, metadata, index_path)

    store = _RecordingStore()
    written = migrate_faiss_to_pg.migrate(index_path, store)

    assert written == {"a.png": 1, "b.png": 1}
    a_chunks, a_info = store.documents["a.png"]
    assert a_info["ingested_at"] == "2026-02-01T00:00:00+00:00"
    assert a_info["classification"]["siniflar"] == ["fatura"]
    np.testing.assert_allclose(a_chunks[0]["embedding"], _unit([0, 0, 1]), rtol=1e-6)

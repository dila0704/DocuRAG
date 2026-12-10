"""Asama 1 uc noktalari: /upload, /ask, /health + API anahtari, istek siniri,
hata mesajlari. Gercek LLM/OCR cagrisi yapilmaz: pipeline fonksiyonlari
monkeypatch'lenir, cevap uretimi conftest.FakeLLMClient ile calisir (boylece
answer._enforce_grounding GERCEKTEN calisir)."""
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import answer
import api
import doc_store
import pipeline

client = TestClient(api.app)

INGEST_RESULT = {
    "source_doc": "fatura.png",
    "num_chunks": 2,
    "classification": {"siniflar": ["fatura"], "guven": 0.9, "etiketler": [], "human_review": False},
    "fields": {"tarih": "01.02.2026", "tutar": "1.000 TL", "taraflar": [], "belge_no": "F-1", "konu": None},
}

CHUNKS = [
    {"text": "Fatura toplami 1.000 TL.", "source_doc": "fatura.png", "score": 0.032, "score_type": "rrf"},
    {"text": "Odeme vadesi 15.02.2026.", "source_doc": "fatura.png", "score": 0.016, "score_type": "rrf"},
]


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
    return buffer.getvalue()


class _FakeStore:
    backend = "pgvector"

    def __init__(self, database="ok"):
        self.database = database

    def health(self):
        return {"vector_backend": self.backend, "database": self.database}


@pytest.fixture
def fake_store(monkeypatch):
    # api.get_store() onbellekteki _store'u dondurur; hem Depends(get_store)
    # kullanan uc noktalar hem de /health ayni sahte depoyu gorur.
    store = _FakeStore()
    monkeypatch.setattr(api, "_store", store)
    return store


@pytest.fixture
def upload_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    return tmp_path


# --- /health -----------------------------------------------------------------

def test_health_reports_backend_and_database(fake_store):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "version": api.API_VERSION, "vector_backend": "pgvector",
        "database": "ok", "auth_enabled": False,
    }


def test_health_returns_503_when_database_unreachable(fake_store):
    fake_store.database = "erisilemiyor"
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_health_returns_503_when_store_cannot_be_created(monkeypatch):
    def _fail():
        raise doc_store.StoreUnavailableError("baglanti reddedildi")

    monkeypatch.setattr(api, "_store", None)
    monkeypatch.setattr(doc_store, "get_document_store", _fail)
    monkeypatch.setenv("VECTOR_DB_TYPE", "pgvector")

    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["database"] == "erisilemiyor"
    assert response.json()["vector_backend"] == "pgvector"


def test_health_is_open_even_when_api_key_is_set(fake_store, monkeypatch):
    monkeypatch.setenv("DOCURAG_API_KEY", "gizli")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["auth_enabled"] is True


# --- /upload -----------------------------------------------------------------

def test_upload_saves_file_safely_and_passes_store_to_pipeline(fake_store, upload_dir, monkeypatch):
    received = {}

    def _ingest(image_path, store=None):
        received.update(path=Path(image_path), store=store)
        return INGEST_RESULT

    monkeypatch.setattr(pipeline, "ingest_document", _ingest)
    response = client.post("/upload", files={"file": ("../../fatura.png", io.BytesIO(_png_bytes()), "image/png")})

    assert response.status_code == 200
    assert response.json()["source_doc"] == "fatura.png"
    assert received["store"] is fake_store
    saved = received["path"]
    assert saved.name == "fatura.png"
    assert saved.parent.parent == upload_dir  # rastgele alt klasor, UPLOAD_DIR disina cikmadi
    assert saved.read_bytes() == _png_bytes()


def test_upload_rejects_unsupported_type_with_415(fake_store, upload_dir, monkeypatch):
    monkeypatch.setattr(pipeline, "ingest_document", lambda *a, **k: pytest.fail("pipeline cagrilmamali"))
    response = client.post("/upload", files={"file": ("rapor.pdf", io.BytesIO(b"%PDF-1.7 icerik"), "application/pdf")})
    assert response.status_code == 415
    assert "Desteklenmeyen dosya türü" in response.json()["detail"]
    assert list(upload_dir.iterdir()) == []


def test_upload_rejects_oversized_file_with_413(fake_store, upload_dir, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.01")  # ~10 KB
    monkeypatch.setattr(pipeline, "ingest_document", lambda *a, **k: pytest.fail("pipeline cagrilmamali"))
    big = io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 200_000)
    response = client.post("/upload", files={"file": ("buyuk.png", big, "image/png")})
    assert response.status_code == 413
    assert "MB" in response.json()["detail"]


def test_upload_without_file_returns_422(fake_store):
    response = client.post("/upload")
    assert response.status_code == 422


def test_upload_maps_value_error_to_422(fake_store, upload_dir, monkeypatch):
    def _raise(image_path, store=None):
        raise ValueError("OCR sonucu bos")

    monkeypatch.setattr(pipeline, "ingest_document", _raise)
    response = client.post("/upload", files={"file": ("a.png", io.BytesIO(_png_bytes()), "image/png")})
    assert response.status_code == 422
    assert "OCR sonucu bos" in response.json()["detail"]


def test_upload_maps_unexpected_service_error_to_502(fake_store, upload_dir, monkeypatch):
    def _raise(image_path, store=None):
        raise RuntimeError("anthropic 529 overloaded")

    monkeypatch.setattr(pipeline, "ingest_document", _raise)
    response = client.post("/upload", files={"file": ("a.png", io.BytesIO(_png_bytes()), "image/png")})
    assert response.status_code == 502
    assert "529" not in response.json()["detail"]  # ic hata ayrintisi istemciye sizdirilmaz


def test_upload_maps_store_unavailable_to_503(fake_store, upload_dir, monkeypatch):
    def _raise(image_path, store=None):
        raise doc_store.StoreUnavailableError("db kapali")

    monkeypatch.setattr(pipeline, "ingest_document", _raise)
    response = client.post("/upload", files={"file": ("a.png", io.BytesIO(_png_bytes()), "image/png")})
    assert response.status_code == 503
    assert "Veritabanı" in response.json()["detail"]


# --- API anahtari ---------------------------------------------------------------

@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "yanlis"}])
def test_protected_endpoints_require_valid_api_key(fake_store, monkeypatch, headers):
    monkeypatch.setenv("DOCURAG_API_KEY", "dogru-anahtar")
    monkeypatch.setattr(pipeline, "search_documents", lambda *a, **k: pytest.fail("arama cagrilmamali"))

    assert client.post("/ask", json={"question": "fatura tutari"}, headers=headers).status_code == 401
    assert client.post("/upload", files={"file": ("a.png", io.BytesIO(_png_bytes()), "image/png")}, headers=headers).status_code == 401
    assert client.get("/documents", headers=headers).status_code == 401
    assert client.get("/search", params={"q": "x"}, headers=headers).status_code == 401
    assert client.delete("/documents/a.png", headers=headers).status_code == 401


def test_correct_api_key_is_accepted(fake_store, monkeypatch, fake_llm_client):
    monkeypatch.setenv("DOCURAG_API_KEY", "dogru-anahtar")
    monkeypatch.setattr(pipeline, "search_documents", lambda *a, **k: CHUNKS)
    monkeypatch.setattr(answer, "get_llm_client", lambda: fake_llm_client([json.dumps({"sentences": []})]))

    response = client.post("/ask", json={"question": "fatura tutari"}, headers={"X-API-Key": "dogru-anahtar"})
    assert response.status_code == 200


# --- /ask ----------------------------------------------------------------------

def test_ask_returns_grounded_answer_with_sources(fake_store, monkeypatch, fake_llm_client):
    received = {}

    def _search(query, **kwargs):
        received.update(query=query, **kwargs)
        return CHUNKS

    llm_reply = json.dumps({"sentences": [
        {"text": "Fatura toplami 1.000 TL'dir.", "sources": [1]},
        {"text": "Kaynaksiz uydurma cumle.", "sources": []},
        {"text": "Olmayan kaynaga atif.", "sources": [7]},
    ]}, ensure_ascii=False)
    monkeypatch.setattr(pipeline, "search_documents", _search)
    monkeypatch.setattr(answer, "get_llm_client", lambda: fake_llm_client([llm_reply]))

    response = client.post("/ask", json={"question": "Fatura tutari ne?", "top_k": 3, "use_reranker": True})

    assert response.status_code == 200
    body = response.json()
    # _enforce_grounding: kaynaksiz ve gecersiz kaynakli cumleler elendi.
    assert body["sentences"] == [{"text": "Fatura toplami 1.000 TL'dir.", "sources": [1]}]
    assert body["answer"] == "Fatura toplami 1.000 TL'dir. [1]"
    assert body["grounded"] is True
    assert [s["no"] for s in body["sources"]] == [1, 2]
    assert [s["cited"] for s in body["sources"]] == [True, False]
    assert body["sources"][0]["source_doc"] == "fatura.png"
    assert received["query"] == "Fatura tutari ne?"
    assert received["top_k"] == 3
    assert received["use_reranker"] is True
    assert received["expand_query"] is False
    assert received["store"] is fake_store


def test_ask_without_grounded_sentences_says_so(fake_store, monkeypatch, fake_llm_client):
    monkeypatch.setattr(pipeline, "search_documents", lambda *a, **k: CHUNKS)
    monkeypatch.setattr(answer, "get_llm_client", lambda: fake_llm_client([json.dumps({"sentences": []})]))

    body = client.post("/ask", json={"question": "Ayin evresi nedir?"}).json()
    assert body["grounded"] is False
    assert body["answer"] == api.NOT_GROUNDED_MESSAGE
    assert all(s["cited"] is False for s in body["sources"])


def test_ask_returns_404_when_no_documents(fake_store, monkeypatch):
    def _raise(*a, **k):
        raise FileNotFoundError()

    monkeypatch.setattr(pipeline, "search_documents", _raise)
    response = client.post("/ask", json={"question": "fatura"})
    assert response.status_code == 404
    assert "/upload" in response.json()["detail"]


def test_ask_returns_502_when_llm_fails(fake_store, monkeypatch):
    class _BrokenClient:
        def generate_structured(self, **kwargs):
            raise RuntimeError("API zaman asimi")

    monkeypatch.setattr(pipeline, "search_documents", lambda *a, **k: CHUNKS)
    monkeypatch.setattr(answer, "get_llm_client", lambda: _BrokenClient())
    response = client.post("/ask", json={"question": "fatura"})
    assert response.status_code == 502


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "x" * 1001}, {"question": "fatura", "top_k": 0}, {"question": "fatura", "top_k": 50}])
def test_ask_validates_input(fake_store, payload):
    assert client.post("/ask", json=payload).status_code == 422


# --- Istek siniri ---------------------------------------------------------------

def test_ask_rate_limit_returns_429_with_turkish_message(fake_store, monkeypatch, fake_llm_client):
    monkeypatch.setenv("RATE_LIMIT_ASK", "2/minute")
    monkeypatch.setattr(pipeline, "search_documents", lambda *a, **k: CHUNKS)
    replies = [json.dumps({"sentences": []})] * 2
    monkeypatch.setattr(answer, "get_llm_client", lambda: fake_llm_client([replies.pop()]))

    statuses = [client.post("/ask", json={"question": "fatura"}).status_code for _ in range(3)]

    assert statuses == [200, 200, 429]
    last = client.post("/ask", json={"question": "fatura"})
    assert "Çok fazla istek" in last.json()["detail"]
    assert last.headers["Retry-After"] == "60"


def test_upload_rate_limit_is_separate_from_ask(fake_store, upload_dir, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_UPLOAD", "1/minute")
    monkeypatch.setattr(pipeline, "ingest_document", lambda image_path, store=None: INGEST_RESULT)

    first = client.post("/upload", files={"file": ("a.png", io.BytesIO(_png_bytes()), "image/png")})
    second = client.post("/upload", files={"file": ("a.png", io.BytesIO(_png_bytes()), "image/png")})
    assert (first.status_code, second.status_code) == (200, 429)

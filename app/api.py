"""DocuRAG REST servisi (DOC-30 FastAPI iskeleti + Asama 1: Deployment).

Streamlit uygulamasina (app/app.py) DOKUNMAZ ve ondan tamamen bagimsiz
calisir -- Streamlit hala src/ modullerini dogrudan import ediyor, bu dosya
AYNI src/ fonksiyonlarini (pipeline, answer, doc_store) saran, paralel bir
HTTP katmani. Calistirma:

    uvicorn app.api:app --reload          # yerel
    docker compose up                     # API + PostgreSQL/pgvector

Otomatik OpenAPI/Swagger dokumantasyonu /docs adresinde acilir.

Ana uc noktalar (Asama 1):
    POST /upload  -> belge gorselini dogrular, OCR->...->indeksleme zincirini calistirir
    POST /ask     -> hibrit arama + kaynak gosterimli cevap (answer._enforce_grounding)
    GET  /health  -> servis + veritabani durumu (Docker HEALTHCHECK kullanir)

Guvenlik/isletme katmani (hepsi .env ile ayarlanir, bkz. .env.example):
    - DOCURAG_API_KEY: tanimliysa /upload, /ask, /search ve /documents
      uc noktalari "X-API-Key" basligi ister (tanimli degilse acik -- yerel gelistirme).
    - MAX_UPLOAD_MB, RATE_LIMIT_ASK, RATE_LIMIT_UPLOAD, RATE_LIMIT_ENABLED.
"""
from __future__ import annotations

import logging
import os
import secrets
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import answer  # noqa: E402
import doc_store  # noqa: E402
import pipeline  # noqa: E402
import upload_guard  # noqa: E402
import vector_store  # noqa: E402

logger = logging.getLogger("docurag.api")

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(Path("data") / "raw_docs" / "uploads")))
API_VERSION = "1.1"

NO_DOCUMENTS_MESSAGE = "Henüz yüklenmiş belge yok. Önce POST /upload ile bir belge yükleyin."
NOT_GROUNDED_MESSAGE = "Yüklenen belgelerde bu soruya dayanak olacak bir bilgi bulunamadı."


# --- Ayarlar (her cagrida ortamdan okunur: testler monkeypatch.setenv ile degistirebilir) ---

def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "evet")


def max_upload_bytes() -> int:
    return int(float(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024)


def rate_limit_ask() -> str:
    return os.getenv("RATE_LIMIT_ASK", "20/minute")


def rate_limit_upload() -> str:
    return os.getenv("RATE_LIMIT_UPLOAD", "10/minute")


# --- Depo (FAISS ya da pgvector) -------------------------------------------

_store: doc_store.DocumentStore | None = None
_store_lock = threading.Lock()


def get_store() -> doc_store.DocumentStore:
    """Ayara gore depoyu ilk istekte bir kez kurar. Kurulum basarisizsa
    (orn. veritabani henuz acik degil) onbellege alinmaz, sonraki istek tekrar dener."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = doc_store.get_document_store()
                logger.info("Vektor deposu hazir: %s", _store.backend)
    return _store


@asynccontextmanager
async def _lifespan(app: FastAPI):
    if not os.getenv("DOCURAG_API_KEY"):
        logger.warning("DOCURAG_API_KEY tanimli degil: API anahtari korumasi KAPALI (sadece yerel gelistirme icin).")
    yield
    close = getattr(_store, "close", None)
    if callable(close):
        close()


app = FastAPI(
    title="DocuRAG API",
    description="Kurumsal belge zekasi: belge yukle, kaynak gosterimli soru sor.",
    version=API_VERSION,
    lifespan=_lifespan,
)


# --- Kimlik dogrulama: X-API-Key --------------------------------------------

# auto_error=False: anahtar yoksa FastAPI kendi 403'unu donmesin, asagidaki
# Turkce 401 mesaji donsun. Security(...) sayesinde /docs'ta "Authorize" dugmesi cikar.
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="DOCURAG_API_KEY degeri")


def require_api_key(x_api_key: str | None = Security(_api_key_header)) -> None:
    expected = os.getenv("DOCURAG_API_KEY")
    if not expected:
        return
    # compare_digest: karsilastirma suresi, anahtarin kacinci karakterde
    # farklilastigini sizdirmaz (timing attack savunmasi).
    if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik API anahtarı. 'X-API-Key' başlığını gönderin.")


# --- Istek sinirlama (rate limit) -------------------------------------------
# slowapi, IP basina sayac tutar. Sayaclar bellekte: tek sunucu kopyasi icin
# dogru, birden fazla kopyada Redis gibi ortak bir depo gerekir.
limiter = Limiter(key_func=get_remote_address, enabled=_env_bool("RATE_LIMIT_ENABLED", True))
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"detail": f"Çok fazla istek gönderdiniz (sınır: {exc.detail}). Lütfen biraz bekleyip tekrar deneyin."},
        headers={"Retry-After": "60"},
    )


@app.exception_handler(doc_store.StoreUnavailableError)
async def _store_unavailable_handler(request: Request, exc: doc_store.StoreUnavailableError) -> JSONResponse:
    logger.error("Depoya ulasilamiyor: %s", exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "Veritabanına şu an ulaşılamıyor. Lütfen biraz sonra tekrar deneyin."},
    )


# --- Middleware'ler ----------------------------------------------------------

_UPLOAD_PATHS = {"/upload", "/documents"}


@app.middleware("http")
async def _reject_oversized_uploads(request: Request, call_next):
    """Content-Length siniri asiyorsa govde HIC okunmadan 413 doner
    (dosyanin diske/bellege alinmasini beklemeden). Basligi olmayan
    istekler icin asil kontrol upload_guard.read_limited()'dadir."""
    if request.method == "POST" and request.url.path in _UPLOAD_PATHS:
        content_length = request.headers.get("content-length")
        # Multipart sarmalayicisi (sinirlar, basliklar) icin kucuk bir pay birakilir.
        if content_length and content_length.isdigit() and int(content_length) > max_upload_bytes() + 64 * 1024:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Dosya çok büyük. En fazla {max_upload_bytes() / (1024 * 1024):.0f} MB yükleyebilirsiniz."},
            )
    return await call_next(request)


# Gozlemlenebilirlik (DOC-30 Oncelik 3'un devami): her istegin sayisi ve
# suresi /metrics uzerinden Prometheus/Grafana ile kazinabilir. Label icin RAW
# `request.url.path` yerine ROUTE PATTERN'i (orn. "/documents/{source_doc}")
# kullaniyoruz -- aksi halde her farkli belge adi ayri bir metrik serisi acar
# ve cardinality patlar.
REQUEST_COUNT = Counter(
    "docurag_api_requests_total", "Toplam HTTP istek sayisi", ["method", "endpoint", "status_code"],
)
REQUEST_DURATION = Histogram(
    "docurag_api_request_duration_seconds", "HTTP istek suresi (saniye)", ["method", "endpoint"],
)


@app.middleware("http")
async def _prometheus_metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start

    route = request.scope.get("route")
    endpoint = route.path if route is not None else request.url.path
    REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=response.status_code).inc()
    REQUEST_DURATION.labels(method=request.method, endpoint=endpoint).observe(duration)
    return response


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus'un kazidigi metrik snapshot'i (istek sayisi + gecikme histogrami)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- Semalar -----------------------------------------------------------------

class ClassificationResponse(BaseModel):
    siniflar: list[str] = []
    guven: float | None = None
    etiketler: list[str] = []
    human_review: bool = True


class FieldsResponse(BaseModel):
    tarih: str | None = None
    tutar: str | None = None
    taraflar: list[str] = []
    belge_no: str | None = None
    konu: str | None = None


class DocumentIngestResponse(BaseModel):
    source_doc: str
    num_chunks: int
    classification: ClassificationResponse
    fields: FieldsResponse = FieldsResponse()


class SearchResultItem(BaseModel):
    score: float
    score_type: str = "cosine"
    text: str
    source_doc: str
    siniflar: list[str] = []
    guven: float | None = None
    etiketler: list[str] = []
    human_review: bool = False


class DocumentSummary(BaseModel):
    source_doc: str
    siniflar: list[str] = []
    guven: float | None = None
    human_review: bool = False
    ingested_at: str | None = None
    chunk_count: int


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000, description="Belgelere sorulacak soru.")
    top_k: int = Field(default=5, ge=1, le=20, description="Cevap icin kullanilacak en fazla kaynak parca sayisi.")
    use_reranker: bool = Field(default=False, description="Cross-encoder ile yeniden siralama (daha isabetli, daha yavas).")
    expand_query: bool = Field(default=False, description="HyDE sorgu genisletme (ek bir LLM cagrisi).")


class AnswerSentence(BaseModel):
    text: str
    sources: list[int] = Field(description="Cumlenin dayandigi kaynaklarin 'no' degerleri.")


class AnswerSource(BaseModel):
    no: int
    source_doc: str
    text: str
    score: float
    score_type: str
    rerank_score: float | None = None
    cited: bool = Field(description="Cevaptaki en az bir cumle bu kaynaga dayaniyorsa True.")


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool = Field(description="Cevap en az bir dogrulanmis kaynaga dayaniyorsa True.")
    sentences: list[AnswerSentence]
    sources: list[AnswerSource]


class HealthResponse(BaseModel):
    status: str
    version: str
    vector_backend: str
    database: str
    auth_enabled: bool


# --- Yardimcilar -------------------------------------------------------------

def _ingest_upload(upload: UploadFile, store: doc_store.DocumentStore) -> DocumentIngestResponse:
    try:
        data, safe_name = upload_guard.validate_image_upload(upload.file, upload.filename, max_upload_bytes())
    except upload_guard.UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Her yukleme kendi rastgele klasorune yazilir: ayni adli iki dosya
    # birbirini ezmez, kullanici adi ile klasor disina cikilamaz. Belgenin
    # adi (source_doc) temizlenmis orijinal ad olarak kalir.
    dest_dir = UPLOAD_DIR / uuid.uuid4().hex
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / safe_name
    dest_path.write_bytes(data)

    try:
        result = pipeline.ingest_document(str(dest_path), store=store)
    except doc_store.StoreUnavailableError:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Belge işlenemedi: {exc}") from exc
    except Exception as exc:
        logger.exception("ingest_document basarisiz: %s", safe_name)
        raise HTTPException(
            status_code=502,
            detail="Belge işlenemedi: OCR veya dil modeli servisine ulaşılamadı. Lütfen tekrar deneyin.",
        ) from exc

    return DocumentIngestResponse(**result)


# --- Uc noktalar ---------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health(response: Response) -> HealthResponse:
    """Servis ayakta mi, veritabanina ulasilabiliyor mu? (LLM'i cagirmaz, ucretsizdir.)"""
    backend = "bilinmiyor"
    try:
        info = get_store().health()
        backend = info.get("vector_backend", backend)
        database = info.get("database", "bilinmiyor")
    except doc_store.StoreUnavailableError:
        backend, database = doc_store.resolve_backend(), "erisilemiyor"

    status = "degraded" if database == "erisilemiyor" else "ok"
    if status != "ok":
        response.status_code = 503
    return HealthResponse(
        status=status, version=API_VERSION, vector_backend=backend, database=database,
        auth_enabled=bool(os.getenv("DOCURAG_API_KEY")),
    )


@app.post("/upload", response_model=DocumentIngestResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(rate_limit_upload)
def upload(request: Request, file: UploadFile, store: doc_store.DocumentStore = Depends(get_store)) -> DocumentIngestResponse:
    """Bir belge gorseli (PNG/JPEG/WEBP/GIF) yukler ve isler:
    OCR -> chunking -> siniflandirma + alan cikarimi -> embedding -> indeksleme.

    Ayni adla tekrar yuklenen belge (pgvector modunda) eskisinin yerine gecer."""
    return _ingest_upload(file, store)


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
@limiter.limit(rate_limit_ask)
def ask(request: Request, body: AskRequest, store: doc_store.DocumentStore = Depends(get_store)) -> AskResponse:
    """Belgelere soru sorar. Cevaptaki her cumle en az bir kaynaga dayanmak
    zorundadir; dayanaksiz cumleler backend'de elenir (answer._enforce_grounding)."""
    try:
        chunks = pipeline.search_documents(
            body.question, top_k=body.top_k, use_reranker=body.use_reranker,
            expand_query=body.expand_query, store=store,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=NO_DOCUMENTS_MESSAGE) from exc
    except doc_store.StoreUnavailableError:
        raise
    except Exception as exc:
        logger.exception("search_documents basarisiz: soru=%r", body.question)
        raise HTTPException(status_code=502, detail="Arama sırasında bir hata oluştu. Lütfen tekrar deneyin.") from exc

    try:
        result = answer.generate_grounded_answer(body.question, chunks)
    except Exception as exc:
        logger.exception("generate_grounded_answer basarisiz: soru=%r", body.question)
        raise HTTPException(
            status_code=502, detail="Cevap üretilemedi: dil modeli servisine ulaşılamadı. Lütfen tekrar deneyin.",
        ) from exc

    sentences = result["sentences"]
    cited = {no for sentence in sentences for no in sentence["sources"]}
    sources = [
        AnswerSource(
            no=no,
            source_doc=chunk.get("source_doc", "bilinmiyor"),
            text=chunk.get("text", ""),
            score=chunk.get("score", 0.0),
            score_type=chunk.get("score_type", "cosine"),
            rerank_score=chunk.get("rerank_score"),
            cited=no in cited,
        )
        for no, chunk in enumerate(result["chunks"], start=1)
    ]
    answer_text = " ".join(
        f"{s['text']} [{', '.join(str(n) for n in s['sources'])}]" for s in sentences
    ) or NOT_GROUNDED_MESSAGE

    return AskResponse(
        question=body.question, answer=answer_text, grounded=result["grounded"],
        sentences=[AnswerSentence(**s) for s in sentences], sources=sources,
    )


@app.post(
    "/documents", response_model=DocumentIngestResponse, dependencies=[Depends(require_api_key)],
    deprecated=True,
)
@limiter.limit(rate_limit_upload)
def ingest_document(request: Request, image: UploadFile, store: doc_store.DocumentStore = Depends(get_store)) -> DocumentIngestResponse:
    """Eski yukleme ucu (geriye donuk uyumluluk icin). Yeni istemciler POST /upload kullanmali.
    /upload ile ayni dogrulamalardan gecer."""
    return _ingest_upload(image, store)


@app.get("/search", response_model=list[SearchResultItem], dependencies=[Depends(require_api_key)])
@limiter.limit(rate_limit_ask)
def search(
    request: Request,
    q: str,
    top_k: int = 5,
    use_hybrid: bool = True,
    use_reranker: bool = False,
    expand_query: bool = False,
    store: doc_store.DocumentStore = Depends(get_store),
) -> list[SearchResultItem]:
    """Dogal dil sorgusuyla semantik arama yapar (pipeline.search_documents), cevap uretmez.

    use_hybrid=True (varsayilan): dense+BM25 RRF fusion. False: eski salt-dense davranis.
    use_reranker=True: RRF sonrasi cross-encoder ile yeniden siralama (daha yavas).
    expand_query=True: HyDE ile sorgu genisletme. NOT: cok-turlu (multi-turn) baglam
    yogunlastirma REST API'de desteklenmiyor -- bu stateless bir servis, konusma
    gecmisini tutmak/gondermek istemcinin sorumlulugunda (bkz. Streamlit'teki
    session_state["conversation_history"], app/views/search.py)."""
    try:
        results = pipeline.search_documents(
            q, top_k=top_k, use_hybrid=use_hybrid, use_reranker=use_reranker, expand_query=expand_query,
            store=store,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Henuz indekslenmis belge yok.")
    return [SearchResultItem(**r) for r in results]


@app.get("/documents", response_model=list[DocumentSummary], dependencies=[Depends(require_api_key)])
def list_documents(store: doc_store.DocumentStore = Depends(get_store)) -> list[DocumentSummary]:
    """Indekslenen tum belgelerin envanterini dondurur (vector_store.group_latest_by_source_doc)."""
    try:
        _, metadata = store.load()
    except FileNotFoundError:
        return []

    documents = vector_store.group_latest_by_source_doc(metadata)
    chunk_counts: dict[str, int] = {}
    for m in metadata.values():
        doc = m.get("source_doc", "bilinmiyor")
        chunk_counts[doc] = chunk_counts.get(doc, 0) + 1

    return [
        DocumentSummary(
            source_doc=doc,
            siniflar=info.get("siniflar", []),
            guven=info.get("guven"),
            human_review=info.get("human_review", False),
            ingested_at=info.get("ingested_at"),
            chunk_count=chunk_counts.get(doc, 0),
        )
        for doc, info in documents.items()
    ]


@app.delete("/documents/{source_doc}", dependencies=[Depends(require_api_key)])
def delete_document(source_doc: str, store: doc_store.DocumentStore = Depends(get_store)) -> dict:
    """Bir belgeye ait tum vektorleri/metadata'yi siler (FAISS: index'i yeniden
    kurmadan remove_ids; pgvector: ON DELETE CASCADE)."""
    try:
        deleted = store.delete_document(source_doc)
    except FileNotFoundError:
        deleted = False
    if not deleted:
        raise HTTPException(status_code=404, detail=f"'{source_doc}' bulunamadi.")
    return {"source_doc": source_doc, "deleted": True}

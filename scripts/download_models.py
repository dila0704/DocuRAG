"""Docker imaji olusturulurken (docker build) modelleri onceden indirir.

Boylece konteyner calisirken internetten model indirmez: ilk istek yavas
olmaz, Hugging Face erisilemese bile servis acilir. Model adlari koddan
okunur (src/embedder.py, src/retrieval.py), burada tekrar yazilmaz.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import tiktoken  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

import embedder  # noqa: E402
import retrieval  # noqa: E402

print(f"Embedding modeli: {embedder.DEFAULT_MODEL_NAME}")
SentenceTransformer(embedder.DEFAULT_MODEL_NAME)

print(f"Reranker (cross-encoder): {retrieval.DEFAULT_RERANK_MODEL}")
AutoTokenizer.from_pretrained(retrieval.DEFAULT_RERANK_MODEL)
AutoModelForSequenceClassification.from_pretrained(retrieval.DEFAULT_RERANK_MODEL)

print("tiktoken: cl100k_base")
tiktoken.get_encoding("cl100k_base")
print("Modeller hazir.")

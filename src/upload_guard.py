"""
Yuklenen dosyalar icin guvenlik kontrolleri (Asama 1: Deployment).

Uc sorun cozulur:
  1. Tur: uzantiya/Content-Type'a guvenilmez (ikisi de istemcinin beyanidir);
     dosyanin ilk byte'larina ("magic bytes") bakilir, ardindan Pillow ile
     gorselin gercekten acilabildigi dogrulanir.
  2. Boyut: dosya parca parca okunur, sinir asilir asilmaz durulur -- 2 GB'lik
     bir dosya bellege tamamen alinmaz.
  3. Dosya adi: "../../etc/passwd" gibi adlar klasor disina yazmaya calisir
     (path traversal). Ad, guvenli karakterlere indirgenir.

OCR modulu (src/ocr.py) sadece gorsel kabul ettigi icin izin verilen turler
onunla ayni: PNG, JPEG, WEBP, GIF.
"""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import BinaryIO

_READ_CHUNK_BYTES = 1024 * 1024
_MAX_FILENAME_LEN = 100
_UNSAFE_CHARS = re.compile(r"[^\w.\- ]+", re.UNICODE)


@dataclass(frozen=True)
class ImageKind:
    name: str
    extension: str
    media_type: str


PNG = ImageKind("PNG", ".png", "image/png")
JPEG = ImageKind("JPEG", ".jpg", "image/jpeg")
WEBP = ImageKind("WEBP", ".webp", "image/webp")
GIF = ImageKind("GIF", ".gif", "image/gif")

ALLOWED_KINDS = (PNG, JPEG, WEBP, GIF)
_ALLOWED_EXTENSIONS = {".png": PNG, ".jpg": JPEG, ".jpeg": JPEG, ".webp": WEBP, ".gif": GIF}


class UploadRejected(ValueError):
    """Dosya reddedildi. status_code, API'nin donecegi HTTP kodudur."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def allowed_types_text() -> str:
    return ", ".join(kind.name for kind in ALLOWED_KINDS)


def read_limited(stream: BinaryIO, max_bytes: int) -> bytes:
    """stream'i en fazla max_bytes okur; daha buyukse 413 ile reddeder."""
    buffer = io.BytesIO()
    while True:
        part = stream.read(_READ_CHUNK_BYTES)
        if not part:
            break
        buffer.write(part)
        if buffer.tell() > max_bytes:
            raise UploadRejected(
                f"Dosya çok büyük. En fazla {max_bytes / (1024 * 1024):.0f} MB yükleyebilirsiniz.", 413,
            )
    data = buffer.getvalue()
    if not data:
        raise UploadRejected("Dosya boş.", 400)
    return data


def detect_image_kind(data: bytes) -> ImageKind | None:
    """Ilk byte'lara bakarak gorsel turunu bulur; desteklenmiyorsa None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return PNG
    if data.startswith(b"\xff\xd8\xff"):
        return JPEG
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return WEBP
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return GIF
    return None


def verify_image(data: bytes) -> None:
    """Pillow ile dosyanin gercekten cozulebilen bir gorsel oldugunu dogrular
    (sadece basligi dogru, govdesi bozuk/zararli dosyalari eler). Pillow'un
    kendi "decompression bomb" korumasi da burada devreye girer."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
    except Exception as exc:  # Pillow pek cok farkli hata sinifi firlatabiliyor
        raise UploadRejected("Dosya bozuk ya da okunabilir bir görsel değil.", 415) from exc


def safe_filename(original: str | None, kind: ImageKind) -> str:
    """Klasor bilgisini atar, guvensiz karakterleri '_' yapar, uzantiyi
    gercek turle eslestirir (OCR, medya turunu uzantidan okuyor)."""
    name = (original or "").replace("\\", "/").split("/")[-1]
    stem, ext = os.path.splitext(name)
    stem = _UNSAFE_CHARS.sub("_", stem).strip(" ._") or "belge"
    stem = stem[:_MAX_FILENAME_LEN]
    if _ALLOWED_EXTENSIONS.get(ext.lower()) is not kind:
        ext = kind.extension
    return stem + ext.lower()


def validate_image_upload(stream: BinaryIO, filename: str | None, max_bytes: int) -> tuple[bytes, str]:
    """Tum kontrolleri sirayla uygular. (dosya_icerigi, guvenli_ad) dondurur."""
    data = read_limited(stream, max_bytes)
    kind = detect_image_kind(data)
    if kind is None:
        raise UploadRejected(f"Desteklenmeyen dosya türü. Kabul edilenler: {allowed_types_text()}.", 415)
    verify_image(data)
    return data, safe_filename(filename, kind)

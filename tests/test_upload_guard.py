import io

import pytest
from PIL import Image

import upload_guard


def _image_bytes(fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "fmt, expected",
    [("PNG", upload_guard.PNG), ("JPEG", upload_guard.JPEG), ("WEBP", upload_guard.WEBP), ("GIF", upload_guard.GIF)],
)
def test_detect_image_kind_recognizes_real_images(fmt, expected):
    assert upload_guard.detect_image_kind(_image_bytes(fmt)) is expected


@pytest.mark.parametrize("data", [b"%PDF-1.7 ...", b"MZ\x90\x00 exe", b"duz metin", b"RIFF\x00\x00\x00\x00WAVE"])
def test_detect_image_kind_rejects_non_images(data):
    assert upload_guard.detect_image_kind(data) is None


def test_validate_rejects_exe_renamed_to_png():
    # Uzanti .png ama icerik bir Windows calistirilabilir dosyasi.
    with pytest.raises(upload_guard.UploadRejected) as exc_info:
        upload_guard.validate_image_upload(io.BytesIO(b"MZ\x90\x00" + b"\x00" * 100), "fatura.png", 1024 * 1024)
    assert exc_info.value.status_code == 415
    assert "PNG" in str(exc_info.value)


def test_validate_rejects_corrupt_image_with_valid_header():
    corrupt = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    with pytest.raises(upload_guard.UploadRejected) as exc_info:
        upload_guard.validate_image_upload(io.BytesIO(corrupt), "a.png", 1024 * 1024)
    assert exc_info.value.status_code == 415


def test_read_limited_rejects_oversized_stream_with_413():
    with pytest.raises(upload_guard.UploadRejected) as exc_info:
        upload_guard.read_limited(io.BytesIO(b"x" * 2048), max_bytes=1024)
    assert exc_info.value.status_code == 413


def test_read_limited_accepts_exact_limit_and_rejects_empty():
    assert upload_guard.read_limited(io.BytesIO(b"x" * 1024), max_bytes=1024) == b"x" * 1024
    with pytest.raises(upload_guard.UploadRejected) as exc_info:
        upload_guard.read_limited(io.BytesIO(b""), max_bytes=1024)
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "original, expected",
    [
        ("../../etc/passwd.png", "passwd.png"),
        ("..\\..\\windows\\fatura.png", "fatura.png"),
        ("Fatura Ocak 2026.PNG", "Fatura Ocak 2026.png"),
        ("şirket_sözleşme.png", "şirket_sözleşme.png"),
        ("a;rm -rf $(x).png", "a_rm -rf _x.png"),
        ("", "belge.png"),
        (None, "belge.png"),
        ("....png", "png.png"),
    ],
)
def test_safe_filename_strips_paths_and_unsafe_chars(original, expected):
    assert upload_guard.safe_filename(original, upload_guard.PNG) == expected


def test_safe_filename_fixes_extension_to_match_real_type():
    # Icerik JPEG ise uzanti .png kalmamali (OCR medya turunu uzantidan okuyor).
    assert upload_guard.safe_filename("tarama.png", upload_guard.JPEG) == "tarama.jpg"
    assert upload_guard.safe_filename("tarama.jpeg", upload_guard.JPEG) == "tarama.jpeg"


def test_safe_filename_limits_length():
    name = upload_guard.safe_filename("a" * 500 + ".png", upload_guard.PNG)
    assert len(name) <= 104


def test_validate_returns_bytes_and_safe_name():
    data = _image_bytes("PNG")
    content, name = upload_guard.validate_image_upload(io.BytesIO(data), "../x.png", 1024 * 1024)
    assert content == data
    assert name == "x.png"

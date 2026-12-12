"""Turn an uploaded bill (image or PDF) into base64 images for a vision LLM."""
from __future__ import annotations

import base64
import io
import mimetypes
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
MAX_SIDE = 2000  # px; big phone photos are downscaled to save tokens


@dataclass
class PageImage:
    mime: str
    b64: str

    @property
    def data_url(self) -> str:
        return f"data:{self.mime};base64,{self.b64}"


def _image_to_page(img: Image.Image) -> PageImage:
    img = ImageOps.exif_transpose(img)  # fix sideways phone photos
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return PageImage("image/jpeg", base64.b64encode(buf.getvalue()).decode())


def load_document(source: str | Path | bytes, filename: str | None = None, max_pdf_pages: int = 5) -> list[PageImage]:
    """Accepts a file path, or raw bytes + filename (e.g. from Streamlit's uploader)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = path.read_bytes()
        filename = filename or path.name
    else:
        data = source
        if not filename:
            raise ValueError("filename is required when passing raw bytes")

    ext = Path(filename).suffix.lower()
    if ext == ".pdf" or data[:4] == b"%PDF":
        import pymupdf as fitz

        pages: list[PageImage] = []
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.page_count == 0:
                raise ValueError(f"{filename}: PDF has no pages")
            for page in list(doc)[:max_pdf_pages]:
                pix = page.get_pixmap(dpi=200)
                pages.append(_image_to_page(Image.open(io.BytesIO(pix.tobytes("png")))))
        return pages

    if ext in IMAGE_TYPES or (mimetypes.guess_type(filename)[0] or "").startswith("image/"):
        try:
            return [_image_to_page(Image.open(io.BytesIO(data)))]
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"{filename}: could not open image ({e})") from e

    raise ValueError(f"{filename}: unsupported file type {ext!r}. Use JPG, PNG, WEBP or PDF.")

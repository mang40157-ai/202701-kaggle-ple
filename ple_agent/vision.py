"""Renders a drawing, a figure or a scanned page so the model can look at it.

Task folders carry image-only PDFs and PNG sheets. Text extraction returns nothing for
those, and the values on them were missing from every deliverable. The picture is rendered
here, in the serve container, so it works whatever the task container has installed.
"""

from __future__ import annotations

import base64
import io

MAX_SIDE = 1600
MIN_SIDE = 900          # a small crop is enlarged to this, so fine print stays legible
MAX_PNG_BYTES = 2_000_000
PDF_MAX_SCALE = 8.0
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"})
REMOVED_NOTE = ("[picture removed: the model endpoint does not accept pictures. "
                "Read the file with code instead.]")


class VisionError(ValueError):
    pass


def _region(value) -> tuple[float, float, float, float] | None:
    if value in (None, [], ""):
        return None
    try:
        left, top, right, bottom = (float(v) for v in value)
    except (TypeError, ValueError):
        raise VisionError("region must be four numbers: [left, top, right, bottom]") from None
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise VisionError("region values are fractions from 0 to 1, with left < right and top < bottom")
    return left, top, right, bottom


def render(data: bytes, page: int = 1, region=None) -> dict:
    """Returns {"data_uri", "width", "height", "pages"} for an image or one PDF page."""
    from PIL import Image, ImageSequence

    box = _region(region)
    page = int(page or 1)
    if data[:1024].lstrip().startswith(b"%PDF-"):
        picture, pages = _pdf_page(data, page, box)
    else:
        try:
            source = Image.open(io.BytesIO(data))
            pages = getattr(source, "n_frames", 1)
        except Exception as exc:
            raise VisionError(f"not an image or a PDF this tool can open ({type(exc).__name__})") from None
        if not 1 <= page <= pages:
            raise VisionError(f"page {page} does not exist: the file has {pages}")
        picture = next(f.copy() for n, f in enumerate(ImageSequence.Iterator(source), 1) if n == page)
        if box:
            w, h = picture.size
            picture = picture.crop((int(box[0] * w), int(box[1] * h),
                                    max(int(box[0] * w) + 1, int(box[2] * w)),
                                    max(int(box[1] * h) + 1, int(box[3] * h))))
    if picture.mode not in ("RGB", "L"):
        flat = Image.new("RGB", picture.size, "white")
        rgba = picture.convert("RGBA")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        picture = flat
    side = max(picture.size)
    target = MAX_SIDE if side > MAX_SIDE else MIN_SIDE if side < MIN_SIDE else side
    if target != side:
        picture = picture.resize(tuple(max(1, round(v * target / side)) for v in picture.size),
                                 Image.LANCZOS)
    out, kind = io.BytesIO(), "png"
    picture.save(out, "PNG", optimize=True)
    if out.tell() > MAX_PNG_BYTES:
        out, kind = io.BytesIO(), "jpeg"
        picture.convert("RGB").save(out, "JPEG", quality=85)
    return {"data_uri": f"data:image/{kind};base64," + base64.b64encode(out.getvalue()).decode("ascii"),
            "width": picture.width, "height": picture.height, "pages": pages}


def _pdf_page(data: bytes, page: int, box):
    import pypdfium2

    try:
        document = pypdfium2.PdfDocument(data)
    except Exception as exc:
        raise VisionError(f"the PDF does not open ({type(exc).__name__})") from None
    try:
        pages = len(document)
        if not 1 <= page <= pages:
            raise VisionError(f"page {page} does not exist: the file has {pages}")
        sheet = document[page - 1]
        width, height = sheet.get_size()
        crop, shown = (0, 0, 0, 0), max(width, height)
        if box:
            left, top, right, bottom = box
            crop = (left * width, (1 - bottom) * height, (1 - right) * width, top * height)
            shown = max((right - left) * width, (bottom - top) * height)
        scale = min(PDF_MAX_SCALE, MAX_SIDE / max(1.0, shown))
        return sheet.render(scale=scale, crop=crop).to_pil(), pages
    finally:
        document.close()


def strip_images(messages: list[dict]) -> int:
    """Replaces every picture in the history with a line of text; returns how many went."""
    removed = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        texts = [part.get("text", "") for part in content if part.get("type") == "text"]
        removed += sum(part.get("type") == "image_url" for part in content)
        message["content"] = "\n".join([t for t in texts if t] + [REMOVED_NOTE])
    return removed

"""The sample prediction images: which validation frames to show, and the boxes drawn on them.

Nothing here knows a training framework: an adapter asks its model for the boxes and passes them in. The drawing uses
Pillow and the DejaVu font that ships inside matplotlib, so it never downloads a font. Pillow is imported only when a
frame is drawn.
"""

from __future__ import annotations

import io
import unicodedata
from functools import lru_cache
from pathlib import Path

from cvf_core.domain.training_results import MAX_PREDICTION_BYTES, MAX_PREDICTIONS

# Predictions below this confidence are not drawn (the contract's help text says 25%).
CONFIDENCE = 0.25
# Beside the result documents: ``predictions/<n>.jpg``.
FOLDER = "predictions"
MAX_SIDE = 1280
# No further frame is started after this long; the frames already drawn are published.
TIME_BUDGET_SECONDS = 60
# Tried in order until the file is small enough.
QUALITIES = (80, 70, 60, 50, 40, 30)
MAX_LABEL = 40
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_COLOURS = (
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (0, 128, 128), (240, 50, 230), (128, 128, 0), (170, 110, 40), (0, 0, 128),
)


def sample_frames(validation: str | Path | list, training: str | Path | list, limit: int = MAX_PREDICTIONS) -> list[Path]:
    """Up to ``limit`` images spread evenly over the sorted validation images the model did not train on.

    Both arguments are a folder or a list of folders. A validation image is dropped when a training image has the same
    name relative to its folder (the split of a single labelled frame, or a version whose two sets overlap).
    """
    trained_on = {name for name, _ in _images(training)}
    images = sorted(path for name, path in _images(validation) if name not in trained_on)
    if len(images) <= limit:
        return images
    return [images[round(i * (len(images) - 1) / (limit - 1))] for i in range(limit)]


def _images(folders: str | Path | list) -> list[tuple[str, Path]]:
    """Every image under the folder or folders, with its name relative to its folder."""
    return [
        (path.relative_to(folder).as_posix(), path)
        for folder in map(Path, folders if isinstance(folders, list) else [folders])
        for path in folder.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    ]


def annotated_jpeg(image, boxes: list[tuple[int, list[tuple[float, float]]]], class_names: list[str]) -> bytes | None:
    """``image`` (a Pillow image) with each box and its class name, as a JPEG within the size limits.

    A box is its class id and its corners in the image's own pixels. The picture is shrunk to at most ``MAX_SIDE`` on
    its long side (never enlarged). Returns None when even the lowest quality is over ``MAX_PREDICTION_BYTES``.
    """
    from PIL import ImageDraw

    picture, scale = _shrunk(image)
    draw = ImageDraw.Draw(picture)
    line = max(2, round(max(picture.size) / 400))
    font = _font(max(12, round(max(picture.size) / 55)))

    labels = []
    for class_id, corners in boxes:
        colour = _COLOURS[class_id % len(_COLOURS)]
        points = [(x * scale, y * scale) for x, y in corners]
        # A white edge around the colour keeps the box visible on an object of the same colour.
        draw.line([*points, points[0]], fill=(255, 255, 255), width=line + 2, joint="curve")
        draw.line([*points, points[0]], fill=colour, width=line, joint="curve")
        labels.append((min(y for _, y in points), min(x for x, _ in points), _label(class_id, class_names), colour))
    # Names go on after every box, so no box runs through a name.
    for top, left, text, colour in labels:
        box = draw.textbbox((0, 0), text, font=font)
        width, height = box[2] - box[0] + 2 * line, box[3] - box[1] + 2 * line
        x = max(0, min(left, picture.width - width))
        # Above the box; inside it when the box starts at the top of the picture.
        y = top - height if top >= height else max(0, min(top, picture.height - height))
        draw.rectangle([x, y, x + width, y + height], fill=colour)
        draw.text((x + line - box[0], y + line - box[1]), text, font=font, fill=(255, 255, 255))

    return _encode_jpeg(picture)


def clean_jpeg(image) -> bytes | None:
    """``image`` (a Pillow image) as a JPEG within the size limits, with nothing drawn on it.

    The picture is shrunk to at most ``MAX_SIDE`` on its long side (never enlarged), exactly as ``annotated_jpeg``
    shrinks it, so the written file's pixel size is the same. Returns None when even the lowest quality is over
    ``MAX_PREDICTION_BYTES``.
    """
    picture, _ = _shrunk(image)
    return _encode_jpeg(picture)


def _shrunk(image):
    """``image`` as an RGB picture at most ``MAX_SIDE`` on its long side (never enlarged), and the scale applied."""
    from PIL import Image

    scale = min(1.0, MAX_SIDE / max(image.size))
    picture = image.convert("RGB")
    if scale < 1.0:
        size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
        picture = picture.resize(size, Image.LANCZOS)
    return picture, scale


def _encode_jpeg(picture) -> bytes | None:
    """``picture`` as a JPEG, lowering the quality until it fits the size limit; None when none fits."""
    for quality in QUALITIES:
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=quality)
        if buffer.tell() <= MAX_PREDICTION_BYTES:
            return buffer.getvalue()
    return None


def _label(class_id: int, class_names: list[str]) -> str:
    """The class name, or ``class <id>`` when there is no name or the font cannot write it."""
    name = class_names[class_id].strip() if 0 <= class_id < len(class_names) else ""
    if not name or not _can_write(name):
        return f"class {class_id}"
    return name if len(name) <= MAX_LABEL else f"{name[:MAX_LABEL - 3]}..."


def _can_write(text: str) -> bool:
    """Whether every character has a glyph and, for right-to-left text, Pillow can lay it out."""
    if any(unicodedata.bidirectional(char) in ("R", "AL") for char in text):
        from PIL import features

        if not features.check("raqm"):
            return False
    covered = _covered_characters()
    return all(char.isspace() or ord(char) in covered for char in text)


@lru_cache(maxsize=1)
def _font_file() -> str | None:
    try:
        import matplotlib
    except ImportError:
        return None
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    return str(path) if path.is_file() else None


@lru_cache(maxsize=1)
def _covered_characters() -> frozenset[int]:
    """The code points the font has glyphs for; plain ASCII when only Pillow's built-in font is there."""
    path = _font_file()
    if path is None:
        return frozenset(range(32, 127))
    from matplotlib.ft2font import FT2Font

    return frozenset(FT2Font(path).get_charmap())


def _font(size: int):
    from PIL import ImageFont

    path = _font_file()
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)

"""Validate and decode images entirely in memory."""

import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app import settings

FORMATS = ("JPEG", "PNG", "WEBP")
ORIENTATION = 0x0112


class BadImage(ValueError):
    """A rejected image; `status` and `code` are passed through to the API response as they are."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def read_image(data: bytes) -> tuple[Image.Image, tuple[int, int]]:
    """Return (downscaled RGB image without metadata, original size after EXIF rotation)."""
    if len(data) > settings.MAX_BYTES:
        raise BadImage(413, "too_large", settings.TOO_LARGE)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=FORMATS)  # type from the content, not the file name
            if img.width * img.height > settings.MAX_PIXELS:
                raise BadImage(413, "too_many_pixels", "The image resolution is too large.")
            size = img.size  # recorded before draft(), which changes img.size
            if img.getexif().get(ORIENTATION) in (5, 6, 7, 8):
                size = size[::-1]
            img.draft("RGB", (settings.MAX_SIDE, settings.MAX_SIDE))
            img = ImageOps.exif_transpose(img)
            img.load()
    except BadImage:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise BadImage(415, "not_an_image", "The file must be a JPEG, PNG, or WebP image.") from None
    except (OSError, ValueError, SyntaxError):
        raise BadImage(422, "corrupt_image", "The image is damaged or incomplete.") from None
    img = img.convert("RGB")
    img.thumbnail((settings.MAX_SIDE, settings.MAX_SIDE), Image.Resampling.BILINEAR)
    clean = Image.new("RGB", img.size)  # copy pixels only: EXIF and location are left behind
    clean.paste(img)
    return clean, size

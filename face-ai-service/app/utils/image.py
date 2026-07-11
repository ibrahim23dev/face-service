"""
Image Utilities.

All image processing happens in-memory.
No images are ever written to disk or logged.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from app.config.settings import get_settings

settings = get_settings()

# Supported MIME types
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}


class ImageDecodeError(Exception):
    """Raised when raw bytes cannot be decoded as a valid image."""


class ImageTooLargeError(Exception):
    """Raised when the image exceeds the configured size limit."""


class UnsupportedFormatError(Exception):
    """Raised when the image content-type is not in the allow-list."""


def validate_content_type(content_type: str | None) -> None:
    """
    Raise UnsupportedFormatError if the MIME type is not allowed.

    Args:
        content_type: The value of the multipart file's content_type field.

    Raises:
        UnsupportedFormatError
    """
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedFormatError(
            f"Unsupported image format '{content_type}'. "
            f"Allowed formats: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}"
        )


def validate_image_size(data: bytes) -> None:
    """
    Raise ImageTooLargeError if the raw byte size exceeds the limit.

    Args:
        data: Raw image bytes.

    Raises:
        ImageTooLargeError
    """
    limit = settings.max_image_size_bytes
    if len(data) > limit:
        raise ImageTooLargeError(
            f"Image size {len(data):,} bytes exceeds the maximum "
            f"allowed {limit:,} bytes ({settings.max_image_size_mb} MB)."
        )


def decode_image_bytes(data: bytes) -> np.ndarray:
    """
    Decode raw image bytes into an OpenCV BGR numpy array.

    The image is NOT saved to disk at any point.

    Args:
        data: Raw image bytes (JPEG, PNG, WebP, BMP).

    Returns:
        np.ndarray: HxWx3 BGR image array.

    Raises:
        ImageDecodeError: If the bytes cannot be decoded as an image.
    """
    try:
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageDecodeError("cv2.imdecode returned None — invalid or corrupt image data.")
        return img
    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError(f"Failed to decode image: {exc}") from exc


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert a BGR OpenCV image to RGB."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    """Convert an RGB image to BGR."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def validate_image_resolution(img: np.ndarray) -> None:
    """
    Raise ValueError if the image is smaller than the configured minimums.

    Args:
        img: HxWx3 image array.

    Raises:
        ValueError
    """
    h, w = img.shape[:2]
    if w < settings.min_image_width or h < settings.min_image_height:
        raise ValueError(
            f"Image resolution {w}x{h} is below the required minimum "
            f"{settings.min_image_width}x{settings.min_image_height}."
        )


def resize_for_detection(img: np.ndarray, max_size: int = 1280) -> np.ndarray:
    """
    Proportionally resize the image so its longest side does not exceed
    max_size, preserving aspect ratio.

    Args:
        img:      Input BGR image.
        max_size: Maximum pixel length of the longest dimension.

    Returns:
        Resized image (or the original if already within bounds).
    """
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_size:
        return img
    scale = max_size / longest
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def crop_face_region(
    img: np.ndarray,
    bbox: np.ndarray,
    margin: float = 0.2,
) -> np.ndarray:
    """
    Crop a face region from the image with an optional margin.

    Args:
        img:    Full image (BGR).
        bbox:   Bounding box [x1, y1, x2, y2].
        margin: Fractional margin to add around the bounding box.

    Returns:
        Cropped face region.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox[:4]
    bw = x2 - x1
    bh = y2 - y1
    mx = int(bw * margin)
    my = int(bh * margin)

    x1 = max(0, int(x1) - mx)
    y1 = max(0, int(y1) - my)
    x2 = min(w, int(x2) + mx)
    y2 = min(h, int(y2) + my)

    return img[y1:y2, x1:x2]


async def read_upload_file(upload_file) -> bytes:
    """
    Read an UploadFile object into bytes asynchronously.

    Args:
        upload_file: FastAPI UploadFile instance.

    Returns:
        Raw file bytes.
    """
    return await upload_file.read()


def get_image_stats(img: np.ndarray) -> tuple[float, float, float]:
    """
    Compute basic image statistics used by the quality service.
    """

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if gray.dtype != np.uint8:
        gray = cv2.normalize(
            gray,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

    mean_brightness = float(np.mean(gray))

    rms_contrast = float(np.std(gray))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    laplacian_var = float(laplacian.var())

    return (
        mean_brightness,
        rms_contrast,
        laplacian_var,
    )
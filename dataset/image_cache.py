"""Safe, shared resized-image cache helpers."""

import os
import tempfile
from pathlib import Path

import cv2


def _image_size(cfg):
    size = cfg.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("image size must be a positive integer")
    return size


def _read_image(path):
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _write_image(path, image):
    return cv2.imwrite(
        str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )


def _resized_jpeg_path(path, size):
    path = Path(path)
    return path.with_name(f"{path.stem}_resized_{size}.jpg")


def _cache_path(cfg, source_path):
    data_dir = cfg.get("data_dir")
    if not data_dir:
        raise ValueError("data_dir is required for resized-image caching")

    data_root = Path(data_dir).expanduser().resolve()
    source_path = Path(source_path).expanduser().resolve()
    try:
        relative_source = source_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(
            f"image path escapes configured data_dir: {source_path}"
        ) from exc

    cache_dir = cfg.get("resized_cache_dir")
    if not cache_dir:
        cache_dir = Path(cfg.get("save_dir", "save")) / "resized_cache"
    cache_root = Path(cache_dir).expanduser().resolve()
    relative_cache = _resized_jpeg_path(relative_source, _image_size(cfg))
    cache_path = (cache_root / relative_cache).resolve()
    try:
        cache_path.relative_to(cache_root)
    except ValueError as exc:
        raise ValueError(
            f"resized cache path escapes configured cache root: {cache_path}"
        ) from exc
    return cache_path


def _read_expected_image(path, expected_shape):
    image = _read_image(path)
    if image.shape != expected_shape:
        raise OSError(
            f"Unexpected image shape at {path}: "
            f"expected {expected_shape}, got {image.shape}"
        )
    return image


def _publish_image(cache_path, image, expected_shape):
    """Validate a temporary JPEG and atomically publish it to the cache."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=cache_path.parent,
        prefix=f".{cache_path.stem}.",
        suffix=".jpg",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        try:
            written = _write_image(temporary_path, image)
        except cv2.error as exc:
            raise OSError(
                f"Could not write resized-image cache: {temporary_path}"
            ) from exc
        if not written:
            raise OSError(
                f"Could not write resized-image cache: {temporary_path}"
            )

        _read_expected_image(temporary_path, expected_shape)
        with temporary_path.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, cache_path)

        # A concurrent writer may win immediately after our replace. Reading the
        # published path guarantees that callers receive a complete winner.
        return _read_expected_image(cache_path, expected_shape)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _read_resized_image(cfg, source_path):
    size = _image_size(cfg)
    expected_shape = (size, size, 3)
    source_path = Path(source_path).expanduser().resolve()
    cache_path = _cache_path(cfg, source_path)
    legacy_path = _resized_jpeg_path(source_path, size)

    if cache_path.exists():
        try:
            return _read_expected_image(cache_path, expected_shape)
        except OSError:
            # Rebuild stale or interrupted caches without deleting them in
            # place; the atomic publish below replaces them when ready.
            pass

    if legacy_path.exists():
        try:
            # Source-side legacy caches remain strictly read-only.
            return _read_expected_image(legacy_path, expected_shape)
        except OSError:
            pass

    image = _read_image(source_path)
    image = cv2.resize(
        image, (size, size), interpolation=cv2.INTER_LANCZOS4
    )
    if image.shape != expected_shape:
        raise OSError(
            f"Unexpected resized image shape for {source_path}: {image.shape}"
        )
    return _publish_image(cache_path, image, expected_shape)

import concurrent.futures
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from dataset import image_cache


class ImageCacheTests(unittest.TestCase):
    def _fixture(self, root):
        data_dir = root / "data"
        cache_dir = root / "cache"
        source_path = data_dir / "nested" / "image.jpg"
        source_path.parent.mkdir(parents=True)
        image = np.zeros((19, 31, 3), dtype=np.uint8)
        image[..., 0] = 25
        image[..., 1] = 100
        image[..., 2] = 220
        self.assertTrue(cv2.imwrite(str(source_path), image))
        cfg = {
            "data_dir": str(data_dir),
            "resized_cache_dir": str(cache_dir),
            "size": 16,
        }
        return cfg, source_path, cache_dir

    def test_write_failure_does_not_publish_or_leave_temporary_file(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            cfg, source_path, cache_dir = self._fixture(root)
            cache_path = image_cache._cache_path(cfg, source_path)

            with mock.patch.object(image_cache, "_write_image", return_value=False):
                with self.assertRaisesRegex(OSError, "Could not write"):
                    image_cache._read_resized_image(cfg, source_path)

            self.assertFalse(cache_path.exists())
            self.assertEqual(list(cache_dir.rglob("*.jpg")), [])

    def test_unreadable_temporary_file_is_never_published(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            cfg, source_path, cache_dir = self._fixture(root)
            cache_path = image_cache._cache_path(cfg, source_path)
            original_read = image_cache._read_image

            def fail_temporary_read(path):
                path = Path(path)
                if path.parent == cache_path.parent and path != cache_path:
                    raise OSError("unreadable temporary JPEG")
                return original_read(path)

            with mock.patch.object(
                image_cache, "_read_image", side_effect=fail_temporary_read
            ):
                with self.assertRaisesRegex(OSError, "unreadable temporary"):
                    image_cache._read_resized_image(cfg, source_path)

            self.assertFalse(cache_path.exists())
            self.assertEqual(list(cache_dir.rglob("*.jpg")), [])

    def test_concurrent_publish_uses_unique_atomic_jpegs(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            cfg, source_path, _ = self._fixture(root)
            cache_path = image_cache._cache_path(cfg, source_path)
            worker_count = 6
            barrier = threading.Barrier(worker_count)
            temporary_paths = []
            paths_lock = threading.Lock()
            original_write = image_cache._write_image

            def synchronized_write(path, image):
                with paths_lock:
                    temporary_paths.append(Path(path))
                barrier.wait(timeout=10)
                return original_write(path, image)

            with mock.patch.object(
                image_cache, "_write_image", side_effect=synchronized_write
            ):
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=worker_count
                ) as executor:
                    futures = [
                        executor.submit(
                            image_cache._read_resized_image, cfg, source_path
                        )
                        for _ in range(worker_count)
                    ]
                    images = [future.result(timeout=20) for future in futures]

            self.assertEqual(len(set(temporary_paths)), worker_count)
            self.assertTrue(all(path.parent == cache_path.parent for path in temporary_paths))
            self.assertTrue(all(path.suffix == ".jpg" for path in temporary_paths))
            self.assertTrue(all(image.shape == (16, 16, 3) for image in images))
            self.assertEqual(image_cache._read_image(cache_path).shape, (16, 16, 3))
            self.assertEqual(
                [path for path in cache_path.parent.iterdir() if path != cache_path],
                [],
            )

    def test_source_outside_data_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            cfg, _, _ = self._fixture(root)
            outside = root / "outside.jpg"
            self.assertTrue(cv2.imwrite(str(outside), np.zeros((4, 4, 3), np.uint8)))

            with self.assertRaisesRegex(ValueError, "escapes configured data_dir"):
                image_cache._cache_path(cfg, outside)

    def test_source_side_legacy_cache_remains_read_only(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            cfg, source_path, _ = self._fixture(root)
            legacy_path = source_path.with_name("image_resized_16.jpg")
            legacy = np.full((16, 16, 3), 127, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(legacy_path), legacy))
            original_bytes = legacy_path.read_bytes()

            result = image_cache._read_resized_image(cfg, source_path)

            self.assertEqual(result.shape, (16, 16, 3))
            self.assertEqual(legacy_path.read_bytes(), original_bytes)
            self.assertFalse(image_cache._cache_path(cfg, source_path).exists())


if __name__ == "__main__":
    unittest.main()

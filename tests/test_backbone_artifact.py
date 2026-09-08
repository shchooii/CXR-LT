from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import prepare_backbone


class BackboneArtifactTests(unittest.TestCase):
    def manifest(self, payload: bytes) -> dict:
        return {
            "schema_version": 1,
            "model_name": "test-model",
            "repository": "test/repository",
            "revision": "a" * 40,
            "filename": "model.safetensors",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def test_explicit_safe_artifact_is_verified_without_network(self) -> None:
        payload = b"pinned test weights"
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "model.safetensors"
            checkpoint.write_bytes(payload)
            with mock.patch.dict(
                os.environ,
                {"CXR_BACKBONE_CHECKPOINT": str(checkpoint)},
                clear=False,
            ):
                resolved = prepare_backbone.resolve_backbone(
                    self.manifest(payload)
                )
            self.assertEqual(resolved, checkpoint.absolute())

    def test_checksum_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "model.safetensors"
            checkpoint.write_bytes(b"different")
            with mock.patch.dict(
                os.environ,
                {"CXR_BACKBONE_CHECKPOINT": str(checkpoint)},
                clear=False,
            ):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    prepare_backbone.resolve_backbone(self.manifest(b"expected"))

    def test_extensionless_blob_is_rejected_for_safe_loader_selection(self) -> None:
        payload = b"weights"
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "extensionless"
            checkpoint.write_bytes(payload)
            with mock.patch.dict(
                os.environ,
                {"CXR_BACKBONE_CHECKPOINT": str(checkpoint)},
                clear=False,
            ):
                with self.assertRaisesRegex(ValueError, "preserve its .safetensors"):
                    prepare_backbone.resolve_backbone(self.manifest(payload))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_environment


class FakeCuda:
    def __init__(self, *, available: bool, bf16: bool = False) -> None:
        self.available = available
        self.bf16 = bf16

    def is_available(self) -> bool:
        return self.available

    def is_bf16_supported(self) -> bool:
        return self.bf16

    def get_device_name(self, _index: int) -> str:
        return "fake GPU"


def fake_torch(
    *, available: bool, bf16: bool = False, cuda_version: str | None = "12.8"
) -> SimpleNamespace:
    return SimpleNamespace(
        __version__="2.10.0+cu128",
        version=SimpleNamespace(cuda=cuda_version),
        cuda=FakeCuda(available=available, bf16=bf16),
    )


class EnvironmentCheckTests(unittest.TestCase):
    def test_python_310_is_accepted(self) -> None:
        errors, _ = check_environment.check_python((3, 10, 20))
        self.assertEqual(errors, [])

    def test_wrong_python_minor_is_rejected(self) -> None:
        errors, _ = check_environment.check_python((3, 11, 0))
        self.assertTrue(any("expected 3.10.x" in error for error in errors))

    def test_exact_core_versions_and_imports_are_accepted(self) -> None:
        distributions = {
            name: expected_dist
            for name, (_, expected_dist, _) in check_environment.EXPECTED_PACKAGES.items()
        }
        modules = {
            module_name: SimpleNamespace(__version__=expected_import)
            for _, (module_name, _, expected_import) in check_environment.EXPECTED_PACKAGES.items()
        }

        errors, _, imported = check_environment.check_core_packages(
            version_getter=distributions.__getitem__,
            importer=modules.__getitem__,
        )

        self.assertEqual(errors, [])
        self.assertEqual(set(imported), set(modules))

    def test_core_version_mismatch_is_rejected(self) -> None:
        distributions = {
            name: expected_dist
            for name, (_, expected_dist, _) in check_environment.EXPECTED_PACKAGES.items()
        }
        distributions["torch"] = "0.0.0"
        modules = {
            module_name: SimpleNamespace(__version__=expected_import)
            for _, (module_name, _, expected_import) in check_environment.EXPECTED_PACKAGES.items()
        }

        errors, _, _ = check_environment.check_core_packages(
            version_getter=distributions.__getitem__,
            importer=modules.__getitem__,
        )

        self.assertTrue(any("torch: installed 0.0.0" in error for error in errors))

    def test_cpu_only_runtime_passes_without_requirement(self) -> None:
        errors, details = check_environment.check_accelerator(
            fake_torch(available=False),
            require_cuda=False,
        )
        self.assertEqual(errors, [])
        self.assertIn("unavailable", details[0])

    def test_require_cuda_rejects_cpu_only_runtime(self) -> None:
        errors, _ = check_environment.check_accelerator(
            fake_torch(available=False),
            require_cuda=True,
        )
        self.assertTrue(any("CUDA was required" in error for error in errors))

    def test_require_cuda_checks_cuda_build_and_bf16(self) -> None:
        errors, _ = check_environment.check_accelerator(
            fake_torch(available=True, bf16=False, cuda_version="12.7"),
            require_cuda=True,
        )
        self.assertTrue(any("expected '12.8'" in error for error in errors))
        self.assertIn("CUDA device does not support BF16", errors)

    def test_require_cuda_accepts_expected_gpu(self) -> None:
        errors, details = check_environment.check_accelerator(
            fake_torch(available=True, bf16=True),
            require_cuda=True,
        )
        self.assertEqual(errors, [])
        self.assertIn("fake GPU", details[0])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


class AssetDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from imagegen_utils import app_utils
        except ImportError:
            gradio_stub = types.ModuleType("gradio")
            gradio_stub.Error = type("Error", (Exception,), {})
            gradio_stub.File = object
            gradio_stub.Progress = lambda *args, **kwargs: (lambda *a, **k: None)
            torch_stub = types.ModuleType("torch")
            with mock.patch.dict(
                sys.modules, {"gradio": gradio_stub, "torch": torch_stub}
            ):
                from imagegen_utils import app_utils
        cls.app_utils = app_utils

    def setUp(self):
        if self.app_utils is None:
            self.skipTest("asset download dependencies are not installed")

    def test_hf_cache_hit_skips_remote_size_preflight(self):
        app_utils = self.app_utils
        with (
            mock.patch.object(app_utils, "hf_hub_download", return_value="/cache/model"),
            mock.patch.object(app_utils, "_hf_remote_file_size") as remote_size,
            mock.patch.object(app_utils, "_assert_download_space") as disk_check,
        ):
            path = app_utils._hf_download_with_preflight("owner/repo", "model.bin")

        self.assertEqual(path, "/cache/model")
        remote_size.assert_not_called()
        disk_check.assert_not_called()

    def test_hf_cache_miss_checks_space_before_download(self):
        app_utils = self.app_utils
        with (
            mock.patch.object(
                app_utils,
                "hf_hub_download",
                side_effect=[RuntimeError("cache miss"), "/cache/model"],
            ) as download,
            mock.patch.object(app_utils, "_hf_remote_file_size", return_value=123),
            mock.patch.object(app_utils, "_assert_download_space") as disk_check,
        ):
            path = app_utils._hf_download_with_preflight("owner/repo", "model.bin")

        self.assertEqual(path, "/cache/model")
        self.assertEqual(download.call_count, 2)
        disk_check.assert_called_once_with(
            123, "model.bin", app_utils.hf_constants.HF_HUB_CACHE
        )

    def test_unknown_length_download_preserves_disk_reserve_while_streaming(self):
        app_utils = self.app_utils
        response = types.SimpleNamespace(
            headers={},
            raise_for_status=lambda: None,
            iter_content=lambda chunk_size: iter([b"1234", b"5678"]),
            close=mock.Mock(),
        )
        disk_usage = types.SimpleNamespace(total=100, used=90, free=10)
        config = types.SimpleNamespace(
            min_free_disk_gb=4 / 1024**3,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "asset.bin"
            with (
                mock.patch.object(app_utils.requests, "get", return_value=response),
                mock.patch.object(app_utils.shutil, "disk_usage", return_value=disk_usage),
                mock.patch.object(app_utils, "CONFIG", config),
            ):
                status = app_utils.download_file(
                    "https://example.test/asset.bin", str(destination)
                )

            self.assertIn("reserved free disk space", status)
            self.assertFalse(destination.exists())

    def test_local_upload_checks_space_before_copying(self):
        app_utils = self.app_utils
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "upload.bin"
            source.write_bytes(b"asset")
            target = Path(temp_dir) / "models"
            upload = types.SimpleNamespace(name=str(source))
            with mock.patch.object(app_utils, "_assert_download_space") as disk_check:
                filename = app_utils.save_uploaded_file_with_hash(upload, str(target))

            disk_check.assert_called_once_with(5, filename, str(target))
            self.assertEqual((target / filename).read_bytes(), b"asset")

    def test_failed_local_upload_copy_removes_partial_file(self):
        app_utils = self.app_utils
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "upload.bin"
            source.write_bytes(b"asset")
            target = Path(temp_dir) / "models"
            upload = types.SimpleNamespace(name=str(source))

            def partial_copy(_source, destination):
                Path(destination).write_bytes(b"partial")
                raise OSError("copy failed")

            with (
                mock.patch.object(app_utils, "_assert_download_space"),
                mock.patch.object(app_utils.shutil, "copy", side_effect=partial_copy),
                self.assertRaisesRegex(OSError, "copy failed"),
            ):
                app_utils.save_uploaded_file_with_hash(upload, str(target))

            self.assertEqual(list(target.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

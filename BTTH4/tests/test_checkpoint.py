import contextlib
import io
import os
import tempfile
import unittest
import zipfile

import torch

from src.checkpoint import atomic_save, package_checkpoint, package_results, restore_checkpoint


def make_run_dir(path: str, model_name: str = "luong"):
    os.makedirs(os.path.join(path, "figures"), exist_ok=True)
    atomic_save({"config": {"model_name": model_name}, "epoch": 3}, os.path.join(path, "last.pth"))
    atomic_save({"config": {"model_name": model_name}, "epoch": 2}, os.path.join(path, "best.pth"))
    for name in ["config.yaml", "src_vocab.json", "tgt_vocab.json", "history.csv", "run_info.json",
                 "metrics.json", "test_predictions.json", "test_samples.json",
                 "figures/luong_history.png", "figures/luong_attention_0.png"]:
        with open(os.path.join(path, name), "w") as f:
            f.write(name)


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class TestCheckpoint(unittest.TestCase):
    def test_atomic_save_leaves_no_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.pth")
            atomic_save({"a": torch.ones(2)}, path)
            atomic_save({"a": torch.zeros(2)}, path)
            self.assertEqual(os.listdir(tmp), ["x.pth"])
            self.assertTrue(torch.equal(torch.load(path)["a"], torch.zeros(2)))

    def test_packages_contain_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "luong")
            make_run_dir(run_dir)
            package_checkpoint(run_dir, os.path.join(tmp, "ckpt.zip"))
            package_results(run_dir, os.path.join(tmp, "results.zip"))
            ckpt_names = set(zipfile.ZipFile(os.path.join(tmp, "ckpt.zip")).namelist())
            result_names = set(zipfile.ZipFile(os.path.join(tmp, "results.zip")).namelist())
            self.assertTrue({"last.pth", "best.pth", "config.yaml", "src_vocab.json", "tgt_vocab.json", "run_info.json"} <= ckpt_names)
            self.assertEqual(result_names, {"metrics.json", "history.csv", "config.yaml", "figures/luong_history.png"})
            # không có file nào chứa câu thật / vocabulary / checkpoint trong gói push GitHub
            self.assertFalse(result_names & {"test_predictions.json", "test_samples.json", "src_vocab.json",
                                             "figures/luong_attention_0.png", "last.pth", "best.pth"})

    def test_restore_from_zip_and_from_extracted_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "old", "luong")
            make_run_dir(run_dir)
            make_run_dir(os.path.join(tmp, "old", "seq2seq"), "seq2seq")
            zip_path = os.path.join(tmp, "input", "checkpoints_luong.zip")
            os.makedirs(os.path.dirname(zip_path))
            package_checkpoint(run_dir, zip_path)

            restored = quiet(restore_checkpoint, os.path.join(tmp, "input"), os.path.join(tmp, "new1"), "luong")
            self.assertIn("last.pth", restored)
            self.assertEqual(torch.load(os.path.join(tmp, "new1", "last.pth"))["epoch"], 3)

            # Kaggle giải nén sẵn: thư mục có nhiều mô hình -> chọn đúng thư mục luong
            quiet(restore_checkpoint, os.path.join(tmp, "old"), os.path.join(tmp, "new2"), "luong")
            self.assertTrue(os.path.exists(os.path.join(tmp, "new2", "tgt_vocab.json")))

            with self.assertRaises(FileExistsError):
                quiet(restore_checkpoint, zip_path, os.path.join(tmp, "new1"), "luong")
            with self.assertRaises(ValueError):
                quiet(restore_checkpoint, os.path.join(tmp, "old", "seq2seq"), os.path.join(tmp, "new3"), "luong")

    def test_restore_rejects_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, "luong")
            make_run_dir(run_dir)
            os.remove(os.path.join(run_dir, "best.pth"))
            with self.assertRaises(FileNotFoundError):
                quiet(restore_checkpoint, run_dir, os.path.join(tmp, "new"), "luong")


if __name__ == "__main__":
    unittest.main()

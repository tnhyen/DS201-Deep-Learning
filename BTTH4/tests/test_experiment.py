import copy
import os
import subprocess
import tempfile
import unittest

from src.experiment import EXPERIMENT_FILES, validate_results
from src.utils import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git(repo, *args) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout.strip()


def commit_files(repo: str, trainer_text: str, readme_text: str) -> str:
    for path in EXPERIMENT_FILES + ["README.md"]:
        os.makedirs(os.path.join(repo, os.path.dirname(path)), exist_ok=True)
        with open(os.path.join(repo, path), "w") as f:
            f.write(trainer_text if path == "src/trainer.py" else readme_text if path == "README.md" else path)
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    return git(repo, "rev-parse", "HEAD")


def make_metrics(model: str, start: str, end: str) -> dict:
    base = load_config(os.path.join(ROOT, "configs", "base.yaml"))
    config = {"model_name": model, "limit": None, **base, "data": {k: v for k, v in base["data"].items() if k != "data_dir"}}
    return {"model": model, "run_type": "full", "num_test_sentences": 2000, "git_commit_at_start": start, "git_commit": end,
            "config": config, "test_references_sha256": "r",
            "fingerprint": {"data_sha256": {"train": "d"}, "src_vocab_sha256": "s", "tgt_vocab_sha256": "t"}}


class TestValidateResults(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = self.tmp.name
        git(self.repo, "init", "-q")
        self.c1 = commit_files(self.repo, "train v1", "readme v1")
        self.c2 = commit_files(self.repo, "train v1", "readme v2")   # chỉ đổi file ngoài logic thực nghiệm
        self.c3 = commit_files(self.repo, "train v2", "readme v2")   # đổi trainer

    def tearDown(self):
        self.tmp.cleanup()

    def test_equivalent_commits_are_accepted(self):
        metrics = {"seq2seq": make_metrics("seq2seq", self.c1, self.c1), "bahdanau": make_metrics("bahdanau", self.c1, self.c2),
                   "luong": make_metrics("luong", self.c2, self.c2)}
        rows = validate_results(metrics, lab_dir=self.repo)
        self.assertEqual(len({r["logic thực nghiệm"] for r in rows}), 1)

    def test_different_logic_or_config_is_rejected(self):
        metrics = {"seq2seq": make_metrics("seq2seq", self.c1, self.c1), "luong": make_metrics("luong", self.c3, self.c3)}
        with self.assertRaisesRegex(ValueError, "khác nhau về logic"):
            validate_results(metrics, lab_dir=self.repo)
        bad = copy.deepcopy(metrics["seq2seq"])
        bad["config"]["train"]["batch_size"] = 64
        with self.assertRaisesRegex(ValueError, "cấu hình khác"):
            validate_results({"seq2seq": bad}, lab_dir=self.repo)
        smoke = dict(make_metrics("seq2seq", self.c1, self.c1), run_type="smoke")
        with self.assertRaisesRegex(ValueError, "smoke"):
            validate_results({"seq2seq": smoke}, lab_dir=self.repo)


if __name__ == "__main__":
    unittest.main()

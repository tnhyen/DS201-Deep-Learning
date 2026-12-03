import contextlib
import io
import os
import random
import tempfile
import time
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import PhoMTDataset, collate_fn
from src.models import build_model
from src.trainer import fit, load_resume_checkpoint
from src.utils import set_seed
from src.vocab import PAD_IDX, Vocab

WORDS = "a b c d e f g h i k l m n o p".split()
ACCELERATOR = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


def make_pairs(n: int = 24) -> list[dict]:
    rng = random.Random(0)
    pairs = []
    for _ in range(n):
        src = [rng.choice(WORDS) for _ in range(rng.randint(2, 7))]
        pairs.append({"src": " ".join(src), "tgt": " ".join(reversed(src))})
    return pairs


def make_run(model_name: str, teacher_forcing_ratio: float, max_epochs: int, device: str = "cpu"):
    set_seed(42)
    pairs = make_pairs()
    src_vocab = Vocab.build([p["src"] for p in pairs])
    tgt_vocab = Vocab.build([p["tgt"] for p in pairs])
    generator = torch.Generator()
    generator.manual_seed(42)
    train_loader = DataLoader(PhoMTDataset(pairs, src_vocab, tgt_vocab), batch_size=4, shuffle=True,
                              collate_fn=collate_fn, generator=generator)
    dev_loader = DataLoader(PhoMTDataset(pairs[:8], src_vocab, tgt_vocab), batch_size=8, collate_fn=collate_fn)
    model_cfg = {"embedding_dim": 16, "hidden_size": 16, "num_layers": 3, "dropout": 0.2, "luong_score": "dot"}
    train_cfg = {"max_epochs": max_epochs, "patience": 100, "grad_clip": 1.0, "teacher_forcing_ratio": teacher_forcing_ratio,
                 "max_decode_len": 10, "num_workers": 0, "eval_batch_size": 8}
    model = build_model(model_name, len(src_vocab), len(tgt_vocab), model_cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    run_config = {"model_name": model_name, "model": model_cfg, "train": train_cfg}
    fingerprint = {"data_sha256": "x", "src_vocab_sha256": src_vocab.sha256(), "tgt_vocab_sha256": tgt_vocab.sha256(), "limit": None}
    return dict(model=model, train_dataloader=train_loader, dev_dataloader=dev_loader, optimizer=optimizer,
                loss_fn=nn.CrossEntropyLoss(ignore_index=PAD_IDX), tgt_vocab=tgt_vocab, device=torch.device(device),
                train_config=train_cfg, run_config=run_config, fingerprint=fingerprint, generator=generator)


def run_fit(run: dict, output_dir: str, resume_ckpt=None) -> dict:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fit(output_dir=output_dir, resume_ckpt=resume_ckpt, **run)


class TestResume(unittest.TestCase):
    def test_resume_matches_continuous_training(self):
        # seq2seq/luong: teacher forcing song song; bahdanau + ratio 0.5: decode tuần tự, dùng RNG của Python
        for model_name, ratio in [("seq2seq", 1.0), ("luong", 1.0), ("bahdanau", 0.5)]:
            with self.subTest(model=model_name), tempfile.TemporaryDirectory() as tmp:
                dir_a, dir_b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
                os.makedirs(dir_a)
                os.makedirs(dir_b)

                continuous = make_run(model_name, ratio, max_epochs=3)
                summary_a = run_fit(continuous, dir_a)

                run_fit(make_run(model_name, ratio, max_epochs=1), dir_b)          # bị ngắt sau epoch 1
                resumed = make_run(model_name, ratio, max_epochs=3)                 # "session mới"
                torch.manual_seed(123)                                              # RNG khác hẳn trước khi resume
                random.seed(123)
                ckpt = load_resume_checkpoint(dir_b, resumed["run_config"], resumed["fingerprint"], torch.device("cpu"))
                summary_b = run_fit(resumed, dir_b, ckpt)

                self.assertEqual([h["train_loss"] for h in summary_a["history"]],
                                 [h["train_loss"] for h in summary_b["history"]])
                self.assertEqual([h["dev_rouge_l"] for h in summary_a["history"]],
                                 [h["dev_rouge_l"] for h in summary_b["history"]])
                for key, value in continuous["model"].state_dict().items():
                    self.assertTrue(torch.equal(value, resumed["model"].state_dict()[key]), key)

    @unittest.skipUnless(ACCELERATOR, "không có GPU (CUDA / MPS)")
    def test_resume_on_gpu(self):
        # torch.load(map_location=GPU) đưa cả RNG state lên GPU; resume phải vẫn chạy được
        with tempfile.TemporaryDirectory() as tmp:
            run_fit(make_run("luong", 1.0, max_epochs=1, device=ACCELERATOR), tmp)
            resumed = make_run("luong", 1.0, max_epochs=2, device=ACCELERATOR)
            ckpt = load_resume_checkpoint(tmp, resumed["run_config"], resumed["fingerprint"], torch.device(ACCELERATOR))
            summary = run_fit(resumed, tmp, ckpt)
            self.assertTrue(summary["completed"])
            self.assertEqual([h["epoch"] for h in summary["history"]], [1, 2])

    def test_time_budget_checked_before_every_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            quiet = (contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()))
            # hết giờ ngay từ đầu -> không bắt đầu epoch nào, không lỗi
            with quiet[0], quiet[1]:
                summary = fit(output_dir=tmp, deadline=time.time() - 1, **make_run("seq2seq", 1.0, max_epochs=3))
            self.assertFalse(summary["completed"])
            self.assertEqual(summary["epochs_trained"], 0)
            self.assertFalse(os.path.exists(os.path.join(tmp, "last.pth")))

            # sau resume, ước lượng dựa vào epoch_sec đã lưu: epoch trước mất 1000s, còn 60s -> không chạy epoch 2
            run_fit(make_run("seq2seq", 1.0, max_epochs=1), tmp)
            resumed = make_run("seq2seq", 1.0, max_epochs=3)
            ckpt = load_resume_checkpoint(tmp, resumed["run_config"], resumed["fingerprint"], torch.device("cpu"))
            ckpt["history"][0]["epoch_sec"] = 1000.0
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                summary = fit(output_dir=tmp, resume_ckpt=ckpt, deadline=time.time() + 60, **resumed)
            self.assertFalse(summary["completed"])
            self.assertEqual(summary["epochs_trained"], 1)

    def test_resume_rejects_different_data_or_vocab(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = make_run("seq2seq", 1.0, max_epochs=1)
            run_fit(run, tmp)
            other = dict(run["fingerprint"], data_sha256="khác")
            with self.assertRaises(ValueError):
                load_resume_checkpoint(tmp, run["run_config"], other, torch.device("cpu"))
            other_config = {**run["run_config"], "model": {**run["run_config"]["model"], "hidden_size": 32}}
            with self.assertRaises(ValueError):
                load_resume_checkpoint(tmp, other_config, run["fingerprint"], torch.device("cpu"))

    def test_existing_artifacts_without_last_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.yaml"), "w").close()
            run = make_run("seq2seq", 1.0, max_epochs=1)
            with self.assertRaises(FileExistsError):
                load_resume_checkpoint(tmp, run["run_config"], run["fingerprint"], torch.device("cpu"))
            self.assertIsNone(load_resume_checkpoint(os.path.join(tmp, "empty"), run["run_config"], run["fingerprint"], torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()

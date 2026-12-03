"""
    Kiểm tra trước khi train chính thức:
    - unit test trong tests/ (vocab, dataset, mô hình, ROUGE-L, checkpoint, resume)
    - overfit: mỗi mô hình học thuộc 32 cặp câu thật của tập train. Loss phải về gần 0 và ROUGE-L >= ngưỡng,
      nếu không thì pipeline có lỗi (teacher forcing, mask, decoding, ...)
    Không đạt thì exit code 1.

    python checks.py --data_dir small-PhoMT
"""
import argparse
import os
import subprocess
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import PhoMTDataset, collate_fn, load_pairs
from src.experiment import CONFIG_PATH, ROOT
from src.metrics import corpus_rouge_l
from src.models import MODELS, build_model
from src.utils import get_device, load_config, set_seed
from src.vocab import PAD_IDX, Vocab, tokenize


def run_unit_tests():
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=ROOT, check=True)


def run_overfit(models: list[str], data_dir: str, device: torch.device, n_pairs: int = 32, steps: int = 300,
                threshold: float = 0.9) -> list[str]:
    config = load_config(CONFIG_PATH)
    pairs = load_pairs(os.path.join(data_dir, config["data"]["train_file"]))
    pairs = [p for p in pairs if len(tokenize(p["tgt"])) <= 20][:n_pairs]
    src_vocab = Vocab.build([p["src"] for p in pairs])
    tgt_vocab = Vocab.build([p["tgt"] for p in pairs])
    batch = next(iter(DataLoader(PhoMTDataset(pairs, src_vocab, tgt_vocab), batch_size=len(pairs), collate_fn=collate_fn)))
    src_ids, src_lengths, tgt_ids = batch["src_ids"].to(device), batch["src_lengths"], batch["tgt_ids"].to(device)
    print(f"Device: {device} | {len(pairs)} cặp câu | src {tuple(src_ids.shape)} | tgt {tuple(tgt_ids.shape)}")

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    failed = []
    for name in models:
        set_seed(config["seed"])
        model = build_model(name, len(src_vocab), len(tgt_vocab), {**config["model"], "dropout": 0.0}).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["train"]["learning_rate"] * 3)
        model.train()
        for step in range(1, steps + 1):
            logits = model(src_ids, src_lengths, tgt_ids[:, :-1])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_ids[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"])
            optimizer.step()
            if step == 1 or step % 100 == 0:
                print(f"[{name}] step {step}: loss {loss.item():.4f}")

        model.eval()
        predicted_ids, _ = model.predict(src_ids, src_lengths, max_len=40)
        hypotheses = [tgt_vocab.decode(ids) for ids in predicted_ids.tolist()]
        references = [tokenize(p["tgt"]) for p in pairs]
        score = corpus_rouge_l(hypotheses, references)
        passed = score >= threshold
        print(f"[{name}] ROUGE-L trên chính tập học thuộc: {score:.4f} -> {'OK' if passed else 'KHÔNG ĐẠT'} (ngưỡng {threshold})")
        print(f"  REF: {' '.join(references[0])}\n  HYP: {' '.join(hypotheses[0])}")
        if not passed:
            failed.append(name)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "small-PhoMT"))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--threshold", type=float, default=0.9, help="ROUGE-L tối thiểu trên tập học thuộc")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    run_unit_tests()
    failed = run_overfit(args.models, args.data_dir, get_device(args.device), threshold=args.threshold)
    if failed:
        print(f"KHÔNG ĐẠT overfit: {failed}")
        sys.exit(1)
    print("Unit test và overfit đều đạt")


if __name__ == "__main__":
    main()

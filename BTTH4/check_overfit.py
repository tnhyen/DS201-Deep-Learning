"""
    Kiểm tra nhanh trước khi train full: cho từng mô hình học thuộc N cặp câu thật của tập train.
    Loss phải giảm gần 0 và câu dịch greedy phải khớp câu tham chiếu; nếu không, pipeline có lỗi
    (teacher forcing, mask, decoding, ...).
"""
import argparse
import os
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import PhoMTDataset, collate_fn, load_pairs
from src.metrics import corpus_rouge_l
from src.models import MODELS, build_model
from src.utils import get_device, load_config, set_seed
from src.vocab import PAD_IDX, Vocab, tokenize

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=os.path.join(ROOT, "small-PhoMT"))
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "base.yaml"))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--n_pairs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.9, help="ROUGE-L tối thiểu trên tập học thuộc")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device(args.device)
    pairs = load_pairs(os.path.join(args.data_dir, config["data"]["train_file"]))
    pairs = [p for p in pairs if len(tokenize(p["tgt"])) <= 20][:args.n_pairs]
    src_vocab = Vocab.build([p["src"] for p in pairs])
    tgt_vocab = Vocab.build([p["tgt"] for p in pairs])
    batch = next(iter(DataLoader(PhoMTDataset(pairs, src_vocab, tgt_vocab), batch_size=len(pairs), collate_fn=collate_fn)))
    src_ids, src_lengths, tgt_ids = batch["src_ids"].to(device), batch["src_lengths"], batch["tgt_ids"].to(device)
    print(f"Device: {device} | {len(pairs)} cặp câu | src {tuple(src_ids.shape)} | tgt {tuple(tgt_ids.shape)}")

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    failed = []
    for name in args.models:
        set_seed(config["seed"])
        model = build_model(name, len(src_vocab), len(tgt_vocab), {**config["model"], "dropout": 0.0}).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["train"]["learning_rate"] * 3)
        model.train()
        for step in range(1, args.steps + 1):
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
        passed = score >= args.threshold
        print(f"[{name}] ROUGE-L trên chính tập học thuộc: {score:.4f} -> {'OK' if passed else 'KHÔNG ĐẠT'} (ngưỡng {args.threshold})")
        print(f"  REF: {' '.join(references[0])}\n  HYP: {' '.join(hypotheses[0])}")
        if not passed:
            failed.append(name)

    if failed:
        print(f"KHÔNG ĐẠT: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()

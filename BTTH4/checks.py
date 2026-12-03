"""
    Kiểm tra trước khi train chính thức, tách khỏi notebook huấn luyện:
    - unit:    unit test trong tests/ (vocab, dataset, mô hình, mask, ROUGE-L, checkpoint, resume)
    - overfit: mỗi mô hình học thuộc 32 cặp câu thật của tập train; loss phải về gần 0 và ROUGE-L >= ngưỡng,
               nếu không là pipeline có lỗi (teacher forcing, mask, decoding, ...)
    - smoke:   (1) 200 cặp câu x 1 epoch qua toàn bộ pipeline; (2) đóng gói checkpoint -> khôi phục vào thư mục mới
               -> train tiếp tới epoch 2; (3) 1 epoch trên dữ liệu đầy đủ để đo thời gian và GPU memory
    Lỗi ở bước nào thì exit code 1.

    python checks.py --models bahdanau                 # trên Kaggle: tự tìm dữ liệu trong /kaggle/input
    python checks.py --only unit overfit --data_dir small-PhoMT
"""
import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.checkpoint import package_checkpoint, restore_checkpoint
from src.dataset import PhoMTDataset, collate_fn, load_pairs
from src.experiment import CONFIG_PATH, ROOT, check_data, run_experiment
from src.metrics import corpus_rouge_l
from src.models import MODELS, build_model
from src.utils import find_data_dir, get_device, load_config, set_seed
from src.vocab import PAD_IDX, Vocab, tokenize

STEPS = ["unit", "overfit", "smoke"]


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


def run_smoke(model: str, data_dir: str, output_root: str, restore_from: str = "", timing_limit: int | None = None):
    # (1) pipeline đầy đủ trên 200 cặp câu, 1 epoch
    pipeline = run_experiment(model, data_dir, os.path.join(output_root, "pipeline"), limit=200, max_epochs=1)
    if not pipeline["completed"]:
        raise RuntimeError("pipeline 200 câu không chạy xong")

    # (2) đóng gói -> khôi phục vào thư mục mới -> train tiếp tới epoch 2
    source = restore_from or os.path.join(output_root, f"checkpoints_smoke_{model}.zip")
    if not restore_from:
        package_checkpoint(pipeline["run_dir"], source)
    restored_dir = os.path.join(output_root, "restored", model)
    restore_checkpoint(source, restored_dir, model)
    restored = run_experiment(model, data_dir, os.path.join(output_root, "restored"), limit=200, max_epochs=2)
    before = pd.read_csv(os.path.join(pipeline["run_dir"], "history.csv"))
    after = pd.read_csv(os.path.join(restored_dir, "history.csv"))
    if not restored["completed"] or list(after["epoch"]) != [1, 2] or \
            (not restore_from and after.loc[0, "train_loss"] != before.loc[0, "train_loss"]):
        raise RuntimeError("Khôi phục checkpoint không đúng: history sau khi train tiếp không nối tiếp epoch 1")
    print(f"Lưu / khôi phục checkpoint OK (nguồn: {source})")

    # (3) 1 epoch trên dữ liệu đầy đủ: thời gian và GPU memory
    timing = run_experiment(model, data_dir, os.path.join(output_root, "timing"), max_epochs=1, limit=timing_limit)
    row = pd.read_csv(os.path.join(timing["run_dir"], "history.csv")).iloc[0]
    max_epochs = load_config(CONFIG_PATH)["train"]["max_epochs"]   # cấu hình chính thức, không phải lần đo 1 epoch
    total_mb = f" / {torch.cuda.get_device_properties(0).total_memory / 2**20:.0f}" if torch.cuda.is_available() else ""
    print(f"1 epoch (train + đánh giá dev): {row['epoch_sec'] / 60:.1f} phút | GPU memory cao nhất {row['max_gpu_mem_mb']}{total_mb} MB")
    print(f"Ước lượng tối đa {max_epochs} epoch: {row['epoch_sec'] * max_epochs / 3600:.1f} giờ "
          f"(1 session Kaggle: 12 giờ, trừ 1 giờ dự phòng; vượt thì train tiếp ở session sau)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=STEPS, choices=STEPS)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--data_dir", default=None, help="mặc định: tìm trong /kaggle/input, rồi small-PhoMT/")
    parser.add_argument("--output_dir", default="/kaggle/working/checks" if os.path.isdir("/kaggle/working") else os.path.join(ROOT, "outputs_checks"))
    parser.add_argument("--restore_from", default="", help="smoke bước (2): checkpoint pipeline của session trước, kiểm tra khôi phục qua 2 session")
    parser.add_argument("--timing_limit", type=int, default=None, help="smoke bước (3): giới hạn số câu (máy không có GPU)")
    parser.add_argument("--threshold", type=float, default=0.9, help="overfit: ROUGE-L tối thiểu trên tập học thuộc")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    data_dir = args.data_dir or (os.path.isdir("/kaggle/input") and find_data_dir("/kaggle/input")) or os.path.join(ROOT, "small-PhoMT")
    print(pd.DataFrame(check_data(data_dir)).to_string(index=False))

    if "unit" in args.only:
        run_unit_tests()
    if "overfit" in args.only:
        failed = run_overfit(args.models, data_dir, get_device(args.device), threshold=args.threshold)
        if failed:
            print(f"KHÔNG ĐẠT overfit: {failed}")
            sys.exit(1)
    if "smoke" in args.only:
        shutil.rmtree(args.output_dir, ignore_errors=True)   # output smoke dùng một lần
        for model in args.models:
            run_smoke(model, data_dir, os.path.join(args.output_dir, model), args.restore_from, args.timing_limit)
    print("Tất cả kiểm tra đều đạt:", args.only)


if __name__ == "__main__":
    main()

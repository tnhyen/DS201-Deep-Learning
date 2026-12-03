import argparse
import hashlib
import json
import os
import time

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.checkpoint import atomic_write_text, clear_run_dir
from src.dataset import PhoMTDataset, collate_fn, load_pairs
from src.metrics import rouge_by_length
from src.models import MODELS, build_model
from src.trainer import evaluate, fit, load_resume_checkpoint
from src.utils import (count_parameters, find_data_dir, get_device, git_commit, library_versions,
                       load_config, seed_worker, set_seed, sha256)
from src.vocab import PAD_IDX, Vocab

ROOT = os.path.dirname(os.path.abspath(__file__))
N_TEST_SAMPLES = 10   # câu dịch minh họa để xem trên Kaggle (chứa câu thật, không push GitHub)


def parse_args():
    parser = argparse.ArgumentParser(description="DS201 Lab 4 - dịch máy Anh-Việt với LSTM Encoder-Decoder")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "base.yaml"))
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--output_dir", default=os.path.join(ROOT, "outputs"))
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="chỉ lấy N cặp câu đầu mỗi tập (smoke test)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--time_budget_hours", type=float, default=None,
                        help="dừng train (đã lưu last.pth) trước khi vượt quá số giờ này, ví dụ 11 trên Kaggle")
    parser.add_argument("--no_resume", action="store_true", help="xóa kết quả cũ trong output_dir/<model>, train lại từ đầu")
    return parser.parse_args()


def resolve_data_dir(data_dir: str, train_file: str) -> str:
    if not os.path.isabs(data_dir) and not os.path.exists(data_dir):
        data_dir = os.path.join(ROOT, data_dir)
    if os.path.exists(os.path.join(data_dir, train_file)):
        return data_dir
    found = find_data_dir(data_dir, train_file) if os.path.isdir(data_dir) else None
    if found is None:
        raise FileNotFoundError(f"Không tìm thấy {train_file} trong {data_dir}. Truyền --data_dir đúng thư mục dữ liệu.")
    return found


def write_json(obj, path: str):
    atomic_write_text(json.dumps(obj, ensure_ascii=False, indent=2), path)


def main():
    start_time = time.time()
    args = parse_args()
    config = load_config(args.config, {
        "data.data_dir": args.data_dir,
        "train.max_epochs": args.max_epochs,
        "train.batch_size": args.batch_size
    })
    data_cfg, train_cfg = config["data"], config["train"]
    set_seed(config["seed"])
    device = get_device(args.device)

    output_dir = os.path.join(args.output_dir, args.model)
    os.makedirs(output_dir, exist_ok=True)

    data_dir = resolve_data_dir(data_cfg["data_dir"], data_cfg["train_file"])
    files = {split: os.path.join(data_dir, data_cfg[f"{split}_file"]) for split in ["train", "dev", "test"]}
    missing = [path for path in files.values() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"Thiếu file dữ liệu: {missing}")
    pairs = {split: load_pairs(path, data_cfg["src_language"], data_cfg["tgt_language"]) for split, path in files.items()}
    if args.limit:
        pairs = {split: items[:args.limit] for split, items in pairs.items()}
    print(f"Device: {device} | data: {data_dir} | " + ", ".join(f"{k}={len(v)}" for k, v in pairs.items()))

    # Vocabulary chỉ xây từ tập train để tránh rò rỉ dữ liệu dev/test
    src_vocab = Vocab.build([p["src"] for p in pairs["train"]], data_cfg["min_freq"])
    tgt_vocab = Vocab.build([p["tgt"] for p in pairs["train"]], data_cfg["min_freq"])
    print(f"Vocab: {data_cfg['src_language']}={len(src_vocab)}, {data_cfg['tgt_language']}={len(tgt_vocab)}")

    # data_dir không đưa vào cấu hình so khớp khi resume (đường dẫn Kaggle có thể đổi giữa các phiên)
    run_config = {"model_name": args.model, "limit": args.limit, **config,
                  "data": {k: v for k, v in data_cfg.items() if k != "data_dir"}}
    fingerprint = {
        "data_sha256": {split: sha256(path) for split, path in files.items()},
        "src_vocab_sha256": src_vocab.sha256(),
        "tgt_vocab_sha256": tgt_vocab.sha256(),
        "limit": args.limit
    }

    # Kiểm tra checkpoint cũ trước khi ghi config / vocab
    if args.no_resume:
        removed = clear_run_dir(output_dir)
        if removed:
            print(f"--no_resume: đã xóa {removed} trong {output_dir}")
        resume_ckpt = None
    else:
        resume_ckpt = load_resume_checkpoint(output_dir, run_config, fingerprint, device)

    if resume_ckpt is None:
        src_vocab.save(os.path.join(output_dir, "src_vocab.json"))
        tgt_vocab.save(os.path.join(output_dir, "tgt_vocab.json"))
        atomic_write_text(yaml.safe_dump(run_config, allow_unicode=True, sort_keys=False), os.path.join(output_dir, "config.yaml"))
        write_json({"fingerprint": fingerprint, "git_commit": git_commit(ROOT), "versions": library_versions(),
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}, os.path.join(output_dir, "run_info.json"))

    with open(os.path.join(output_dir, "run_info.json"), encoding="utf-8") as f:
        run_info = json.load(f)
    if resume_ckpt is not None and run_info.get("git_commit") != git_commit(ROOT):
        print(f"CẢNH BÁO: checkpoint bắt đầu ở commit {run_info.get('git_commit')}, code hiện tại là {git_commit(ROOT)}")

    train_dataset = PhoMTDataset(pairs["train"], src_vocab, tgt_vocab, data_cfg["max_train_len"])
    dev_dataset = PhoMTDataset(pairs["dev"], src_vocab, tgt_vocab)
    test_dataset = PhoMTDataset(pairs["test"], src_vocab, tgt_vocab)

    generator = torch.Generator()
    generator.manual_seed(config["seed"])
    train_dataloader = DataLoader(train_dataset, batch_size=train_cfg["batch_size"], shuffle=True,
                                  num_workers=train_cfg["num_workers"], collate_fn=collate_fn,
                                  worker_init_fn=seed_worker, generator=generator)
    dev_dataloader = DataLoader(dev_dataset, batch_size=train_cfg["eval_batch_size"], shuffle=False, collate_fn=collate_fn)
    test_dataloader = DataLoader(test_dataset, batch_size=train_cfg["eval_batch_size"], shuffle=False, collate_fn=collate_fn)

    model = build_model(args.model, len(src_vocab), len(tgt_vocab), config["model"]).to(device)
    n_params = count_parameters(model)
    print(f"Model: {args.model} | {n_params:,} tham số")

    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    deadline = start_time + args.time_budget_hours * 3600 if args.time_budget_hours else None
    summary = fit(model, train_dataloader, dev_dataloader, optimizer, loss_fn, tgt_vocab, device,
                  train_cfg, output_dir, run_config, fingerprint, generator, resume_ckpt, deadline)

    if not summary["completed"]:
        write_json({"status": "incomplete", "epoch": summary["epochs_trained"]}, os.path.join(output_dir, "status.json"))
        print("CHƯA TRAIN XONG: đã lưu last.pth. Khôi phục checkpoint ở session mới và chạy lại cùng lệnh.")
        return

    test = evaluate(model, test_dataloader, loss_fn, tgt_vocab, device, train_cfg["max_decode_len"], desc="Testing")
    print(f"Test loss {test['loss']:.4f} | Test ROUGE-L {test['rouge_l']:.4f}")
    predictions = test["predictions"]
    write_json(predictions, os.path.join(output_dir, "test_predictions.json"))
    step = max(1, len(predictions) // N_TEST_SAMPLES)
    write_json([{"index": i, **predictions[i]} for i in range(0, len(predictions), step)][:N_TEST_SAMPLES],
               os.path.join(output_dir, "test_samples.json"))

    best_row = summary["history"][summary["best_epoch"] - 1]
    references = "\n".join(p["reference"] for p in predictions)
    metrics = {
        "model": args.model,
        "run_type": "smoke" if args.limit else "full",
        "num_parameters": n_params,
        "best_epoch": summary["best_epoch"],
        "epochs_trained": summary["epochs_trained"],
        "train_loss": best_row["train_loss"],
        "dev_loss": best_row["dev_loss"],
        "dev_rouge_l": summary["best_dev_rouge_l"],
        "test_loss": test["loss"],
        "test_rouge_l": test["rouge_l"],
        "test_rouge_l_by_length": rouge_by_length(predictions),
        "num_test_sentences": len(predictions),
        "test_references_sha256": hashlib.sha256(references.encode("utf-8")).hexdigest(),
        "train_time_sec": summary["train_time_sec"],
        "max_epoch_sec": max(h["epoch_sec"] for h in summary["history"]),
        "max_gpu_mem_mb": max((h["max_gpu_mem_mb"] or 0 for h in summary["history"]), default=0) or None,
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "git_commit": git_commit(ROOT),
        "git_commit_at_start": run_info.get("git_commit"),
        "fingerprint": fingerprint,
        "versions": library_versions(),
        "config": run_config
    }
    write_json(metrics, os.path.join(output_dir, "metrics.json"))
    write_json({"status": "completed", "epoch": summary["epochs_trained"]}, os.path.join(output_dir, "status.json"))
    print(f"Đã lưu kết quả vào {output_dir}")


if __name__ == "__main__":
    main()

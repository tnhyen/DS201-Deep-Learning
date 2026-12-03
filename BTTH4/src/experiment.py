"""
    Điều phối một lần thí nghiệm (dùng chung cho main.py, notebook Kaggle và checks.py):
    - check_data: kiểm tra số cặp câu và SHA-256 của small-PhoMT
    - run_experiment: dữ liệu -> vocabulary -> train (resume, time budget) -> đánh giá test -> metrics.json
    - train_on_kaggle: khôi phục checkpoint phiên trước, tính time budget của session, luôn đóng gói checkpoint
    - validate_results: kiểm tra 3 kết quả đủ điều kiện so sánh (notebook 05)
"""
import hashlib
import json
import os
import re
import subprocess
import time

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import atomic_write_text, clear_run_dir, package_checkpoint, restore_checkpoint
from .dataset import PhoMTDataset, collate_fn, load_pairs
from .metrics import rouge_by_length
from .models import build_model
from .trainer import evaluate, fit, load_resume_checkpoint
from .utils import (count_parameters, find_data_dir, get_device, git_commit, library_versions,
                    load_config, seed_worker, set_seed, sha256)
from .vocab import PAD_IDX, Vocab

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "configs", "base.yaml")
N_TEST_SAMPLES = 10   # câu dịch minh họa lưu trong test_samples.json

# số cặp câu và SHA-256 của bản small-PhoMT dùng khi phát triển (tải từ Drive của đề bài)
EXPECTED_DATA = {
    "train": (20000, "f643c83f1ce3c9781eb5e03ed3ea56406abd4d877fde965d60c0a213d3906cba"),
    "dev": (2000, "fceab11b93c92167887c90f22ccc2f08c9ac8cb1c7786decc544ae90de1c23f9"),
    "test": (2000, "1c63903af344ead37b85e2a51487e71bf44c0ceed7797b5979a9551282d83d1a"),
}

# file quyết định kết quả thực nghiệm: hai commit có các file này giống hệt nhau được coi là tương đương
# (chỉ khác cách tổ chức code / notebook). Cấu hình, dữ liệu và vocabulary được so riêng qua metrics.json.
EXPERIMENT_FILES = ["configs/base.yaml", "src/vocab.py", "src/dataset.py", "src/metrics.py", "src/trainer.py",
                    "src/models/__init__.py", "src/models/encoder.py", "src/models/seq2seq.py",
                    "src/models/bahdanau.py", "src/models/luong.py"]


def write_json(obj, path: str):
    atomic_write_text(json.dumps(obj, ensure_ascii=False, indent=2), path)


def check_data(data_dir: str) -> list[dict]:
    rows = []
    for split, (n_expected, sha_expected) in EXPECTED_DATA.items():
        path = os.path.join(data_dir, f"small-{split}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, encoding="utf-8") as f:
            n = len(json.load(f))
        digest = sha256(path)
        if n != n_expected or digest != sha_expected:
            raise ValueError(f"{path}: {n} cặp / sha256 {digest[:12]}..., kỳ vọng {n_expected} / {sha_expected[:12]}...")
        rows.append({"split": split, "số cặp câu": n, "sha256": digest[:16]})
    return rows


def resolve_data_dir(data_dir: str, train_file: str) -> str:
    if not os.path.isabs(data_dir) and not os.path.exists(data_dir):
        data_dir = os.path.join(ROOT, data_dir)
    if os.path.exists(os.path.join(data_dir, train_file)):
        return data_dir
    found = find_data_dir(data_dir, train_file) if os.path.isdir(data_dir) else None
    if found is None:
        raise FileNotFoundError(f"Không tìm thấy {train_file} trong {data_dir}. Truyền --data_dir đúng thư mục dữ liệu.")
    return found


def load_data(data_cfg: dict, limit: int | None = None) -> tuple[dict, dict]:
    '''trả về (files, pairs) của 3 tập train / dev / test'''
    data_dir = resolve_data_dir(data_cfg["data_dir"], data_cfg["train_file"])
    files = {split: os.path.join(data_dir, data_cfg[f"{split}_file"]) for split in ["train", "dev", "test"]}
    missing = [path for path in files.values() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"Thiếu file dữ liệu: {missing}")
    pairs = {split: load_pairs(path, data_cfg["src_language"], data_cfg["tgt_language"]) for split, path in files.items()}
    if limit:
        pairs = {split: items[:limit] for split, items in pairs.items()}
    return files, pairs


def build_vocabs(train_pairs: list[dict], min_freq: int) -> tuple[Vocab, Vocab]:
    # Vocabulary chỉ xây từ tập train để tránh rò rỉ dữ liệu dev/test
    return Vocab.build([p["src"] for p in train_pairs], min_freq), Vocab.build([p["tgt"] for p in train_pairs], min_freq)


def run_experiment(
        model_name: str,
        data_dir: str | None = None,
        output_dir: str = os.path.join(ROOT, "outputs"),
        config_path: str = CONFIG_PATH,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        limit: int | None = None,
        device: str | None = None,
        time_budget_hours: float | None = None,
        no_resume: bool = False
    ) -> dict:
    '''
        Train (hoặc train tiếp từ last.pth trong output_dir/<model>) rồi đánh giá trên test.
        Trả về {"completed", "run_dir", "metrics"}; completed=False khi dừng vì hết time budget (đã lưu last.pth).
    '''
    start_time = time.time()
    config = load_config(config_path, {"data.data_dir": data_dir, "train.max_epochs": max_epochs, "train.batch_size": batch_size})
    data_cfg, train_cfg = config["data"], config["train"]
    set_seed(config["seed"])
    device = get_device(device)

    output_dir = os.path.join(output_dir, model_name)
    os.makedirs(output_dir, exist_ok=True)

    files, pairs = load_data(data_cfg, limit)
    print(f"Device: {device} | data: {os.path.dirname(files['train'])} | " + ", ".join(f"{k}={len(v)}" for k, v in pairs.items()))
    src_vocab, tgt_vocab = build_vocabs(pairs["train"], data_cfg["min_freq"])
    print(f"Vocab: {data_cfg['src_language']}={len(src_vocab)}, {data_cfg['tgt_language']}={len(tgt_vocab)}")

    # data_dir không đưa vào cấu hình so khớp khi resume (đường dẫn Kaggle có thể đổi giữa các phiên)
    run_config = {"model_name": model_name, "limit": limit, **config,
                  "data": {k: v for k, v in data_cfg.items() if k != "data_dir"}}
    fingerprint = {
        "data_sha256": {split: sha256(path) for split, path in files.items()},
        "src_vocab_sha256": src_vocab.sha256(),
        "tgt_vocab_sha256": tgt_vocab.sha256(),
        "limit": limit
    }

    # Kiểm tra checkpoint cũ trước khi ghi config / vocab
    if no_resume:
        removed = clear_run_dir(output_dir)
        if removed:
            print(f"no_resume: đã xóa {removed} trong {output_dir}")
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
        print(f"Checkpoint bắt đầu ở commit {run_info.get('git_commit')}, code hiện tại là {git_commit(ROOT)} "
              f"(notebook 05 kiểm tra hai commit tương đương về logic thực nghiệm)")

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

    model = build_model(model_name, len(src_vocab), len(tgt_vocab), config["model"]).to(device)
    n_params = count_parameters(model)
    print(f"Model: {model_name} | {n_params:,} tham số")

    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    deadline = start_time + time_budget_hours * 3600 if time_budget_hours else None
    summary = fit(model, train_dataloader, dev_dataloader, optimizer, loss_fn, tgt_vocab, device,
                  train_cfg, output_dir, run_config, fingerprint, generator, resume_ckpt, deadline)

    if not summary["completed"]:
        write_json({"status": "incomplete", "epoch": summary["epochs_trained"]}, os.path.join(output_dir, "status.json"))
        print("CHƯA TRAIN XONG: đã lưu last.pth. Khôi phục checkpoint ở session mới và chạy lại.")
        return {"completed": False, "run_dir": output_dir, "metrics": None}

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
        "model": model_name,
        "run_type": "smoke" if limit else "full",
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
    return {"completed": True, "run_dir": output_dir, "metrics": metrics}


def train_on_kaggle(
        model_name: str,
        data_dir: str,
        session_start: float,
        old_checkpoint: str = "",
        work_dir: str = "/kaggle/working",
        time_limit_hours: float = 12.0,
        safety_margin_hours: float = 1.0
    ) -> dict:
    '''
        - old_checkpoint: thư mục / checkpoints_<model>.zip của phiên trước -> train tiếp (hoặc chỉ đánh giá lại nếu đã train xong)
        - time budget = giới hạn session - dự phòng (đánh giá test, đóng gói, Kaggle lưu output) - thời gian đã dùng
        - luôn đóng gói checkpoints_<model>.zip, kể cả khi train lỗi giữa chừng
    '''
    run_dir = os.path.join(work_dir, "outputs", model_name)
    if old_checkpoint and not os.path.exists(os.path.join(run_dir, "last.pth")):
        restore_checkpoint(old_checkpoint, run_dir, model_name)
    budget = time_limit_hours - safety_margin_hours - (time.time() - session_start) / 3600
    checkpoint_zip = os.path.join(work_dir, f"checkpoints_{model_name}.zip")
    try:
        result = run_experiment(model_name, data_dir, os.path.join(work_dir, "outputs"), time_budget_hours=budget)
    finally:
        if os.path.exists(os.path.join(run_dir, "last.pth")):
            print("Đã đóng gói:", package_checkpoint(run_dir, checkpoint_zip), "->", checkpoint_zip)
    if not result["completed"]:
        raise RuntimeError(f"Hết thời gian session, đã lưu last.pth. Train tiếp ở version mới với OLD_CHECKPOINT (xem README).")
    return result


def experiment_files_sha256(commit: str, lab_dir: str = ROOT) -> str:
    '''SHA-256 của các file trong EXPERIMENT_FILES tại một commit (đọc bằng git show).'''
    digest = hashlib.sha256()
    for path in EXPERIMENT_FILES:
        content = subprocess.run(["git", "-C", lab_dir, "show", f"{commit}:./{path}"], check=True, capture_output=True).stdout
        digest.update(path.encode() + b"\0" + content + b"\0")
    return digest.hexdigest()


def validate_results(metrics: dict[str, dict], config_path: str = CONFIG_PATH, expected_test_sentences: int = 2000,
                     lab_dir: str = ROOT) -> list[dict]:
    '''
        Kết quả của các mô hình chỉ được so sánh khi: là bản train chính thức, cấu hình đúng configs/base.yaml, cùng dữ liệu,
        vocabulary, seed, tập test, và mọi commit đã dùng để train tương đương về logic thực nghiệm (EXPERIMENT_FILES giống nhau).
        Trả về bảng commit của từng mô hình; không hợp lệ -> ValueError.
    '''
    base = load_config(config_path)
    expected_config = {"data": {k: v for k, v in base["data"].items() if k != "data_dir"},
                       "model": base["model"], "train": base["train"], "seed": base["seed"]}
    problems, rows, hashes = [], [], {}

    def check_same(label, getter):
        values = {m: json.dumps(getter(x), sort_keys=True, ensure_ascii=False) for m, x in metrics.items()}
        if len(set(values.values())) > 1:
            problems.append(f"{label} khác nhau giữa các mô hình: " + ", ".join(f"{m}={v[:80]}" for m, v in values.items()))

    for m, x in metrics.items():
        if x.get("model") != m or x["config"].get("model_name") != m:
            problems.append(f"{m}: metrics.json là của mô hình {x.get('model')}")
        if x.get("run_type") != "full" or x["config"].get("limit") is not None:
            problems.append(f"{m}: là kết quả smoke test (run_type={x.get('run_type')}, limit={x['config'].get('limit')})")
        if {k: x["config"][k] for k in expected_config} != expected_config:
            problems.append(f"{m}: cấu hình khác configs/base.yaml")
        if x.get("num_test_sentences") != expected_test_sentences:
            problems.append(f"{m}: {x.get('num_test_sentences')} câu test, kỳ vọng {expected_test_sentences}")
        commits = {"bắt đầu train": x.get("git_commit_at_start") or "", "kết thúc": x.get("git_commit") or ""}
        for when, commit in commits.items():
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                problems.append(f"{m}: commit lúc {when} không hợp lệ hoặc code đã sửa so với commit ({commit!r})")
                continue
            if commit not in hashes:
                try:
                    hashes[commit] = experiment_files_sha256(commit, lab_dir)
                except subprocess.CalledProcessError:
                    problems.append(f"{m}: không đọc được commit {commit[:12]} trong repo (chưa fetch?)")
                    continue
        rows.append({"mô hình": m, "commit bắt đầu train": commits["bắt đầu train"][:12],
                     "commit kết thúc": commits["kết thúc"][:12],
                     "logic thực nghiệm": (hashes.get(commits["kết thúc"]) or "?")[:12]})

    if len(set(hashes.values())) > 1:
        problems.append("các commit dùng để train khác nhau về logic thực nghiệm: "
                        + ", ".join(f"{c[:12]}={h[:12]}" for c, h in hashes.items()))
    check_same("SHA-256 dữ liệu", lambda x: x["fingerprint"]["data_sha256"])
    check_same("vocabulary", lambda x: [x["fingerprint"]["src_vocab_sha256"], x["fingerprint"]["tgt_vocab_sha256"]])
    check_same("thứ tự câu tham chiếu (hash)", lambda x: x["test_references_sha256"])
    if problems:
        raise ValueError("Kết quả không hợp lệ để so sánh:\n- " + "\n- ".join(problems))
    return rows

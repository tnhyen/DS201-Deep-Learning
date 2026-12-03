import csv
import io
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import RUN_ARTIFACTS, atomic_save, atomic_write_text
from .metrics import rouge_l
from .utils import sha256
from .vocab import Vocab, tokenize


def train_one_epoch(
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: torch.device,
        epoch: int,
        grad_clip: float = 1.0,
        teacher_forcing_ratio: float = 1.0
    ) -> float:
    model.train()
    total_loss, total_tokens = 0.0, 0
    with tqdm(dataloader, desc=f"Epoch {epoch} - Training") as pbar:
        for batch in pbar:
            src_ids = batch["src_ids"].to(device)
            tgt_ids = batch["tgt_ids"].to(device)
            # Teacher forcing: input = <bos> y1 ... y_{n-1}, nhãn = y1 ... y_n <eos>
            tgt_input, tgt_output = tgt_ids[:, :-1], tgt_ids[:, 1:]

            logits = model(src_ids, batch["src_lengths"], tgt_input, teacher_forcing_ratio)   # (bs, len, vocab)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            n_tokens = int((tgt_output != loss_fn.ignore_index).sum())
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
            pbar.set_postfix(loss=total_loss / total_tokens)
    return total_loss / total_tokens


@torch.no_grad()
def evaluate(
        model: nn.Module,
        dataloader: DataLoader,
        loss_fn: nn.Module,
        tgt_vocab: Vocab,
        device: torch.device,
        max_decode_len: int = 200,
        desc: str = "Evaluating"
    ) -> dict:
    '''
        loss: teacher forcing trên tập đánh giá
        rouge_l: greedy decoding, so với câu tham chiếu gốc (đã tokenize, không thay <unk>)
    '''
    model.eval()
    total_loss, total_tokens = 0.0, 0
    predictions = []
    for batch in tqdm(dataloader, desc=desc):
        src_ids = batch["src_ids"].to(device)
        src_lengths = batch["src_lengths"]
        tgt_ids = batch["tgt_ids"].to(device)
        tgt_input, tgt_output = tgt_ids[:, :-1], tgt_ids[:, 1:]

        logits = model(src_ids, src_lengths, tgt_input)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))
        n_tokens = int((tgt_output != loss_fn.ignore_index).sum())
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

        predicted_ids, _ = model.predict(src_ids, src_lengths, max_decode_len)
        for src_text, ref_text, ids in zip(batch["src_text"], batch["tgt_text"], predicted_ids.tolist()):
            hypothesis = tgt_vocab.decode(ids)
            reference = tokenize(ref_text)
            predictions.append({
                "source": src_text,
                "reference": " ".join(reference),
                "hypothesis": " ".join(hypothesis),
                "rouge_l": rouge_l(hypothesis, reference)["f1"]
            })

    # ROUGE-L từng câu đã tính ở trên, điểm của tập = trung bình
    score = sum(p["rouge_l"] for p in predictions) / len(predictions)
    return {"loss": total_loss / total_tokens, "rouge_l": score, "predictions": predictions}


@torch.no_grad()
def translate_sentence(
        model: nn.Module,
        sentence: str,
        src_vocab: Vocab,
        tgt_vocab: Vocab,
        device: torch.device,
        max_decode_len: int = 200
    ):
    '''trả về (token nguồn, token dịch, attention (len_dịch, len_nguồn) hoặc None)'''
    model.eval()
    src_ids = torch.tensor([src_vocab.encode(sentence)], dtype=torch.long, device=device)
    src_lengths = torch.tensor([src_ids.size(1)])
    predicted_ids, attentions = model.predict(src_ids, src_lengths, max_decode_len)
    hypothesis = tgt_vocab.decode(predicted_ids[0].tolist())
    src_tokens = ["<bos>"] + tokenize(sentence) + ["<eos>"]
    if attentions is not None:
        # giữ các bước sinh token của câu dịch + bước sinh <eos>
        attentions = attentions[0, :len(hypothesis) + 1].cpu().numpy()
    return src_tokens, hypothesis, attentions


def get_rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def save_history(history: list[dict], path: str):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(history[0].keys()))
    writer.writeheader()
    writer.writerows(history)
    atomic_write_text(buffer.getvalue(), path)


def comparable_config(config: dict) -> dict:
    # Được phép đổi các tham số này khi chạy tiếp (ví dụ tăng max_epochs), không ảnh hưởng mô hình đang train
    ignored = {"max_epochs", "num_workers", "eval_batch_size"}
    return {**config, "train": {k: v for k, v in config["train"].items() if k not in ignored}}


def load_resume_checkpoint(run_dir: str, run_config: dict, fingerprint: dict, device: torch.device) -> dict | None:
    '''
        Kiểm tra checkpoint cũ trong run_dir TRƯỚC khi ghi bất kỳ file nào:
        - không có artifact nào -> None (train mới)
        - có artifact nhưng thiếu last.pth / best.pth -> lỗi, tránh ghi đè kết quả cũ
        - last.pth khác cấu hình, khác hash dữ liệu / vocabulary -> lỗi
    '''
    last_path = os.path.join(run_dir, "last.pth")
    existing = [name for name in RUN_ARTIFACTS if os.path.exists(os.path.join(run_dir, name))]
    if not os.path.exists(last_path):
        if existing:
            raise FileExistsError(f"{run_dir} đã có {existing} nhưng không có last.pth nên không chạy tiếp được. "
                                  f"Dùng --output_dir khác, hoặc --no_resume để xóa và train lại.")
        return None
    if not os.path.exists(os.path.join(run_dir, "best.pth")):
        raise FileNotFoundError(f"Có {last_path} nhưng thiếu best.pth. Dùng --no_resume để train lại.")

    ckpt = torch.load(last_path, map_location=device, weights_only=False)
    if comparable_config(ckpt["config"]) != comparable_config(run_config):
        raise ValueError(f"{last_path} khác cấu hình hiện tại. Dùng --output_dir khác hoặc --no_resume.")
    old_fp = ckpt.get("fingerprint")
    if old_fp != fingerprint:
        diff = sorted(k for k in set(fingerprint) | set(old_fp or {}) if (old_fp or {}).get(k) != fingerprint.get(k))
        raise ValueError(f"{last_path} được train với dữ liệu / vocabulary khác (khác ở: {diff}). Không chạy tiếp.")
    for name, key in [("src_vocab.json", "src_vocab_sha256"), ("tgt_vocab.json", "tgt_vocab_sha256")]:
        path = os.path.join(run_dir, name)
        if os.path.exists(path) and sha256(path) != fingerprint[key]:
            raise ValueError(f"{path} không khớp hash trong checkpoint")
    return ckpt


def fit(
        model: nn.Module,
        train_dataloader: DataLoader,
        dev_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        tgt_vocab: Vocab,
        device: torch.device,
        train_config: dict,
        output_dir: str,
        run_config: dict,
        fingerprint: dict,
        generator: torch.Generator,
        resume_ckpt: dict | None = None,
        deadline: float | None = None
    ) -> dict:
    '''
        - chọn best model theo ROUGE-L trên dev, lưu best.pth
        - lưu last.pth cuối mỗi epoch (atomic) gồm model, optimizer, RNG Python/NumPy/PyTorch/CUDA
          và RNG của train DataLoader, để chạy tiếp cho kết quả giống chạy liền mạch
        - early stopping khi dev ROUGE-L không tăng sau `patience` epoch
        - deadline (time.time()): trước MỖI epoch, nếu thời điểm hiện tại + 1.2 x epoch lâu nhất đã đo
          vượt deadline thì không bắt đầu epoch mới, trả về completed=False. Khoảng dự phòng cho đánh giá test,
          đóng gói và lưu output nằm ngoài deadline (do nơi gọi trừ ra). Mọi file cần để chạy tiếp đã được ghi
          (atomic) ở cuối epoch trước, nên không phụ thuộc vào việc chương trình được kết thúc êm.
    '''
    best_path = os.path.join(output_dir, "best.pth")
    last_path = os.path.join(output_dir, "last.pth")

    epoch, best_score, best_epoch, patience, elapsed = 0, -1.0, 0, 0, 0.0
    history = []

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        set_rng_state(resume_ckpt["rng_state"])
        generator.set_state(resume_ckpt["generator_state"].cpu())   # map_location có thể đưa state lên GPU
        epoch, best_score, best_epoch = resume_ckpt["epoch"], resume_ckpt["best_score"], resume_ckpt["best_epoch"]
        patience, elapsed, history = resume_ckpt["patience"], resume_ckpt["elapsed"], resume_ckpt["history"]
        print(f"Resume từ epoch {epoch} (best dev ROUGE-L = {best_score:.4f} ở epoch {best_epoch})")

    completed = True
    while epoch < train_config["max_epochs"] and patience < train_config["patience"]:
        # ước lượng thời gian 1 epoch từ các epoch đã chạy (kể cả trước khi resume)
        longest_epoch = max((h["epoch_sec"] for h in history), default=None)
        if deadline is not None and (time.time() >= deadline or
                                     (longest_epoch is not None and time.time() + 1.2 * longest_epoch > deadline)):
            print(f"Không đủ thời gian cho thêm 1 epoch, dừng sau epoch {epoch}. Chạy lại cùng lệnh ở session mới để train tiếp.")
            completed = False
            break
        epoch += 1
        start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_loss = train_one_epoch(
            model, train_dataloader, optimizer, loss_fn, device, epoch,
            train_config["grad_clip"], train_config["teacher_forcing_ratio"]
        )
        dev = evaluate(model, dev_dataloader, loss_fn, tgt_vocab, device,
                       train_config["max_decode_len"], desc=f"Epoch {epoch} - Evaluating")
        epoch_sec = time.time() - start
        elapsed += epoch_sec
        gpu_mem_mb = round(torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == "cuda" else None

        history.append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev["loss"], "dev_rouge_l": dev["rouge_l"],
                        "epoch_sec": round(epoch_sec, 1), "elapsed_sec": round(elapsed, 1), "max_gpu_mem_mb": gpu_mem_mb})
        print(f"Epoch {epoch}: train loss {train_loss:.4f} | dev loss {dev['loss']:.4f} | dev ROUGE-L {dev['rouge_l']:.4f} "
              f"| {epoch_sec:.0f}s | GPU mem {gpu_mem_mb} MB")
        for sample in dev["predictions"][:2]:
            print(f"  SRC: {sample['source'][:150]}\n  REF: {sample['reference'][:150]}\n  HYP: {sample['hypothesis'][:150]}")

        if dev["rouge_l"] > best_score:
            best_score, best_epoch, patience = dev["rouge_l"], epoch, 0
            atomic_save({"model": model.state_dict(), "epoch": epoch, "dev_rouge_l": best_score,
                         "config": run_config, "fingerprint": fingerprint}, best_path)
        else:
            patience += 1

        atomic_save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng_state": get_rng_state(),
            "generator_state": generator.get_state(),
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "patience": patience,
            "elapsed": elapsed,
            "history": history,
            "config": run_config,
            "fingerprint": fingerprint
        }, last_path)
        save_history(history, os.path.join(output_dir, "history.csv"))

    if patience >= train_config["patience"]:
        print(f"Early stopping: dev ROUGE-L không tăng sau {patience} epoch")

    if os.path.exists(best_path):
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        print(f"Đã nạp best model: epoch {best_epoch}, dev ROUGE-L = {best_score:.4f}")
    return {"completed": completed, "best_epoch": best_epoch, "best_dev_rouge_l": best_score, "epochs_trained": epoch,
            "train_time_sec": round(elapsed, 1), "history": history}


def load_trained(run_dir: str, device: torch.device, checkpoint: str = "best.pth"):
    '''Nạp lại mô hình đã train từ thư mục outputs/<model> (dùng trong notebook).'''
    import yaml
    from .models import build_model

    with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as f:
        config = yaml.safe_load(f)
    src_vocab = Vocab.load(os.path.join(run_dir, "src_vocab.json"))
    tgt_vocab = Vocab.load(os.path.join(run_dir, "tgt_vocab.json"))
    model = build_model(config["model_name"], len(src_vocab), len(tgt_vocab), config["model"]).to(device)
    ckpt = torch.load(os.path.join(run_dir, checkpoint), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.eval(), src_vocab, tgt_vocab, config

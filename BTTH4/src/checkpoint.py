"""
    Lưu / đóng gói / khôi phục checkpoint.
    - atomic save: ghi ra file tạm rồi os.replace, nếu session bị ngắt giữa chừng thì file cũ vẫn nguyên vẹn
    - checkpoints_<model>.zip: checkpoint + config + vocab + metadata, đủ để train tiếp ở session khác
    - results_<model>.zip: chỉ số liệu tổng hợp (metrics, history, config, biểu đồ loss/ROUGE-L), không chứa câu
      nào của PhoMT -> phần duy nhất được push GitHub. Câu dịch, attention heatmap, vocabulary, checkpoint ở Kaggle/Drive.
"""
import glob
import os
import shutil
import zipfile

import torch

RUN_ARTIFACTS = ["last.pth", "best.pth", "config.yaml", "src_vocab.json", "tgt_vocab.json",
                 "history.csv", "run_info.json", "status.json", "metrics.json", "test_predictions.json", "test_samples.json"]
CHECKPOINT_FILES = ["last.pth", "best.pth", "config.yaml", "src_vocab.json", "tgt_vocab.json",
                    "history.csv", "run_info.json", "status.json"]
REQUIRED_FOR_RESUME = ["last.pth", "best.pth", "config.yaml", "src_vocab.json", "tgt_vocab.json"]
RESULT_FILES = ["metrics.json", "history.csv", "config.yaml"]
RESULT_FIGURE_PATTERN = "*_history.png"   # heatmap attention có chữ của câu thật -> không đưa vào results


def atomic_save(obj, path: str):
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_write_text(text: str, path: str):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp_path, path)


def clear_run_dir(run_dir: str) -> list[str]:
    """Xóa artifact của lần chạy cũ (chỉ các file do main.py tạo), dùng khi --no_resume."""
    removed = []
    for name in RUN_ARTIFACTS:
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            os.remove(path)
            removed.append(name)
    return removed


def _write_zip(zip_path: str, members: dict[str, str]):
    tmp_path = f"{zip_path}.tmp"
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, path in members.items():
            zf.write(path, arcname)
    os.replace(tmp_path, zip_path)


def package_checkpoint(run_dir: str, zip_path: str) -> list[str]:
    missing = [name for name in REQUIRED_FOR_RESUME if not os.path.exists(os.path.join(run_dir, name))]
    if missing:
        raise FileNotFoundError(f"{run_dir} thiếu {missing}, không đóng gói checkpoint được")
    members = {name: os.path.join(run_dir, name) for name in CHECKPOINT_FILES if os.path.exists(os.path.join(run_dir, name))}
    _write_zip(zip_path, members)
    return list(members)


def package_results(run_dir: str, zip_path: str) -> list[str]:
    members = {name: os.path.join(run_dir, name) for name in RESULT_FILES if os.path.exists(os.path.join(run_dir, name))}
    if "metrics.json" not in members:
        raise FileNotFoundError(f"{run_dir} chưa có metrics.json (chưa train xong?)")
    for path in sorted(glob.glob(os.path.join(run_dir, "figures", RESULT_FIGURE_PATTERN))):
        members[f"figures/{os.path.basename(path)}"] = path
    _write_zip(zip_path, members)
    return list(members)


def _find_source(source: str, model_name: str) -> str:
    """Trả về file zip hoặc thư mục chứa last.pth của đúng mô hình."""
    if os.path.isfile(source):
        return source
    if not os.path.isdir(source):
        raise FileNotFoundError(f"Không tồn tại: {source}")
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(source, "**", "last.pth"), recursive=True)})
    zips = sorted(glob.glob(os.path.join(source, "**", f"checkpoints_{model_name}*.zip"), recursive=True))
    # Kaggle tự giải nén file zip khi tạo Dataset -> thường gặp dạng thư mục
    matched = [d for d in dirs if model_name in os.path.relpath(d, source).split(os.sep) or model_name in os.path.basename(d)]
    candidates = matched or (dirs if len(dirs) == 1 else []) or zips
    if len(candidates) != 1:
        raise FileNotFoundError(f"Tìm thấy {len(candidates)} checkpoint cho '{model_name}' trong {source}: "
                                f"{candidates or dirs + zips}. Hãy trỏ thẳng tới thư mục / file zip cần dùng.")
    return candidates[0]


def restore_checkpoint(source: str, run_dir: str, model_name: str, overwrite: bool = False) -> list[str]:
    '''
        Chép checkpoint từ phiên trước (thư mục hoặc checkpoints_<model>.zip) vào run_dir để main.py train tiếp.
        Không ghi đè run_dir đang có last.pth trừ khi overwrite=True.
    '''
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "last.pth")) and not overwrite:
        raise FileExistsError(f"{run_dir} đã có last.pth, không ghi đè (overwrite=True nếu chắc chắn)")
    source = _find_source(source, model_name)

    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as zf:
            # chỉ lấy file theo tên đã biết, bỏ qua đường dẫn trong zip (tránh zip slip)
            members = {os.path.basename(m): m for m in zf.namelist() if os.path.basename(m) in CHECKPOINT_FILES}
            missing = [name for name in REQUIRED_FOR_RESUME if name not in members]
            if missing:
                raise FileNotFoundError(f"{source} thiếu {missing}")
            for name, member in members.items():
                with zf.open(member) as src, open(os.path.join(run_dir, name), "wb") as dst:
                    shutil.copyfileobj(src, dst)
            restored = list(members)
    else:
        missing = [name for name in REQUIRED_FOR_RESUME if not os.path.exists(os.path.join(source, name))]
        if missing:
            raise FileNotFoundError(f"{source} thiếu {missing}")
        restored = [name for name in CHECKPOINT_FILES if os.path.exists(os.path.join(source, name))]
        for name in restored:
            shutil.copy2(os.path.join(source, name), os.path.join(run_dir, name))

    ckpt = torch.load(os.path.join(run_dir, "last.pth"), map_location="cpu", weights_only=False)
    if ckpt["config"]["model_name"] != model_name:
        raise ValueError(f"Checkpoint là của mô hình '{ckpt['config']['model_name']}', không phải '{model_name}'")
    print(f"Đã khôi phục {restored} từ {source} (epoch {ckpt['epoch']})")
    return restored

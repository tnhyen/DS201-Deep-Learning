import hashlib
import os
import platform
import random
import subprocess
from importlib import metadata

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str, overrides: dict | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        section, name = key.split(".")
        config[section][name] = value
    return config


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(path: str = ".") -> str | None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "."], cwd=path, stderr=subprocess.DEVNULL, text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def library_versions() -> dict:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for package in ["numpy", "pandas", "matplotlib", "pyyaml", "tqdm"]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def find_data_dir(root: str, filename: str = "small-train.json") -> str | None:
    for current, _, files in os.walk(root):
        if filename in files:
            return current
    return None


def check_environment(expected_commit: str | None = None, repo_dir: str = ".", require_gpu: bool = True) -> dict:
    '''Kiểm tra code đúng commit (sạch), có GPU, PyTorch >= 2.0; trả về thông tin môi trường để in ra.'''
    if expected_commit is not None and git_commit(repo_dir) != expected_commit:
        raise RuntimeError(f"Code đang ở commit {git_commit(repo_dir)}, khác GIT_COMMIT = {expected_commit}")
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 0):
        raise RuntimeError(f"Cần PyTorch >= 2.0, môi trường đang có {torch.__version__}")
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError("Chưa bật GPU: Settings > Accelerator > GPU T4")
    info = {"commit": git_commit(repo_dir), **library_versions()}
    if torch.cuda.is_available():
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    return info


def parameter_table(model: torch.nn.Module) -> list[dict]:
    '''Số tham số theo từng khối con cấp 1 của mô hình (encoder, decoder, attention, ...).'''
    rows = [{"khối": name, "số tham số": count_parameters(module)} for name, module in model.named_children()
            if count_parameters(module) > 0]
    rows.append({"khối": "tổng", "số tham số": count_parameters(model)})
    return rows

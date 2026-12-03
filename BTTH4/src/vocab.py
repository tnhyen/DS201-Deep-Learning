import hashlib
import json
import re
import unicodedata
from collections import Counter
from typing import Iterable

PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

# Cùng tập dấu câu được tách riêng như vocab.py của code mẫu
PUNCTUATION_PATTERN = re.compile(r"([!?:;,\"'()\[\]/.\-$&*%])")


def normalize(sentence: str) -> str:
    sentence = unicodedata.normalize("NFC", sentence).replace("﻿", "")
    return " ".join(sentence.split())


def tokenize(sentence: str) -> list[str]:
    sentence = normalize(sentence).lower()
    sentence = PUNCTUATION_PATTERN.sub(r" \1 ", sentence)
    return sentence.split()


class Vocab:
    """Từ điển word-level cho một ngôn ngữ, chỉ xây từ tập train."""

    def __init__(self, itos: list[str]):
        if itos[:len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError(f"4 token đầu phải là {SPECIAL_TOKENS}")
        self.itos = list(itos)
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.pad_idx, self.bos_idx, self.eos_idx, self.unk_idx = PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX

    @classmethod
    def build(cls, sentences: Iterable[str], min_freq: int = 1) -> "Vocab":
        counter = Counter(token for sentence in sentences for token in tokenize(sentence))
        # Sắp theo tần suất giảm dần rồi theo chữ cái -> ID cố định giữa các lần chạy
        tokens = sorted((tok for tok, freq in counter.items() if freq >= min_freq), key=lambda tok: (-counter[tok], tok))
        return cls(SPECIAL_TOKENS + tokens)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, sentence: str, max_len: int | None = None) -> list[int]:
        ids = [self.stoi.get(token, self.unk_idx) for token in tokenize(sentence)]
        if max_len is not None:
            ids = ids[:max_len - 2]
        return [self.bos_idx] + ids + [self.eos_idx]

    def decode(self, ids: Iterable[int]) -> list[str]:
        tokens = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_idx:
                break
            if idx in (self.pad_idx, self.bos_idx):
                continue
            tokens.append(self.itos[idx])
        return tokens

    def to_json(self) -> str:
        return json.dumps(self.itos, ensure_ascii=False)

    def sha256(self) -> str:
        """Hash đúng bằng hash của file do save() ghi ra."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

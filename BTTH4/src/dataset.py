import json

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .vocab import PAD_IDX, Vocab, normalize


def load_pairs(path: str, src_language: str = "english", tgt_language: str = "vietnamese") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [{"src": normalize(item[src_language]), "tgt": normalize(item[tgt_language])} for item in data]


class PhoMTDataset(Dataset):
    def __init__(
            self,
            pairs: list[dict],
            src_vocab: Vocab,
            tgt_vocab: Vocab,
            max_len: int | None = None
        ):
        super().__init__()
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len   # chỉ cắt câu khi train, dev/test giữ nguyên

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]
        return {
            "src_ids": torch.tensor(self.src_vocab.encode(pair["src"], self.max_len), dtype=torch.long),
            "tgt_ids": torch.tensor(self.tgt_vocab.encode(pair["tgt"], self.max_len), dtype=torch.long),
            "src_text": pair["src"],
            "tgt_text": pair["tgt"]   # câu tham chiếu gốc, dùng khi tính ROUGE-L
        }


def collate_fn(items: list[dict]) -> dict:
    src_ids = [item["src_ids"] for item in items]
    tgt_ids = [item["tgt_ids"] for item in items]
    return {
        "src_ids": pad_sequence(src_ids, batch_first=True, padding_value=PAD_IDX),     # (bs, src_len)
        "src_lengths": torch.tensor([len(ids) for ids in src_ids], dtype=torch.long),  # (bs, )
        "tgt_ids": pad_sequence(tgt_ids, batch_first=True, padding_value=PAD_IDX),     # (bs, tgt_len)
        "src_text": [item["src_text"] for item in items],
        "tgt_text": [item["tgt_text"] for item in items]
    }

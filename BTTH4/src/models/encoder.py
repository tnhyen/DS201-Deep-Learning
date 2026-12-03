import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """LSTM nhiều lớp (một chiều) dùng chung cho cả 3 bài."""

    def __init__(
            self,
            vocab_size: int,
            embedding_dim: int,
            hidden_size: int,
            num_layers: int,
            dropout: float,
            pad_idx: int
        ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )

    def forward(self, src_ids: torch.Tensor, src_lengths: torch.Tensor):
        embedded = self.dropout(self.embedding(src_ids))                          # (bs, src_len, emb)
        packed = pack_padded_sequence(embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_outputs, (hidden, cell) = self.lstm(packed)                        # hidden, cell: (layers, bs, hid)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=src_ids.size(1))
        return outputs, (hidden, cell)                                             # outputs: (bs, src_len, hid)

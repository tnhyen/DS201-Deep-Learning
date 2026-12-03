import random

import torch
from torch import nn

from .encoder import Encoder


class Seq2SeqLSTM(nn.Module):
    """
        Bài 1: Encoder-Decoder LSTM không attention.
        Lớp này cũng là lớp cha của 2 mô hình attention: forward (teacher forcing) và
        predict (greedy) dùng chung, mỗi mô hình con chỉ viết lại decode_step.
    """

    def __init__(
            self,
            src_vocab_size: int,
            tgt_vocab_size: int,
            embedding_dim: int = 256,
            hidden_size: int = 256,
            num_layers: int = 3,
            dropout: float = 0.1,
            pad_idx: int = 0,
            bos_idx: int = 1,
            eos_idx: int = 2
        ):
        super().__init__()
        self.tgt_vocab_size = tgt_vocab_size
        self.hidden_size = hidden_size
        self.pad_idx, self.bos_idx, self.eos_idx = pad_idx, bos_idx, eos_idx

        self.encoder = Encoder(src_vocab_size, embedding_dim, hidden_size, num_layers, dropout, pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embedding_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.LSTM(
            input_size=self.decoder_input_size(embedding_dim),
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )
        self.output_head = nn.Linear(self.output_input_size(), tgt_vocab_size)

    def decoder_input_size(self, embedding_dim: int) -> int:
        return embedding_dim

    def output_input_size(self) -> int:
        return self.hidden_size

    def encode(self, src_ids: torch.Tensor, src_lengths: torch.Tensor):
        outputs, state = self.encoder(src_ids, src_lengths)
        memory = {
            "outputs": outputs,                  # (bs, src_len, hid)
            "mask": src_ids != self.pad_idx      # (bs, src_len), True = token thật
        }
        # Decoder nhận hidden state và cell state cuối của encoder (cùng số lớp, cùng hidden size)
        return memory, state

    def decode_step(self, input_ids: torch.Tensor, state: tuple, memory: dict):
        '''
            input_ids: (bs, ) token ở bước trước
            trả về logits (bs, vocab), state mới, attention weights (bs, src_len) hoặc None
        '''
        embedded = self.dropout(self.tgt_embedding(input_ids)).unsqueeze(1)    # (bs, 1, emb)
        output, state = self.decoder(embedded, state)                          # (bs, 1, hid)
        logits = self.output_head(self.dropout(output.squeeze(1)))             # (bs, vocab)
        return logits, state, None

    # Seq2Seq và Luong: khi teacher forcing 100%, decoder LSTM không phụ thuộc vào dự đoán của chính nó
    # nên chạy được cả chuỗi trong 1 lần gọi (cuDNN). Bahdanau cần c_t từ s_{t-1} nên phải chạy từng bước.
    parallel_teacher_forcing = True

    def decode_parallel(self, tgt_input_ids: torch.Tensor, state: tuple, memory: dict) -> torch.Tensor:
        embedded = self.dropout(self.tgt_embedding(tgt_input_ids))            # (bs, tgt_len, emb)
        outputs, _ = self.decoder(embedded, state)                             # (bs, tgt_len, hid)
        return self.output_head(self.dropout(outputs))                         # (bs, tgt_len, vocab)

    def decode_stepwise(
            self,
            tgt_input_ids: torch.Tensor,
            state: tuple,
            memory: dict,
            teacher_forcing_ratio: float = 1.0
        ) -> torch.Tensor:
        input_ids = tgt_input_ids[:, 0]                                        # <bos>
        logits = []
        for t in range(tgt_input_ids.size(1)):
            step_logits, state, _ = self.decode_step(input_ids, state, memory)
            logits.append(step_logits)
            if t + 1 < tgt_input_ids.size(1):
                use_teacher = teacher_forcing_ratio >= 1.0 or random.random() < teacher_forcing_ratio
                input_ids = tgt_input_ids[:, t + 1] if use_teacher else step_logits.argmax(-1)
        return torch.stack(logits, dim=1)                                      # (bs, tgt_len, vocab)

    def forward(
            self,
            src_ids: torch.Tensor,
            src_lengths: torch.Tensor,
            tgt_input_ids: torch.Tensor,
            teacher_forcing_ratio: float = 1.0
        ) -> torch.Tensor:
        '''
            tgt_input_ids = tgt[:, :-1] (bắt đầu bằng <bos>), nhãn tương ứng là tgt[:, 1:]
            trả về logits: (bs, tgt_len - 1, vocab)
        '''
        memory, state = self.encode(src_ids, src_lengths)
        if teacher_forcing_ratio >= 1.0 and self.parallel_teacher_forcing:
            return self.decode_parallel(tgt_input_ids, state, memory)
        return self.decode_stepwise(tgt_input_ids, state, memory, teacher_forcing_ratio)

    @torch.no_grad()
    def predict(self, src_ids: torch.Tensor, src_lengths: torch.Tensor, max_len: int = 200):
        '''
            Greedy decoding, dừng khi mọi câu đã sinh <eos> hoặc đủ max_len token.
            trả về predicted_ids: (bs, out_len), attentions: (bs, out_len, src_len) hoặc None
        '''
        memory, state = self.encode(src_ids, src_lengths)
        bs = src_ids.size(0)
        input_ids = torch.full((bs, ), self.bos_idx, dtype=torch.long, device=src_ids.device)
        finished = torch.zeros(bs, dtype=torch.bool, device=src_ids.device)
        predicted_ids, attentions = [], []
        for _ in range(max_len):
            logits, state, attn = self.decode_step(input_ids, state, memory)
            input_ids = logits.argmax(dim=-1)                                  # (bs, )
            input_ids = input_ids.masked_fill(finished, self.pad_idx)          # câu đã xong chỉ sinh <pad>
            predicted_ids.append(input_ids)
            if attn is not None:
                attentions.append(attn)
            finished |= input_ids == self.eos_idx
            if finished.all():
                break
        predicted_ids = torch.stack(predicted_ids, dim=1)
        attentions = torch.stack(attentions, dim=1) if attentions else None
        return predicted_ids, attentions

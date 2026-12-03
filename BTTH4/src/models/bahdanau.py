import torch
from torch import nn

from .seq2seq import Seq2SeqLSTM


class BahdanauAttention(nn.Module):
    """Additive attention: e_ti = v^T tanh(W_s s_{t-1} + W_h h_i)."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.W_s = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_h = nn.Linear(hidden_size, hidden_size, bias=True)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor):
        '''
            query: (bs, hid) = s_{t-1}
            keys: (bs, src_len, hid) = W_h h_i (tính sẵn 1 lần cho cả câu)
            values: (bs, src_len, hid) = h_i
            mask: (bs, src_len)
        '''
        scores = self.v(torch.tanh(self.W_s(query).unsqueeze(1) + keys)).squeeze(-1)   # (bs, src_len)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)                                          # (bs, src_len)
        context = torch.bmm(weights.unsqueeze(1), values).squeeze(1)                    # (bs, hid)
        return context, weights


class BahdanauSeq2Seq(Seq2SeqLSTM):
    """
        Bài 2: tính attention từ trạng thái decoder ở bước trước (s_{t-1}, lớp trên cùng),
        ghép context c_t với embedding của token trước làm đầu vào LSTM decoder, rồi mới cập nhật decoder.
    """

    parallel_teacher_forcing = False   # c_t tính từ s_{t-1} -> luôn decode tuần tự

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attention = BahdanauAttention(self.hidden_size)

    def decoder_input_size(self, embedding_dim: int) -> int:
        return embedding_dim + self.hidden_size

    def output_input_size(self) -> int:
        return 2 * self.hidden_size

    def encode(self, src_ids: torch.Tensor, src_lengths: torch.Tensor):
        memory, state = super().encode(src_ids, src_lengths)
        memory["keys"] = self.attention.W_h(memory["outputs"])               # (bs, src_len, hid)
        return memory, state

    def decode_step(self, input_ids: torch.Tensor, state: tuple, memory: dict):
        hidden, _ = state                                                     # (layers, bs, hid)
        context, weights = self.attention(hidden[-1], memory["keys"], memory["outputs"], memory["mask"])
        embedded = self.dropout(self.tgt_embedding(input_ids))               # (bs, emb)
        rnn_input = torch.cat([embedded, context], dim=-1).unsqueeze(1)      # (bs, 1, emb + hid)
        output, state = self.decoder(rnn_input, state)                       # (bs, 1, hid)
        output = torch.cat([output.squeeze(1), context], dim=-1)             # (bs, 2 * hid)
        logits = self.output_head(self.dropout(output))                      # (bs, vocab)
        return logits, state, weights

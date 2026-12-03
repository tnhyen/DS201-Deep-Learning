import torch
from torch import nn

from .seq2seq import Seq2SeqLSTM


class LuongAttention(nn.Module):
    """Global attention, score dot: h_t^T h_s hoặc general: h_t^T W_a h_s."""

    def __init__(self, hidden_size: int, score: str = "dot"):
        super().__init__()
        if score not in ("dot", "general"):
            raise ValueError(f"score phải là 'dot' hoặc 'general', nhận '{score}'")
        self.score = score
        if score == "general":
            self.W_a = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, query: torch.Tensor, values: torch.Tensor, mask: torch.Tensor):
        '''
            query: (bs, tgt_len, hid) = h_t (trạng thái decoder hiện tại, tgt_len = 1 khi decode từng bước)
            values: (bs, src_len, hid) = h_s
            mask: (bs, src_len)
        '''
        keys = self.W_a(values) if self.score == "general" else values
        scores = torch.bmm(query, keys.transpose(1, 2))                                  # (bs, tgt_len, src_len)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)                                          # (bs, tgt_len, src_len)
        context = torch.bmm(weights, values)                                             # (bs, tgt_len, hid)
        return context, weights


class LuongSeq2Seq(Seq2SeqLSTM):
    """
        Bài 3: cập nhật decoder trước (h_t), sau đó tính attention từ h_t,
        h~_t = tanh(W_c [c_t; h_t]) rồi dự đoán token từ h~_t.
    """

    def __init__(self, *args, score: str = "dot", **kwargs):
        super().__init__(*args, **kwargs)
        self.attention = LuongAttention(self.hidden_size, score)
        self.W_c = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)

    def attend(self, decoder_outputs: torch.Tensor, memory: dict):
        context, weights = self.attention(decoder_outputs, memory["outputs"], memory["mask"])
        attentional_hidden = torch.tanh(self.W_c(torch.cat([context, decoder_outputs], dim=-1)))   # (bs, tgt_len, hid)
        return self.output_head(self.dropout(attentional_hidden)), weights                    # (bs, tgt_len, vocab)

    def decode_step(self, input_ids: torch.Tensor, state: tuple, memory: dict):
        embedded = self.dropout(self.tgt_embedding(input_ids)).unsqueeze(1)   # (bs, 1, emb)
        output, state = self.decoder(embedded, state)                          # (bs, 1, hid)
        logits, weights = self.attend(output, memory)
        return logits.squeeze(1), state, weights.squeeze(1)                    # (bs, vocab), (bs, src_len)

    def decode_parallel(self, tgt_input_ids: torch.Tensor, state: tuple, memory: dict) -> torch.Tensor:
        embedded = self.dropout(self.tgt_embedding(tgt_input_ids))            # (bs, tgt_len, emb)
        outputs, _ = self.decoder(embedded, state)                             # (bs, tgt_len, hid)
        logits, _ = self.attend(outputs, memory)
        return logits

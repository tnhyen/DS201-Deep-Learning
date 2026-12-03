import unittest

import torch
from torch import nn

from src.models import build_model
from src.vocab import BOS_IDX, EOS_IDX, PAD_IDX

MODEL_CONFIG = {"embedding_dim": 32, "hidden_size": 32, "num_layers": 3, "dropout": 0.0, "luong_score": "dot"}
VOCAB_SIZE = 12


def make_batch():
    # câu 2 ngắn hơn -> có padding ở cuối
    src = torch.tensor([[BOS_IDX, 4, 5, 6, 7, EOS_IDX], [BOS_IDX, 8, 9, EOS_IDX, PAD_IDX, PAD_IDX]])
    tgt = torch.tensor([[BOS_IDX, 7, 6, 5, 4, EOS_IDX], [BOS_IDX, 9, 8, EOS_IDX, PAD_IDX, PAD_IDX]])
    return src, torch.tensor([6, 4]), tgt


class TestModels(unittest.TestCase):
    def test_shapes_and_hidden_size(self):
        src, lengths, tgt = make_batch()
        for name in ["seq2seq", "bahdanau", "luong"]:
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = build_model(name, VOCAB_SIZE, VOCAB_SIZE, {**MODEL_CONFIG, "hidden_size": 256, "embedding_dim": 256})
                self.assertEqual(model.encoder.lstm.hidden_size, 256)
                self.assertEqual(model.decoder.hidden_size, 256)
                self.assertEqual(model.encoder.lstm.num_layers, 3)
                self.assertEqual(model.decoder.num_layers, 3)
                logits = model(src, lengths, tgt[:, :-1])
                self.assertEqual(tuple(logits.shape), (2, 5, VOCAB_SIZE))
                predicted, attn = model.predict(src, lengths, max_len=7)
                self.assertLessEqual(predicted.size(1), 7)
                if name == "seq2seq":
                    self.assertIsNone(attn)
                else:
                    self.assertEqual(tuple(attn.shape), (2, predicted.size(1), 6))
                    self.assertTrue(torch.allclose(attn.sum(-1), torch.ones_like(attn.sum(-1)), atol=1e-5))
                    self.assertTrue((attn[1, :, 4:] == 0).all())   # không chú ý vào padding

    def test_padding_does_not_change_output(self):
        src, lengths, tgt = make_batch()
        for name in ["seq2seq", "bahdanau", "luong"]:
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = build_model(name, VOCAB_SIZE, VOCAB_SIZE, MODEL_CONFIG).eval()
                with torch.no_grad():
                    batched = model(src, lengths, tgt[:, :-1])[1, :3]
                    single = model(src[1:, :4], lengths[1:], tgt[1:, :3])[0]
                self.assertTrue(torch.allclose(batched, single, atol=1e-5))

    def test_parallel_teacher_forcing_matches_stepwise(self):
        # Đối chiếu bản vectorize với vòng lặp từng bước (implementation cũ) khi tắt dropout: logits và gradient
        src, lengths, tgt = make_batch()
        for name, score in [("seq2seq", "dot"), ("luong", "dot"), ("luong", "general")]:
            with self.subTest(model=name, score=score):
                torch.manual_seed(0)
                model = build_model(name, VOCAB_SIZE, VOCAB_SIZE, {**MODEL_CONFIG, "luong_score": score}).train()
                self.assertTrue(model.parallel_teacher_forcing)
                parallel = model(src, lengths, tgt[:, :-1])
                grads_parallel = torch.autograd.grad(parallel.sum(), list(model.parameters()), allow_unused=True)
                memory, state = model.encode(src, lengths)
                stepwise = model.decode_stepwise(tgt[:, :-1], state, memory)
                grads_stepwise = torch.autograd.grad(stepwise.sum(), list(model.parameters()), allow_unused=True)
                self.assertTrue(torch.allclose(parallel, stepwise, atol=1e-5))
                for g1, g2 in zip(grads_parallel, grads_stepwise):
                    if g1 is not None:
                        self.assertTrue(torch.allclose(g1, g2, atol=1e-5))
        self.assertFalse(build_model("bahdanau", VOCAB_SIZE, VOCAB_SIZE, MODEL_CONFIG).parallel_teacher_forcing)

    def test_overfit_tiny_batch(self):
        # Mô hình đúng phải học thuộc được 2 câu (kiểm tra teacher forcing lệch 1 bước + greedy decoding)
        src, lengths, tgt = make_batch()
        loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
        for name in ["seq2seq", "bahdanau", "luong"]:
            with self.subTest(model=name):
                torch.manual_seed(0)
                model = build_model(name, VOCAB_SIZE, VOCAB_SIZE, MODEL_CONFIG)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
                model.train()
                for _ in range(150):
                    logits = model(src, lengths, tgt[:, :-1])
                    loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), tgt[:, 1:].reshape(-1))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                self.assertLess(loss.item(), 0.05)
                predicted, _ = model.eval().predict(src, lengths, max_len=10)
                self.assertEqual(predicted[0, :5].tolist(), [7, 6, 5, 4, EOS_IDX])
                self.assertEqual(predicted[1, :3].tolist(), [9, 8, EOS_IDX])


if __name__ == "__main__":
    unittest.main()

import unittest

from src.vocab import BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX, Vocab, tokenize


class TestVocab(unittest.TestCase):
    def test_tokenize_normalizes_unicode_and_punctuation(self):
        decomposed = "Toàn học,  ﻿vui!"   # dấu tổ hợp (NFD) + BOM
        self.assertEqual(tokenize(decomposed), ["toàn", "học", ",", "vui", "!"])

    def test_specials_and_stable_order(self):
        sentences = ["b a a", "c b a"]
        vocab = Vocab.build(sentences)
        self.assertEqual(vocab.itos[:4], ["<pad>", "<bos>", "<eos>", "<unk>"])
        self.assertEqual(vocab.itos[4:], ["a", "b", "c"])     # theo tần suất rồi chữ cái
        self.assertEqual(Vocab.build(list(reversed(sentences))).itos, vocab.itos)

    def test_encode_decode(self):
        vocab = Vocab.build(["tôi đi học ."])
        ids = vocab.encode("Tôi đi chơi .")
        self.assertEqual(ids[0], BOS_IDX)
        self.assertEqual(ids[-1], EOS_IDX)
        self.assertEqual(ids[3], UNK_IDX)
        self.assertEqual(vocab.decode(ids), ["tôi", "đi", "<unk>", "."])
        self.assertEqual(vocab.decode([BOS_IDX, vocab.stoi["học"], EOS_IDX, vocab.stoi["tôi"], PAD_IDX]), ["học"])

    def test_truncate_keeps_eos(self):
        vocab = Vocab.build(["a b c d e"])
        ids = vocab.encode("a b c d e", max_len=4)
        self.assertEqual(len(ids), 4)
        self.assertEqual(ids[-1], EOS_IDX)

    def test_save_load(self):
        import os
        import tempfile
        vocab = Vocab.build(["xin chào thế giới"])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "vocab.json")
            vocab.save(path)
            self.assertEqual(Vocab.load(path).stoi, vocab.stoi)


if __name__ == "__main__":
    unittest.main()

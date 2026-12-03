import unittest

from torch.utils.data import DataLoader

from src.dataset import PhoMTDataset, collate_fn
from src.vocab import BOS_IDX, EOS_IDX, PAD_IDX, Vocab

PAIRS = [
    {"src": "I go to school .", "tgt": "Tôi đi học ."},
    {"src": "Hello", "tgt": "Xin chào"},
]


class TestDataset(unittest.TestCase):
    def setUp(self):
        self.src_vocab = Vocab.build([p["src"] for p in PAIRS])
        self.tgt_vocab = Vocab.build([p["tgt"] for p in PAIRS])

    def test_batch_padding(self):
        dataset = PhoMTDataset(PAIRS, self.src_vocab, self.tgt_vocab)
        batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_fn)))
        self.assertEqual(tuple(batch["src_ids"].shape), (2, 7))
        self.assertEqual(batch["src_lengths"].tolist(), [7, 3])
        stoi = self.tgt_vocab.stoi
        self.assertEqual(batch["tgt_ids"][1].tolist(), [BOS_IDX, stoi["xin"], stoi["chào"], EOS_IDX, PAD_IDX, PAD_IDX])
        self.assertEqual(batch["tgt_text"], ["Tôi đi học .", "Xin chào"])

    def test_max_len_only_when_given(self):
        dataset = PhoMTDataset(PAIRS, self.src_vocab, self.tgt_vocab, max_len=4)
        self.assertEqual(len(dataset[0]["src_ids"]), 4)
        self.assertEqual(dataset[0]["src_ids"][-1].item(), EOS_IDX)
        self.assertEqual(len(PhoMTDataset(PAIRS, self.src_vocab, self.tgt_vocab)[0]["src_ids"]), 7)


if __name__ == "__main__":
    unittest.main()

import unittest

from src.metrics import corpus_rouge_l, lcs_length, rouge_by_length, rouge_l


class TestRougeL(unittest.TestCase):
    def test_lcs(self):
        self.assertEqual(lcs_length("a b c d".split(), "a c d".split()), 3)
        self.assertEqual(lcs_length([], ["a"]), 0)

    def test_identical(self):
        tokens = "tôi đi học".split()
        self.assertAlmostEqual(rouge_l(tokens, tokens)["f1"], 1.0)

    def test_vietnamese_tokens_are_kept(self):
        # rouge_score mặc định bỏ ký tự có dấu -> hai câu này sẽ bị coi là giống nhau
        self.assertAlmostEqual(rouge_l(["bà"], ["bạ"])["f1"], 0.0)

    def test_partial(self):
        score = rouge_l("tôi đi học".split(), "tôi học bài".split())   # LCS = 2
        self.assertAlmostEqual(score["precision"], 2 / 3)
        self.assertAlmostEqual(score["recall"], 2 / 3)
        self.assertAlmostEqual(score["f1"], 2 / 3)

    def test_empty_and_corpus(self):
        self.assertEqual(rouge_l([], ["a"])["f1"], 0.0)
        self.assertAlmostEqual(corpus_rouge_l([["a"], ["b"]], [["a"], ["c"]]), 0.5)


    def test_rouge_by_length(self):
        predictions = [{"reference": "a b", "rouge_l": 1.0}, {"reference": "a b c", "rouge_l": 0.5},
                       {"reference": " ".join(["x"] * 15), "rouge_l": 0.2}]
        result = rouge_by_length(predictions)
        self.assertEqual(result["1-10"], {"n": 2, "rouge_l": 0.75})
        self.assertEqual(result["11-20"], {"n": 1, "rouge_l": 0.2})
        self.assertEqual(result[">60"], {"n": 0, "rouge_l": None})


if __name__ == "__main__":
    unittest.main()

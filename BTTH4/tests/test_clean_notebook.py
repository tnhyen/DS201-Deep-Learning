import json
import os
import tempfile
import unittest

from clean_notebook import clean_notebook, find_leaks, load_corpus_ngrams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENTENCE_EN = "the quick brown fox jumps over the lazy dog near the river bank"
SENTENCE_VI = "con cáo nâu nhanh nhẹn nhảy qua con chó lười gần bờ sông"


def stream(text):
    return {"output_type": "stream", "name": "stdout", "text": text}


def executed_notebook() -> dict:
    """Notebook 03_bahdanau trong repo, gắn output giống khi chạy trên Kaggle."""
    with open(os.path.join(ROOT, "notebooks", "03_bahdanau.ipynb"), encoding="utf-8") as f:
        nb = json.load(f)
    nb["metadata"]["kaggle"] = {"accelerator": "nvidiaTeslaT4", "dataSources": [{"sourceId": 1}], "isGpuEnabled": True}
    nb["metadata"]["widgets"] = {"state": {}}
    cells = nb["cells"]
    find = lambda text: next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and text in "".join(c["source"]))
    for c in cells:
        c["metadata"]["_uuid"] = "abc"
    cells[find("check_environment")]["outputs"] = [
        {"output_type": "execute_result", "metadata": {}, "execution_count": 1, "data": {"text/plain": "gpu Tesla T4"}}]
    cells[find("check_data")]["outputs"] = [stream("data: /kaggle/input/datasets/someone/small-phomt | train=20000\n")]
    cells[find("train_on_kaggle")]["outputs"] = [
        stream("Epoch 1 - Training:  10%|#  | 62/625\rEpoch 1 - Training: 100%|###| 625/625\n"),
        stream(f"Epoch 1: train loss 5.1 | dev loss 4.9 | dev ROUGE-L 0.2100\n  SRC: {SENTENCE_EN}\n  REF: {SENTENCE_VI}\n"
               f"  HYP: con cáo nhảy\nTest ROUGE-L 0.2300\n")]
    cells[find("plot_history")]["outputs"] = [
        {"output_type": "display_data", "metadata": {}, "data": {"text/html": "<table><td>0.21</td></table>", "text/plain": "df"}},
        {"output_type": "display_data", "metadata": {}, "data": {"image/png": "iVBOR", "text/plain": "<Figure>"}},
        {"output_type": "display_data", "metadata": {}, "data": {"application/vnd.jupyter.widget-view+json": {"model_id": "x"}}}]
    cells[find("test_samples")]["outputs"] = [
        {"output_type": "display_data", "metadata": {}, "data": {"text/html": f"<td>{SENTENCE_EN}</td>", "text/plain": SENTENCE_EN}}]
    cells[find("plot_attention_examples")]["outputs"] = [{"output_type": "display_data", "metadata": {}, "data": {"image/png": "HEAT"}}]
    return nb


class TestCleanNotebook(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        for split in ("train", "dev", "test"):
            with open(os.path.join(self.tmp.name, f"small-{split}.json"), "w", encoding="utf-8") as f:
                json.dump([{"english": SENTENCE_EN, "vietnamese": SENTENCE_VI}], f)
        self.grams = load_corpus_ngrams(self.tmp.name, 6)

    def tearDown(self):
        self.tmp.cleanup()

    def test_training_log_with_sentences_is_detected(self):
        self.assertTrue(find_leaks(executed_notebook(), self.grams, 6))

    def test_clean_keeps_results_and_examples(self):
        raw = executed_notebook()
        nb = clean_notebook(raw)
        self.assertEqual(find_leaks(nb, self.grams, 6), [])
        self.assertEqual([c["source"] for c in nb["cells"]], [c["source"] for c in raw["cells"]])
        text = json.dumps(nb, ensure_ascii=False)
        for kept in ["Tesla T4", "dev ROUGE-L 0.2100", "Test ROUGE-L 0.2300", "<table><td>0.21</td></table>", "iVBOR",
                     "625/625", SENTENCE_EN, "HEAT"]:   # câu dịch minh họa và heatmap được giữ
            self.assertIn(kept, text)
        for gone in ["someone", "62/625", SENTENCE_VI, "dataSources", "widget", "_uuid"]:
            self.assertNotIn(gone, text)
        self.assertEqual(nb["metadata"]["kaggle"], {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True})

    def test_sentence_outside_example_cells_is_reported(self):
        nb = executed_notebook()
        cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and "check_environment" in "".join(c["source"]))
        cell["outputs"].append(stream(f"vi du: {SENTENCE_VI}\n"))
        self.assertEqual(len(find_leaks(clean_notebook(nb), self.grams, 6)), 1)


if __name__ == "__main__":
    unittest.main()

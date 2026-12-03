"""
    ROUGE-L tự cài đặt theo LCS trên token (tách bằng khoảng trắng sau khi tokenize).
    Không dùng tokenizer mặc định của rouge_score vì nó bỏ các ký tự ngoài a-z0-9,
    làm mất phần lớn chữ tiếng Việt có dấu.
"""


def lcs_length(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            current[j] = previous[j - 1] + 1 if token_a == token_b else max(previous[j], current[j - 1])
        previous = current
    return previous[-1]


def rouge_l(hypothesis: list[str], reference: list[str]) -> dict:
    lcs = lcs_length(hypothesis, reference)
    if lcs == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = lcs / len(hypothesis)
    recall = lcs / len(reference)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall)}


def corpus_rouge_l(hypotheses: list[list[str]], references: list[list[str]]) -> float:
    """Trung bình ROUGE-L F1 của từng cặp câu."""
    if len(hypotheses) != len(references):
        raise ValueError("Số câu dự đoán và số câu tham chiếu khác nhau")
    if not references:
        return 0.0
    return sum(rouge_l(h, r)["f1"] for h, r in zip(hypotheses, references)) / len(references)


LENGTH_BUCKETS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 60), (61, None)]


def rouge_by_length(predictions: list[dict]) -> dict:
    """ROUGE-L trung bình theo độ dài câu tham chiếu (token), lưu vào metrics.json để so sánh mà không cần file dự đoán đầy đủ."""
    result = {}
    for low, high in LENGTH_BUCKETS:
        name = f"{low}-{high}" if high else f">{low - 1}"
        scores = [p["rouge_l"] for p in predictions
                  if low <= len(p["reference"].split()) and (high is None or len(p["reference"].split()) <= high)]
        result[name] = {"n": len(scores), "rouge_l": sum(scores) / len(scores) if scores else None}
    return result

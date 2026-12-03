"""
    Lọc notebook đã chạy trên Kaggle trước khi commit lên GitHub. Không clear toàn bộ output:
    - giữ: log train / dev theo epoch, loss, ROUGE-L, bảng và biểu đồ, thông tin GPU / thư viện / commit,
      vài câu dịch minh họa và attention heatmap (ô có tag "phomt-examples")
    - bỏ: các dòng SRC: / REF: / HYP: in trong log train, tên tài khoản trong đường dẫn /kaggle/input/datasets/<owner>/,
      id dataset / kernel trong metadata Kaggle, widget state, các lần cập nhật trung gian của thanh tiến trình tqdm
    Source code giữ nguyên (kể cả GIT_COMMIT dùng để train).
    Kiểm tra: ngoài ô minh họa, output không còn đoạn 6 từ liên tiếp nào trùng câu của small-PhoMT; sai -> exit 1, không ghi file.

    python clean_notebook.py notebooks/raw/03_bahdanau.ipynb notebooks/03_bahdanau.ipynb
"""
import argparse
import copy
import html
import json
import os
import re
import sys

from src.vocab import tokenize

EXAMPLE_TAG = "phomt-examples"
SENTENCE_BLOCK = re.compile(r"^([ \t]*)(?:SRC|REF|HYP):.*(?:\n[ \t]*(?:SRC|REF|HYP):.*)*$", re.MULTILINE)
KAGGLE_OWNER = re.compile(r"(/kaggle/input/datasets/)[^/\s'\"]+/")
REMOVED = "[đã lược bỏ]"
KAGGLE_METADATA_KEEP = {"accelerator", "isGpuEnabled", "isInternetEnabled", "language", "sourceType"}
CELL_METADATA_DROP = {"_uuid", "_cell_guid", "collapsed", "jupyter", "scrolled"}


def _text(value) -> str:
    return "".join(value) if isinstance(value, list) else value


def is_example_cell(cell: dict) -> bool:
    return EXAMPLE_TAG in cell.get("metadata", {}).get("tags", [])


def collapse_progress(text: str) -> str:
    """tqdm ghi đè dòng bằng '\\r': chỉ giữ nội dung hiển thị cuối cùng của mỗi dòng."""
    lines = []
    for line in text.split("\n"):
        parts = [p for p in line.split("\r") if p.strip()]
        lines.append(parts[-1] if parts else "")
    return "\n".join(lines)


def clean_text(text: str) -> str:
    # mỗi nhóm dòng SRC / REF / HYP liên tiếp (câu dev in sau mỗi epoch) thay bằng 1 dòng
    text = SENTENCE_BLOCK.sub(lambda m: f"{m.group(1)}{REMOVED} câu dev minh họa", text)
    return KAGGLE_OWNER.sub(r"\1<owner>/", text)


def merge_streams(outputs: list[dict]) -> list[dict]:
    merged = []
    for out in outputs:
        if out["output_type"] == "stream" and merged and merged[-1]["output_type"] == "stream" and merged[-1]["name"] == out["name"]:
            merged[-1]["text"] += _text(out["text"])
        else:
            out = copy.deepcopy(out)
            if out["output_type"] == "stream":
                out["text"] = _text(out["text"])
            merged.append(out)
    return merged


def clean_output(out: dict) -> dict | None:
    kind = out["output_type"]
    if kind == "stream":
        out["text"] = clean_text(collapse_progress(out["text"]))
    elif kind == "error":
        out["traceback"] = [clean_text(line) for line in out["traceback"]]
        out["evalue"] = clean_text(out["evalue"])
    elif kind in ("display_data", "execute_result"):
        data = {k: v for k, v in out["data"].items() if not k.startswith("application/vnd.jupyter.widget")}
        if not data:
            return None
        for mime in ("text/plain", "text/html", "text/markdown"):
            if mime in data:
                data[mime] = clean_text(_text(data[mime]))
        out["data"] = data
    return out


def clean_notebook(nb: dict) -> dict:
    nb = copy.deepcopy(nb)
    for cell in nb["cells"]:
        for key in CELL_METADATA_DROP:
            cell.get("metadata", {}).pop(key, None)
        if cell["cell_type"] == "code":
            cell["outputs"] = [o for o in (clean_output(o) for o in merge_streams(cell.get("outputs", []))) if o is not None]
    nb["metadata"].pop("widgets", None)
    if "kaggle" in nb["metadata"]:
        nb["metadata"]["kaggle"] = {k: v for k, v in nb["metadata"]["kaggle"].items() if k in KAGGLE_METADATA_KEEP}
    return nb


def output_texts(nb: dict, skip_examples: bool = False):
    """(chỉ số ô, đoạn text) của mọi output dạng chữ."""
    for i, cell in enumerate(nb["cells"]):
        if skip_examples and is_example_cell(cell):
            continue
        for out in cell.get("outputs", []):
            if out["output_type"] == "stream":
                yield i, _text(out["text"])
            elif out["output_type"] == "error":
                yield i, "\n".join(out["traceback"])
            elif out["output_type"] in ("display_data", "execute_result"):
                for mime, value in out["data"].items():
                    if mime.startswith("text/"):
                        value = _text(value)
                        yield i, html.unescape(re.sub(r"<[^>]+>", " ", value)) if mime == "text/html" else value


def ngrams(tokens: list[str], n: int):
    return (tuple(tokens[k:k + n]) for k in range(len(tokens) - n + 1))


def load_corpus_ngrams(data_dir: str, n: int) -> set:
    grams = set()
    for split in ("train", "dev", "test"):
        with open(os.path.join(data_dir, f"small-{split}.json"), encoding="utf-8") as f:
            for item in json.load(f):
                for sentence in item.values():
                    grams.update(ngrams(tokenize(sentence), n))
    return grams


def find_leaks(nb: dict, corpus_ngrams: set, n: int) -> list[tuple[int, str]]:
    '''Các dòng output (ngoài ô minh họa) trùng n-gram với câu của PhoMT.'''
    leaks = []
    for i, text in output_texts(nb, skip_examples=True):
        for line in text.splitlines():
            if any(g in corpus_ngrams for g in ngrams(tokenize(line), n)):
                leaks.append((i, line.strip()[:120]))
    return leaks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="notebook tải từ Kaggle (để trong notebooks/raw/, đã bị .gitignore chặn)")
    parser.add_argument("output", help="notebook đã lọc để commit, ví dụ notebooks/03_bahdanau.ipynb")
    parser.add_argument("--data_dir", default="small-PhoMT", help="small-PhoMT ở máy, dùng để quét câu còn sót")
    parser.add_argument("--ngram", type=int, default=6)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        raw = json.load(f)
    nb = clean_notebook(raw)
    problems = []
    if [c["source"] for c in nb["cells"]] != [c["source"] for c in raw["cells"]]:
        problems.append("source của notebook bị thay đổi")
    if not os.path.exists(os.path.join(args.data_dir, "small-train.json")):
        problems.append(f"không thấy {args.data_dir}/small-train.json để quét câu còn sót (--data_dir)")
    else:
        leaks = find_leaks(nb, load_corpus_ngrams(args.data_dir, args.ngram), args.ngram)
        for i, line in leaks[:20]:
            print(f"  ô {i}: {line}")
        if leaks:
            problems.append(f"{len(leaks)} dòng output ngoài ô minh họa còn trùng {args.ngram}-gram với câu của PhoMT")
    if problems:
        print("KHÔNG GHI FILE:\n- " + "\n- ".join(problems))
        sys.exit(1)

    commit = next((m.group(1) for _, t in output_texts(nb) for m in [re.search(r"commit\W+([0-9a-f]{40})", t)] if m), None)
    examples = [i for i, c in enumerate(nb["cells"]) if is_example_cell(c)]
    print(f"Commit trong output: {commit} | giữ output ô minh họa {examples} | đã bỏ dòng SRC/REF/HYP trong log")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{os.path.getsize(args.input) / 2**20:.2f} MB -> {os.path.getsize(args.output) / 2**20:.2f} MB  {args.output}")


if __name__ == "__main__":
    main()

# DS201 - Deep Learning trong Khoa học Dữ liệu

Bài thực hành môn DS201, UIT. Mỗi bài thực hành nằm trong một thư mục riêng, có README mô tả chi tiết.

| Thư mục | Nội dung |
|---|---|
| [BTTH2](BTTH2) | Mạng neural tích chập: LeNet (MNIST), GoogLeNet, ResNet-18, fine-tune ResNet-50 pretrained (VinaFood21) |
| [BTTH3](BTTH3) | Mạng neural hồi quy: LSTM, GRU phân loại văn bản (UIT-VSFC), BiLSTM nhận dạng thực thể (PhoNER-COVID19) |
| [BTTH4](BTTH4) | Dịch máy Anh → Việt (small-PhoMT): Encoder-Decoder 3 lớp LSTM không attention, với Bahdanau attention, với Luong attention; đánh giá ROUGE-L |

## Cấu trúc một bài

```
BTTHx/
  BaiN/
    data_utils/       # đọc dữ liệu (Dataset, collate_fn)
    models/           # định nghĩa mô hình
    assignment_N.py   # huấn luyện và đánh giá
    requirements.txt
  README.md
```

BTTH3 để 3 bài chung một thư mục (`data_utils/`, `models/`, `assignment_1.py` … `assignment_3.py`) vì Bài 1 và Bài 2 dùng chung dữ liệu và vòng lặp huấn luyện.

BTTH4 tổ chức thành package `src/` (vocab, dataset, 3 mô hình, trainer, ROUGE-L, checkpoint) dùng chung cho cả 3 bài, chạy bằng
`main.py --model seq2seq|bahdanau|luong`, cấu hình trong `configs/base.yaml`, kèm unit test trong `tests/`.

## Môi trường

Python 3.11+, PyTorch. Mỗi bài cài riêng:

```
cd BTTH2/Bai1
pip install -r requirements.txt
python assignment_1.py
```

Code tự chọn thiết bị theo thứ tự CUDA, MPS (Apple Silicon), CPU.

BTTH3 chạy trên Kaggle (GPU T4) bằng notebook `BTTH3/run_kaggle.ipynb`.

BTTH4 chạy trên Kaggle (GPU T4), mỗi bài một notebook trong `BTTH4/notebooks/` (`02_seq2seq`, `03_bahdanau`, `04_luong`); notebook checkout
một commit cố định của repo. Kiểm tra trước khi train (unit test, overfit, smoke test) chạy riêng bằng `checks.py`; notebook đã chạy được lọc
bằng `clean_notebook.py` rồi commit kèm output. Chi tiết trong `BTTH4/README.md`.

## Dữ liệu

Dữ liệu không đưa lên repo. BTTH2 đọc từ thư mục `Data/` nằm trong thư mục bài thực hành (ví dụ `BTTH2/Data/`), cấu trúc mô tả trong README của từng bài. BTTH3 tự tải dữ liệu trong notebook Kaggle (UIT-VSFC từ Google Drive của đề bài, PhoNER-COVID19 từ GitHub của VinAI).
BTTH4 dùng small-PhoMT (Google Drive của đề bài), upload thành Kaggle Dataset riêng tư; checkpoint và file câu dịch đầy đủ chỉ lưu ở Kaggle / Drive; repo giữ số liệu tổng hợp và notebook đã chạy (vài câu dịch minh họa, attention heatmap).

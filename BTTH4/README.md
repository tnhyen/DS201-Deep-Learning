# DS201 - Lab 4: Mạng neural hồi quy (RNN) - Dịch máy Anh → Việt

| Bài | Mô hình | Attention |
| --- | --- | --- |
| 1 | Encoder 3 lớp LSTM + Decoder 3 lớp LSTM, hidden 256 | Không |
| 2 | Encoder 3 lớp LSTM + Decoder 3 lớp LSTM, hidden 256 | Bahdanau (additive) |
| 3 | Encoder 3 lớp LSTM + Decoder 3 lớp LSTM, hidden 256 | Luong (global, dot) |

Dữ liệu small-PhoMT, độ đo ROUGE-L F1. Cả 3 bài dùng chung cấu hình `configs/base.yaml`: embedding 256, dropout 0.1, Adam (lr 0.001),
batch 32, cross-entropy bỏ qua `<pad>`, gradient clipping 1.0, teacher forcing 100%, tối đa 30 epoch, early stopping patience 5 theo
ROUGE-L trên dev, greedy decoding, seed 42.

## Dữ liệu

small-PhoMT ([Google Drive của đề bài](https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb?usp=drive_link)) gồm 3 file JSON,
mỗi phần tử có `english` và `vietnamese`: `small-train.json` (20.000 cặp), `small-dev.json` (2.000), `small-test.json` (2.000).
Dữ liệu không push lên GitHub; chạy local thì đặt 3 file vào `BTTH4/small-PhoMT/`.

Tiền xử lý (`src/vocab.py`): chuẩn hóa Unicode NFC, lowercase, tách dấu câu như code mẫu, tách từ theo khoảng trắng.
Vocabulary chỉ xây từ tập train: 17.089 từ tiếng Anh, 6.870 từ tiếng Việt (đã gồm `<pad>`, `<bos>`, `<eos>`, `<unk>`).
Câu train dài hơn 100 token bị cắt, dev/test giữ nguyên. Phân tích độ dài câu và OOV ở `notebooks/01_data_analysis.ipynb`.

## Cấu trúc

```
BTTH4/
├── configs/base.yaml        # siêu tham số
├── src/
│   ├── vocab.py             # tokenize, Vocab
│   ├── dataset.py           # Dataset, collate_fn (padding)
│   ├── models/
│   │   ├── encoder.py       # Encoder LSTM dùng chung
│   │   ├── seq2seq.py       # Bài 1, lớp cha: teacher forcing + greedy decoding
│   │   ├── bahdanau.py      # Bài 2
│   │   └── luong.py         # Bài 3
│   ├── trainer.py           # train / evaluate, early stopping, checkpoint
│   ├── metrics.py           # ROUGE-L
│   ├── experiment.py        # dữ liệu → train → test → metrics.json
│   ├── checkpoint.py        # lưu, đóng gói, khôi phục checkpoint
│   ├── plots.py             # biểu đồ loss / ROUGE-L, attention heatmap
│   └── utils.py             # seed, device, config, số tham số
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_seq2seq.ipynb     # Bài 1
│   ├── 03_bahdanau.ipynb    # Bài 2
│   ├── 04_luong.ipynb       # Bài 3
│   └── 05_comparison.ipynb  # so sánh 3 bài
├── results/                 # metrics.json, history.csv từng bài; bảng và biểu đồ so sánh
├── tests/                   # unit test
├── main.py                  # chạy 1 bài bằng dòng lệnh
└── checks.py                # unit test + overfit 32 cặp câu
```

## Mô hình

Ba mô hình dùng chung Encoder, vòng lặp teacher forcing và greedy decoding (`Seq2SeqLSTM`); chỉ khác ở bước decode.

- **Encoder**: Embedding 256 → LSTM 3 lớp một chiều, hidden 256. Trạng thái `(h, c)` cuối của 3 lớp khởi tạo decoder 3 lớp.
- **Bài 1**: decoder nhận embedding của token trước, dự đoán token tiếp theo từ output lớp trên cùng $s_t$.
- **Bài 2 (Bahdanau)**: $e_{t,i} = v_a^\top \tanh(W_s s_{t-1} + W_h h_i)$, $\alpha_t = \mathrm{softmax}(e_t)$, $c_t = \sum_i \alpha_{t,i} h_i$.
  Đầu vào LSTM decoder là $[\mathrm{emb}(y_{t-1}); c_t]$, lớp output nhận $[s_t; c_t]$.
- **Bài 3 (Luong)**: cập nhật decoder trước để có $h_t$, rồi $\alpha_t = \mathrm{softmax}(h_t^\top \bar h_s)$, $c_t = \sum_s \alpha_{t,s} \bar h_s$,
  $\tilde h_t = \tanh(W_c[c_t; h_t])$, dự đoán từ $\tilde h_t$.

Hai attention đều mask vị trí `<pad>` trước softmax. Khác bài báo gốc để 3 bài so sánh được với nhau: encoder một chiều (Bahdanau gốc dùng BiRNN),
Luong không dùng input feeding. Vì vậy khi teacher forcing, Seq2Seq và Luong chạy decoder LSTM trên cả chuỗi trong một lần gọi;
Bahdanau cần $c_t$ từ $s_{t-1}$ nên phải chạy từng bước.

ROUGE-L tự cài đặt theo LCS (`src/metrics.py`) vì `rouge_score` mặc định bỏ ký tự ngoài `a-z0-9`, làm mất chữ tiếng Việt có dấu.
Điểm của tập là trung bình ROUGE-L F1 từng câu, so với câu tham chiếu gốc.

**Điểm sửa so với code mẫu**: vocabulary chỉ từ tập train; sửa encode/decode dùng nhầm `itos`/`stoi`; encoder chạy trên cả câu thay vì từng
token rời; teacher forcing lệch đúng 1 bước (input `<bos> y1 … y(n-1)`, nhãn `y1 … yn <eos>`); decoder hidden 256 theo đề; Bahdanau có
`tanh`, `v_a` và mask padding; greedy decoding có khởi tạo hidden state và giới hạn độ dài; lr 0.001, không shuffle dev/test, test bằng best checkpoint.

## Chạy

**Kaggle (GPU T4)**: upload small-PhoMT thành Kaggle Dataset, import notebook 02 / 03 / 04, bật GPU và Internet, *Add Input* dataset rồi
*Save & Run All*. Notebook clone repo về commit `GIT_COMMIT`. Checkpoint lưu sau mỗi epoch; nếu hết 12 giờ thì điền `OLD_CHECKPOINT`
là output của version trước để train tiếp. Sau khi chạy, giải nén `metrics.json`, `history.csv` từ `results_<model>.zip` vào
`results/<model>/` rồi chạy `05_comparison.ipynb`.

**Trên máy**:

```bash
pip install -r requirements.txt
python checks.py --data_dir small-PhoMT                                          # 26 unit test + overfit 32 cặp câu
python main.py --model luong --data_dir small-PhoMT --limit 200 --max_epochs 1   # chạy thử nhanh
python main.py --model seq2seq --data_dir small-PhoMT                            # seq2seq | bahdanau | luong
```

Kết quả ghi vào `outputs/<model>/`. Checkpoint, vocabulary và file câu dịch đầy đủ không push lên GitHub (đã chặn trong `.gitignore`).

## Kết quả thực nghiệm

Cả 3 bài train trên Kaggle (Tesla T4) ở commit `dec24da`, cùng cấu hình, đánh giá trên 2.000 câu test.

| | Seq2Seq | Bahdanau | Luong |
| --- | --- | --- | --- |
| Số tham số | 11.057.110 | 13.209.558 (+19,5%) | 11.188.182 (+1,19%) |
| Best epoch / số epoch đã train | 17 / 22 (early stopping) | 30 / 30 | 29 / 30 |
| Dev ROUGE-L | 0.2336 | 0.3528 | 0.3894 |
| Test ROUGE-L | 0.2397 | 0.3616 (+50,9%) | **0.4018** (+67,6%) |
| Thời gian / epoch | ~24 s | ~155 s | ~25 s |
| Tổng thời gian train | 8,8 phút | 77,7 phút | 12,7 phút |

Phần trăm tính so với Seq2Seq. Thời gian mỗi epoch gồm cả train và đánh giá dev.

Test ROUGE-L theo độ dài câu tham chiếu (token):

| Độ dài | Số câu | Seq2Seq | Bahdanau | Luong | Luong so với Seq2Seq |
| --- | --- | --- | --- | --- | --- |
| 1–10 | 188 | 0.3551 | 0.4699 | 0.4946 | +0.140 (+39%) |
| 11–20 | 539 | 0.2717 | 0.3956 | 0.4395 | +0.168 (+62%) |
| 21–30 | 507 | 0.2249 | 0.3529 | 0.3944 | +0.170 (+75%) |
| 31–40 | 344 | 0.2049 | 0.3202 | 0.3588 | +0.154 (+75%) |
| 41–60 | 325 | 0.1974 | 0.3222 | 0.3627 | +0.165 (+84%) |
| > 60 | 97 | 0.1815 | 0.2874 | 0.3339 | +0.152 (+84%) |

Nhận xét:

- Luong cho kết quả tốt nhất: test ROUGE-L hơn Seq2Seq 67,6% trong khi số tham số chỉ tăng 1,19% và thời gian mỗi epoch gần như không đổi.
  Bahdanau cũng tăng rõ (+50,9%) nhưng thêm 19,5% tham số và mỗi epoch chậm hơn khoảng 6 lần.
- Câu càng dài thì cả 3 mô hình càng kém, nhưng Seq2Seq giảm mạnh nhất (khoảng −49% từ nhóm 1–10 đến nhóm > 60, Luong khoảng −32%).
  Mức tăng tuyệt đối của Luong khá đều ở mọi nhóm (0.14–0.17); phần trăm tăng lớn hơn ở câu dài chủ yếu vì điểm của Seq2Seq thấp.
  Nhóm > 60 token chỉ có 97 câu nên kém tin cậy hơn.
- Bahdanau và Luong có best epoch ở cuối (30 và 29), dev ROUGE-L vẫn còn nhích nhẹ, nhưng giữ 30 epoch để so sánh công bằng.
- Ở cả 3 mô hình, dev loss thấp nhất khoảng epoch 10–13 rồi tăng lại trong khi dev ROUGE-L vẫn tăng; model được chọn theo dev ROUGE-L.
- Câu dịch vẫn còn sai nhiều từ nội dung. Attention heatmap gần đường chéo không có nghĩa là dịch đúng, ví dụ "storms" → "bí ẩn" (Luong).
- Mỗi mô hình chỉ train một lần với một seed, nên chưa đánh giá được độ dao động giữa các lần chạy.

Chi tiết trong phần Nhận xét của từng notebook và `05_comparison.ipynb`.

# DS201 - Lab 4: Mạng neural hồi quy (RNN) - Dịch máy Anh → Việt

| Bài | Mô hình | Attention | Dataset | Độ đo |
| --- | --- | --- | --- | --- |
| 1 | Encoder 3 lớp LSTM + Decoder 3 lớp LSTM, hidden 256 | Không | small-PhoMT | ROUGE-L F1 |
| 2 | Encoder 3 lớp LSTM + Decoder 3 lớp LSTM, hidden 256 | Bahdanau (additive) | small-PhoMT | ROUGE-L F1 |
| 3 | Encoder 3 lớp LSTM + Decoder 3 lớp LSTM, hidden 256 | Luong (global, dot) | small-PhoMT | ROUGE-L F1 |

Cả 3 bài: embedding 256, dropout 0.1, Adam (lr 0.001), batch size 32, CrossEntropyLoss (bỏ qua `<pad>`), gradient clipping 1.0,
teacher forcing, tối đa 30 epoch, early stopping patience 5 theo ROUGE-L trên dev, greedy decoding, seed 42. Cấu hình ở `configs/base.yaml`.

## Dữ liệu

small-PhoMT (từ [Google Drive của đề bài](https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb?usp=drive_link)): 3 file JSON, mỗi phần tử có `english` và `vietnamese`.

| File | Số cặp câu | Dùng để |
| --- | --- | --- |
| `small-train.json` | 20.000 | huấn luyện, xây vocabulary |
| `small-dev.json` | 2.000 | chọn best model, early stopping |
| `small-test.json` | 2.000 | đánh giá cuối |

Dữ liệu không push lên GitHub. Để chạy local, đặt 3 file vào `BTTH4/small-PhoMT/`; trên Kaggle, upload 3 file thành Kaggle Dataset rồi *Add Input*.

Tiền xử lý (`src/vocab.py`): chuẩn hóa Unicode NFC, bỏ ký tự BOM, gộp khoảng trắng, lowercase, tách dấu câu như code mẫu, tách từ theo khoảng trắng.
Vocabulary chỉ xây từ tập train (17.085 từ tiếng Anh, 6.866 từ tiếng Việt, cộng 4 token `<pad>`=0, `<bos>`=1, `<eos>`=2, `<unk>`=3).
Câu train dài hơn 100 token bị cắt (70 câu tiếng Việt, 25 câu tiếng Anh); dev/test giữ nguyên.

## Cấu trúc

```
BTTH4/
├── configs/base.yaml        # siêu tham số
├── src/
│   ├── vocab.py             # tokenize, Vocab (chỉ từ tập train), encode / decode
│   ├── dataset.py           # đọc JSON, PhoMTDataset, collate_fn (padding)
│   ├── models/
│   │   ├── encoder.py       # Encoder LSTM dùng chung
│   │   ├── seq2seq.py       # Bài 1 (lớp cha: teacher forcing + greedy decoding)
│   │   ├── bahdanau.py      # Bài 2
│   │   └── luong.py         # Bài 3
│   ├── trainer.py           # train / evaluate, early stopping, lưu và chạy tiếp từ checkpoint
│   ├── metrics.py           # ROUGE-L (LCS), giữ nguyên chữ tiếng Việt có dấu
│   ├── experiment.py        # 1 lần thí nghiệm: dữ liệu → train → test → metrics.json
│   ├── checkpoint.py        # lưu an toàn, đóng gói / khôi phục checkpoint
│   ├── plots.py             # biểu đồ loss / ROUGE-L, attention heatmap
│   └── utils.py             # seed, device, config, số tham số
├── notebooks/
│   ├── 01_data_analysis.ipynb   # phân tích dữ liệu: độ dài câu, vocabulary, OOV
│   ├── 02_seq2seq.ipynb         # Bài 1
│   ├── 03_bahdanau.ipynb        # Bài 2
│   ├── 04_luong.ipynb           # Bài 3
│   └── 05_comparison.ipynb      # so sánh 3 bài
├── tests/                   # unit test
├── results/                 # metrics.json, history.csv của từng bài (tải từ Kaggle), bảng và biểu đồ so sánh
├── main.py                  # chạy 1 bài bằng dòng lệnh
├── checks.py                # unit test + overfit 32 cặp câu trước khi train
└── requirements.txt
```

Notebook 02–04 có cùng bố cục: giới thiệu mô hình → chuẩn bị môi trường → dữ liệu → xây dựng mô hình → huấn luyện → đánh giá
(loss, ROUGE-L, biểu đồ, câu dịch minh họa, attention heatmap).

## Chạy

### Trên Kaggle

1. Upload 3 file small-PhoMT thành Kaggle Dataset (riêng tư).
2. Import notebook `02_seq2seq` / `03_bahdanau` / `04_luong`, bật **GPU T4** và **Internet**, *Add Input* dataset ở bước 1.
3. Chạy bằng *Save Version → Save & Run All*. Notebook clone code về đúng commit `GIT_COMMIT` ở ô đầu tiên.
4. Tải `results_<model>.zip` về, giải nén `metrics.json` và `history.csv` vào `results/<model>/`. Tải notebook đã chạy (có output) về thay cho notebook trong `notebooks/`,
   xem lại output trước khi push. Khi có đủ 3 bài thì chạy `05_comparison.ipynb`.

**Train tiếp khi hết giờ.** Một session Kaggle tối đa 12 giờ. Checkpoint (`last.pth`, `best.pth`) được lưu sau mỗi epoch; trước mỗi epoch, nếu
không đủ thời gian (chừa 1 giờ cho đánh giá test và lưu output) thì dừng và đóng gói `checkpoints_<model>.zip`. Để train tiếp: tạo version mới,
*Add Input* output của version trước, điền `OLD_CHECKPOINT` (thư mục `outputs/<model>` hoặc file zip đó) rồi chạy lại. Kết quả giống như train liền một lần.
Nếu checkpoint đã train xong, notebook chỉ nạp best model và đánh giá lại.

**Không push lên GitHub**: dataset, checkpoint, vocabulary, file câu dịch đầy đủ (`test_predictions.json`); `.gitignore` đã chặn các file này.

### Trên máy (dòng lệnh)

```bash
pip install -r requirements.txt
python checks.py --data_dir small-PhoMT                                   # unit test + overfit 32 cặp câu
python main.py --model luong --data_dir small-PhoMT --limit 200 --max_epochs 1   # chạy thử nhanh
python main.py --model seq2seq  --data_dir small-PhoMT
python main.py --model bahdanau --data_dir small-PhoMT
python main.py --model luong    --data_dir small-PhoMT
```

Tham số khác: `--output_dir` (mặc định `outputs/`), `--max_epochs`, `--batch_size`, `--limit N` (chỉ lấy N cặp mỗi tập, dùng để chạy thử),
`--device`, `--time_budget_hours`, `--no_resume`. Chạy lại cùng lệnh khi đã có `last.pth` sẽ train tiếp.

Mỗi lần chạy ghi vào `outputs/<model>/`: checkpoint, vocabulary, `config.yaml`, `history.csv` (loss, ROUGE-L theo epoch),
`test_predictions.json`, `test_samples.json` và `metrics.json` (số tham số, best epoch, loss, ROUGE-L dev / test, ROUGE-L theo độ dài câu,
thời gian train, GPU, git commit).

## Mô hình

Ba mô hình dùng chung Encoder và greedy decoding (`Seq2SeqLSTM.predict`); chỉ khác ở `decode_step`.

- **Encoder**: Embedding 256 → LSTM 3 lớp một chiều, hidden 256 (`pack_padded_sequence` để bỏ qua padding). Trạng thái `(h, c)` cuối của cả 3 lớp khởi tạo cho decoder 3 lớp.
- **Bài 1**: decoder LSTM nhận embedding token trước, dự đoán token tiếp theo từ hidden state lớp trên cùng.
- **Bài 2 (Bahdanau)**: ở bước t, lấy trạng thái decoder bước trước $s_{t-1}$ (lớp trên cùng), $e_{t,i} = v_a^T \tanh(W_s s_{t-1} + W_h h_i)$, $\alpha_t = \text{softmax}(e_t)$, $c_t = \sum_i \alpha_{t,i} h_i$;
  đầu vào LSTM decoder là `[embedding; c_t]`, lớp output nhận `[s_t; c_t]`.
- **Bài 3 (Luong)**: cập nhật decoder trước để có $h_t$, sau đó $\alpha_t = \text{softmax}(h_t^T \bar{h}_s)$ (score `dot`, có thể đổi `luong_score: general`),
  $\tilde{h}_t = \tanh(W_c[c_t; h_t])$, dự đoán từ $\tilde{h}_t$.

Cả 2 attention đều mask vị trí `<pad>` trước softmax. Khác biệt so với bài báo gốc, giữ cho 3 bài so sánh được với nhau và đúng hidden size 256 của đề:
encoder một chiều (Bahdanau gốc dùng BiRNN), decoder khởi tạo bằng trạng thái cuối của encoder, Luong không dùng input-feeding.

**Teacher forcing khi train**: với `teacher_forcing_ratio = 1.0`, Seq2Seq và Luong chạy decoder LSTM trên cả chuỗi trong 1 lần gọi
(`decode_parallel`), vì đầu vào mỗi bước không phụ thuộc dự đoán của mô hình; unit test đối chiếu logits và gradient với vòng lặp từng bước
(`decode_stepwise`) khi tắt dropout. Bahdanau cần $c_t$ từ $s_{t-1}$ nên luôn chạy từng bước. Greedy decoding luôn chạy từng bước.

## Đánh giá ROUGE-L

Tự cài đặt theo LCS (`src/metrics.py`) vì `rouge_score` mặc định bỏ các ký tự ngoài `a-z0-9`, làm mất chữ tiếng Việt có dấu.
Câu dịch sinh bằng greedy decoding, dừng ở `<eos>` (tối đa 200 token). Câu tham chiếu là câu gốc sau khi tokenize (không thay từ lạ bằng `<unk>`).
Điểm = trung bình ROUGE-L F1 của từng câu.

`05_comparison.ipynb` kiểm tra cả 3 bài là bản train đầy đủ, đúng `configs/base.yaml`, cùng dữ liệu và tập test, rồi mới so sánh;
bảng kết quả ghi commit đã dùng để train từng bài.

## Những điểm sửa so với code mẫu

1. **Vocabulary chỉ từ tập train** (mẫu đọc cả dev/test → rò rỉ dữ liệu); thứ tự ID sắp theo tần suất rồi chữ cái thay vì `set` (không ổn định giữa các lần chạy).
2. **encode/decode**: mẫu encode tiếng Anh bằng `src_itos` (đúng ra là `stoi`) và decode so sánh ID số với danh sách token chuỗi nên không bỏ được token đặc biệt.
3. **Encoder chạy trên cả câu**: mẫu đưa từng token vào LSTM riêng lẻ, không truyền hidden state giữa các bước.
4. **Teacher forcing lệch 1 bước**: mẫu cho decoder nhận token t và dự đoán lại chính token t; ở đây input `<bos> y1 … y(n-1)`, nhãn `y1 … yn <eos>`.
5. **Hidden size 256 cho cả decoder** (mẫu dùng `2*d_model = 512`); attention Bahdanau có `tanh` và `v_a` đúng công thức, có mask padding.
6. **predict**: mẫu không khởi tạo hidden state của decoder và lặp vô hạn nếu có câu không sinh `<eos>`; ở đây dừng khi mọi câu đã sinh `<eos>` hoặc đủ `max_decode_len`.
7. **main**: mẫu import `LSTM_Luong_attn` không tồn tại, đọc kết quả evaluate (list) như dict, dùng `patience` trước khi khởi tạo, lr 0.01, dev/test `shuffle=True`, batch size 1 khi đánh giá, test bằng mô hình epoch cuối.
   Ở đây: lr 0.001, đánh giá theo batch, không shuffle dev/test, test bằng best checkpoint, có seed, giới hạn `max_epochs`, lưu `last.pth` để chạy tiếp.

## Tái lập

- Seed 42 cho Python / NumPy / PyTorch, `cudnn.deterministic = True`, DataLoader train có generator riêng.
- `last.pth` lưu model, optimizer, trạng thái random và epoch hiện tại, nên train tiếp cho kết quả giống train liền một lần.
- Khi train tiếp, code kiểm tra checkpoint cùng cấu hình, cùng dữ liệu và vocabulary; khác thì dừng.
- `metrics.json` ghi git commit, cấu hình và phiên bản thư viện. Cùng seed vẫn có thể lệch nhẹ giữa các loại GPU / phiên bản PyTorch.

## Kiểm thử

- 26 unit test: tokenize / vocab, padding, shape và hidden size 256 × 3 lớp, attention bằng 0 ở vị trí padding, teacher forcing song song khớp
  vòng lặp từng bước, ROUGE-L, lưu / khôi phục checkpoint, train liền 3 epoch so với train 1 epoch rồi train tiếp (trọng số giống hệt).
- Overfit (`checks.py`): cả 3 mô hình học thuộc 32 cặp câu thật, ROUGE-L 1.0.

## Kết quả thực nghiệm

Cả 3 bài train trên Kaggle (Tesla T4) ở cùng commit `dec24da`, cùng `configs/base.yaml`, đánh giá trên 2.000 câu test.
Notebook 02–04 giữ nguyên output khi chạy trên Kaggle; `results/<model>/` chỉ giữ `metrics.json` và `history.csv`;
`05_comparison.ipynb` sinh `results/comparison.csv`, `results/figures/comparison_history.png` và `results/figures/rouge_by_length.png`.

| | Seq2Seq | Bahdanau | Luong |
| --- | --- | --- | --- |
| Số tham số | 11.057.110 | 13.209.558 (+19,5%) | 11.188.182 (+1,19%) |
| Best epoch / số epoch đã train | 17 / 22 (early stopping) | 30 / 30 | 29 / 30 |
| Dev ROUGE-L | 0.2336 | 0.3528 | 0.3894 |
| Test ROUGE-L | 0.2397 | 0.3616 (+50,9%) | **0.4018** (+67,6%) |
| Thời gian train | 8,8 phút | 77,7 phút | 12,7 phút |
| Commit | `dec24da` | `dec24da` | `dec24da` |

Phần trăm tính so với Seq2Seq.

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

- Luong tốt nhất: test ROUGE-L tăng khoảng 67,6% so với Seq2Seq, trong khi số tham số chỉ tăng khoảng 1,19% và thời gian train gần như không đổi.
  Bahdanau cũng tăng rõ (+50,9%) nhưng thêm khoảng 2,15 triệu tham số và train lâu hơn Luong khoảng 6 lần, vì decoder phải chạy từng bước.
- Câu càng dài thì cả 3 mô hình càng kém, nhưng Seq2Seq giảm mạnh nhất (khoảng −49% từ nhóm 1–10 đến nhóm > 60, Luong khoảng −32%).
  Mức tăng tuyệt đối của Luong khá đều ở mọi nhóm (0.14–0.17); mức tăng tương đối lớn hơn ở câu dài chủ yếu vì Seq2Seq có điểm nền thấp.
  Nhóm > 60 token chỉ có 97 câu nên kết quả ở nhóm này kém tin cậy hơn.
- Bahdanau và Luong có best epoch ở cuối (30 và 29), dev ROUGE-L vẫn còn nhích nhẹ, nhưng giữ nguyên tối đa 30 epoch để so sánh công bằng.
- Ở cả 3 mô hình, dev loss thấp nhất khoảng epoch 10–13 rồi tăng lại trong khi dev ROUGE-L vẫn tăng; model được chọn theo dev ROUGE-L.
- Attention heatmap phần lớn gần đường chéo, nhưng gióng đúng vị trí không có nghĩa là dịch đúng, ví dụ "storms" → "bí ẩn" (Luong).

Phân tích chi tiết trong phần Nhận xét của từng notebook và `05_comparison.ipynb`.

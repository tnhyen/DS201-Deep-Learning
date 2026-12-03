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
│   ├── vocab.py             # tokenize, Vocab (train-only, thứ tự ID cố định, SHA-256), encode/decode
│   ├── dataset.py           # đọc JSON, PhoMTDataset, collate_fn (padding)
│   ├── metrics.py           # ROUGE-L (LCS) hỗ trợ tiếng Việt có dấu, ROUGE-L theo độ dài câu
│   ├── trainer.py           # train/evaluate, early stopping, kiểm tra + chạy tiếp từ checkpoint, dịch 1 câu
│   ├── checkpoint.py        # atomic save, đóng gói / khôi phục checkpoint (thư mục hoặc zip)
│   ├── plots.py             # biểu đồ loss/ROUGE-L, attention heatmap
│   ├── utils.py             # seed, device, config, SHA-256, git commit, phiên bản thư viện
│   └── models/
│       ├── encoder.py       # Encoder LSTM dùng chung
│       ├── seq2seq.py       # Bài 1 (lớp cha: teacher forcing + greedy predict)
│       ├── bahdanau.py      # Bài 2
│       └── luong.py         # Bài 3
├── notebooks/
│   ├── 01_data_analysis.ipynb   # kiểm tra dữ liệu, độ dài câu, vocabulary, OOV
│   ├── 02_seq2seq.ipynb         # Kaggle: train + đánh giá Bài 1
│   ├── 03_bahdanau.ipynb        # Kaggle: train + đánh giá Bài 2
│   ├── 04_luong.ipynb           # Kaggle: train + đánh giá Bài 3
│   └── 05_comparison.ipynb      # kiểm tra tính hợp lệ rồi so sánh 3 bài từ results/
├── tests/                   # unit test: vocab, dataset, mô hình, ROUGE-L, checkpoint, resume
├── results/                 # chỉ số liệu tổng hợp: metrics, history, config, biểu đồ (giải nén từ Kaggle)
├── main.py                  # chạy 1 bài: train → chọn best theo dev → test
├── check_overfit.py         # học thuộc 32 cặp câu thật trước khi train full (không đạt -> exit code 1)
├── requirements.txt
└── 24522070.txt             # link GitHub nộp lên courses
```

## Chạy

### Kaggle

Mỗi bài một notebook Kaggle (`02_seq2seq`, `03_bahdanau`, `04_luong`). Bật **GPU T4** và **Internet**, *Add Input* Kaggle Dataset chứa small-PhoMT,
điền ô cấu hình đầu notebook: `GIT_COMMIT` = commit hash đầy đủ đã push (bắt buộc, không nhận tên nhánh) và `RUN_MODE`:

- `"smoke"` (chạy trước): (1) 200 cặp câu × 1 epoch; (2) đóng gói checkpoint → khôi phục vào thư mục mới → train tiếp tới epoch 2;
  (3) 1 epoch trên dữ liệu đầy đủ, in thời gian 1 epoch, GPU memory cao nhất và ước lượng thời gian 30 epoch. Ghi vào `outputs_smoke/`.
  Điền `OLD_CHECKPOINT` = `outputs_smoke/pipeline/<model>` trong output của version smoke trước để kiểm tra khôi phục qua 2 session.
- `"official"`: train đầy đủ theo `configs/base.yaml`.

Notebook dừng ngay khi có lỗi (mọi lệnh chạy qua `subprocess`, kiểm tra mã thoát): kiểm tra GPU, clone repo và xác nhận `HEAD` đúng `GIT_COMMIT`,
kiểm tra thư viện (không cài lại PyTorch, chỉ cài gói còn thiếu), kiểm tra 3 file dữ liệu đúng số câu và SHA-256, chạy unit test và
`check_overfit.py`, rồi mới train. Kết thúc tạo:

- `results_<model>.zip`: `metrics.json`, `history.csv`, `config.yaml`, `figures/<model>_history.png` (chỉ số liệu tổng hợp) → giải nén vào
  `BTTH4/results/<model>/` rồi commit. Khi đủ 3 bài thì chạy `05_comparison.ipynb`.
- `checkpoints_<model>.zip`: `best.pth`, `last.pth`, config, vocabulary, `run_info.json` (hash dữ liệu/vocab, commit, phiên bản thư viện).

**Dữ liệu không đưa lên GitHub.** Mọi thứ chứa câu thật của PhoMT (`test_predictions.json`, `test_samples.json`, attention heatmap, log train in câu mẫu),
vocabulary và checkpoint chỉ lưu ở Kaggle output / Drive; `.gitignore` chặn các file này trong `results/`. Notebook trong repo không có output
(trừ `01_data_analysis`, chỉ có số liệu tổng hợp); **không tải notebook đã chạy từ Kaggle về commit**.

**Lưu checkpoint bền vững.** `/kaggle/working` chỉ tồn tại trong session hiện tại.

1. `last.pth`, `best.pth`, config, vocabulary, `run_info.json`, `history.csv` được ghi atomic vào `outputs/<model>/` ở cuối **mỗi epoch**, nên trạng thái
   để train tiếp không phụ thuộc vào việc notebook kết thúc êm (file zip chỉ để tiện tải về).
2. Trước **mỗi** epoch, `main.py` ước lượng thời gian 1 epoch (1.2 × epoch lâu nhất đã chạy, kể cả trước khi resume) và không bắt đầu epoch mới nếu
   vượt hạn. Hạn = 12 giờ − `SAFETY_MARGIN_HOURS` (1 giờ dự phòng cho đánh giá test, đóng gói và Kaggle lưu output) − thời gian đã dùng của session.
3. Chạy chính thức bằng *Save Version → Save & Run All (Commit)* để Kaggle lưu `/kaggle/working` thành output của version.
   Train tiếp: version mới, *Add Input* output của version trước (hoặc Dataset / Drive chứa `checkpoints_<model>.zip`), điền `OLD_CHECKPOINT`.
   `main.py` chỉ chạy tiếp khi cấu hình, hash dữ liệu và hash vocabulary khớp checkpoint.

### Local / dòng lệnh

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
python check_overfit.py --data_dir small-PhoMT
python main.py --model seq2seq  --config configs/base.yaml --data_dir small-PhoMT
python main.py --model bahdanau --config configs/base.yaml --data_dir small-PhoMT
python main.py --model luong    --config configs/base.yaml --data_dir small-PhoMT
```

Tham số khác: `--output_dir` (mặc định `outputs/`), `--max_epochs`, `--batch_size`, `--limit N` (chỉ lấy N cặp mỗi tập, đánh dấu `run_type: smoke`),
`--device`, `--time_budget_hours`, `--no_resume` (xóa kết quả cũ của mô hình đó trong `output_dir` rồi train lại).
Chạy lại cùng lệnh khi đã có `last.pth` sẽ train tiếp; được phép tăng `--max_epochs`, đổi các tham số khác thì bị từ chối.

Mỗi lần chạy ghi vào `outputs/<model>/`: `best.pth`, `last.pth`, `src_vocab.json`, `tgt_vocab.json`, `config.yaml`, `run_info.json`,
`history.csv` (train loss, dev loss, dev ROUGE-L theo epoch), `status.json`, `test_predictions.json`, `test_samples.json` và `metrics.json`
(số tham số, best epoch, loss, ROUGE-L dev/test, ROUGE-L theo độ dài câu, số câu test + hash thứ tự câu tham chiếu, thời gian train,
git commit, hash dữ liệu / vocabulary, phiên bản Python, PyTorch, CUDA, cuDNN, GPU và các thư viện).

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

Tự cài đặt theo LCS (`src/metrics.py`) vì tokenizer mặc định của `rouge_score` bỏ các ký tự ngoài `a-z0-9`, làm mất chữ tiếng Việt có dấu.
Câu dịch: greedy decoding, dừng ở `<eos>` (tối đa 200 token), bỏ `<bos>`/`<pad>`. Câu tham chiếu: câu gốc trong file JSON sau khi tokenize
(không thay từ lạ bằng `<unk>`). Điểm = trung bình ROUGE-L F1 của từng cặp câu (mỗi câu tính một lần).

`05_comparison.ipynb` chỉ so sánh khi cả 3 kết quả là bản train đầy đủ (không phải smoke) ở **cùng một git commit** (sạch, và không đổi commit
giữa lúc bắt đầu và kết thúc train), cùng hash dữ liệu và vocabulary, cùng seed, siêu tham số đúng `configs/base.yaml`,
cùng 2.000 câu test với cùng thứ tự câu tham chiếu.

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

- Seed 42 cho Python/NumPy/PyTorch, `cudnn.deterministic = True`, DataLoader train có `torch.Generator` riêng; split giữ nguyên.
- `last.pth` lưu model, optimizer, RNG của Python/NumPy/PyTorch/CUDA và RNG của DataLoader train; ghi bằng atomic save (file tạm + `os.replace`).
  Chạy tiếp từ checkpoint cho kết quả giống chạy liền mạch (đã kiểm tra trên CPU, xem bên dưới).
- Trước khi ghi bất kỳ file nào, `main.py` kiểm tra checkpoint cũ: khác cấu hình, khác SHA-256 dữ liệu hoặc vocabulary thì dừng, không ghi đè config / vocab cũ.
- `metrics.json` ghi git commit lúc bắt đầu và lúc kết thúc, hash dữ liệu/vocabulary, phiên bản thư viện và toàn bộ cấu hình.
- Cùng seed vẫn có thể lệch nhẹ giữa các loại GPU / phiên bản PyTorch / cuDNN.

## Kiểm thử (máy local: CPU và Apple MPS)

- 26 unit test đạt: tokenize/vocab, padding, shape và hidden size 256 × 3 lớp, padding không làm đổi kết quả, attention bằng 0 ở vị trí padding,
  teacher forcing song song khớp vòng lặp từng bước (logits + gradient), ROUGE-L, atomic save, đóng gói / khôi phục checkpoint từ zip và thư mục,
  train liên tục 3 epoch so với train 1 epoch rồi resume (trọng số giống hệt; test fail nếu bỏ khôi phục RNG của DataLoader hoặc RNG toàn cục),
  resume trên GPU (tự bỏ qua nếu máy không có GPU), time budget được kiểm tra trước mỗi epoch.
- `check_overfit.py`: cả 3 mô hình học thuộc 32 cặp câu thật (ROUGE-L 1.0); không đạt ngưỡng thì exit code 1.
- `main.py --limit 64`: chạy liền 3 epoch và chạy 1 epoch rồi resume cho trọng số, history và câu dịch test giống hệt (DataLoader `num_workers=2`).
- Dừng theo `--time_budget_hours` rồi chạy tiếp; resume bị từ chối khi đổi `batch_size`, `limit` hoặc sửa file dữ liệu, và config / vocab cũ không bị ghi đè.
- Các cell chế độ smoke của notebook 02–04 chạy giả lập trên MPS cho cả 3 mô hình (bước 3 giới hạn 500 câu vì không có GPU CUDA).
- Quét toàn bộ file sẽ commit và gói `results_*.zip`: không có đoạn 6 từ liên tiếp nào trùng câu PhoMT.

Chưa kiểm chứng trên Kaggle GPU.

## Kết quả thực nghiệm

Chưa chạy trên Kaggle. Sau khi chạy, `05_comparison.ipynb` sinh `results/comparison.csv` và các biểu đồ trong `results/figures/`.

| | Seq2Seq | Bahdanau | Luong |
| --- | --- | --- | --- |
| Số tham số | | | |
| Best epoch | | | |
| Dev ROUGE-L | | | |
| Test ROUGE-L | | | |
| Thời gian train | | | |

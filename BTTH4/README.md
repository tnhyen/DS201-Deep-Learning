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
│   ├── experiment.py        # 1 lần thí nghiệm: kiểm tra dữ liệu → train → test → metrics.json; train trên Kaggle; kiểm tra kết quả trước khi so sánh
│   ├── checkpoint.py        # atomic save, đóng gói / khôi phục checkpoint (thư mục hoặc zip)
│   ├── plots.py             # biểu đồ loss/ROUGE-L, attention heatmap
│   ├── utils.py             # seed, device, config, SHA-256, git commit, môi trường, số tham số
│   └── models/
│       ├── encoder.py       # Encoder LSTM dùng chung
│       ├── seq2seq.py       # Bài 1 (lớp cha: teacher forcing + greedy predict)
│       ├── bahdanau.py      # Bài 2
│       └── luong.py         # Bài 3
├── notebooks/
│   ├── 01_data_analysis.ipynb   # kiểm tra dữ liệu, độ dài câu, vocabulary, OOV
│   ├── 02_seq2seq.ipynb         # Bài 1: giới thiệu → môi trường → dữ liệu → mô hình → huấn luyện → đánh giá
│   ├── 03_bahdanau.ipynb        # Bài 2 (như trên, thêm attention heatmap)
│   ├── 04_luong.ipynb           # Bài 3 (như trên, thêm attention heatmap)
│   ├── 05_comparison.ipynb      # so sánh 3 bài từ results/
│   └── raw/                     # notebook tải nguyên từ Kaggle, chưa lọc (.gitignore chặn)
├── tests/                   # unit test: vocab, dataset, mô hình, ROUGE-L, checkpoint, resume, lọc notebook, kiểm tra kết quả
├── results/                 # chỉ số liệu tổng hợp: metrics, history, config, biểu đồ (giải nén từ Kaggle)
├── main.py                  # chạy 1 bài từ dòng lệnh: train → chọn best theo dev → test
├── checks.py                # kiểm tra trước khi train: unit test, overfit 32 cặp câu, smoke test
├── clean_notebook.py        # lọc notebook đã chạy trên Kaggle trước khi commit
└── requirements.txt
```

## Chạy

### Kaggle

**Chuẩn bị** (làm 1 lần): upload 3 file small-PhoMT thành Kaggle Dataset riêng tư. Mỗi bài một notebook Kaggle import từ
`notebooks/02_seq2seq.ipynb`, `03_bahdanau.ipynb`, `04_luong.ipynb`; *Settings*: **GPU T4**, **Internet On**; *Add Input* dataset vừa tạo.
Notebook tự tìm dữ liệu trong `/kaggle/input` và kiểm tra số cặp câu + SHA-256 (`check_data`).

Ô đầu notebook có 3 biến:

- `MODEL`: `seq2seq` / `bahdanau` / `luong`.
- `GIT_COMMIT`: commit hash đầy đủ của source code. Notebook clone repo về đúng commit này và kiểm tra code sạch (`check_environment`);
  commit được ghi vào `metrics.json` (`git_commit_at_start`, `git_commit`) và hiện trong bảng kết quả của notebook.
- `OLD_CHECKPOINT`: để trống khi train mới; điền đường dẫn checkpoint của phiên trước khi train tiếp (xem bên dưới).

**Kiểm tra trước khi train chính thức** (tách khỏi notebook huấn luyện, chạy 1 lần trên GPU, ví dụ trong một notebook nháp):

```python
!git clone -q https://github.com/tnhyen/DS201-Deep-Learning.git && cd DS201-Deep-Learning && git checkout -q <GIT_COMMIT>
%cd DS201-Deep-Learning/BTTH4
!python checks.py                       # cả 3 mô hình; hoặc --models bahdanau, --only unit overfit
```

`checks.py` lần lượt chạy: unit test; overfit 32 cặp câu thật (ROUGE-L phải ≥ 0.9); smoke test gồm (1) 200 cặp câu × 1 epoch qua toàn bộ pipeline,
(2) đóng gói checkpoint → khôi phục vào thư mục mới → train tiếp tới epoch 2, (3) 1 epoch trên dữ liệu đầy đủ để in thời gian 1 epoch,
GPU memory cao nhất và ước lượng thời gian 30 epoch. Sai ở bước nào thì dừng với exit code 1. Muốn kiểm tra khôi phục qua 2 session:
`--restore_from <output của lần chạy trước>/checks/<model>/pipeline/<model>`.

**Train chính thức**: *Save Version → Save & Run All (Commit)* để Kaggle lưu `/kaggle/working` thành output của version.
Ô huấn luyện gọi `train_on_kaggle` (`src/experiment.py`):

1. `last.pth`, `best.pth`, config, vocabulary, `run_info.json`, `history.csv` được ghi atomic vào `outputs/<model>/` ở cuối **mỗi epoch**.
2. Time budget: trước **mỗi** epoch ước lượng thời gian 1 epoch (1.2 × epoch lâu nhất đã chạy, kể cả trước khi resume), không bắt đầu epoch mới nếu
   vượt hạn = 12 giờ − 1 giờ dự phòng (đánh giá test, đóng gói, Kaggle lưu output) − thời gian session đã dùng.
3. Luôn đóng gói `checkpoints_<model>.zip` (kể cả khi train lỗi giữa chừng). Nếu hết giờ, notebook báo lỗi ở ô huấn luyện sau khi đã lưu checkpoint.

**Train tiếp ở session sau**: tạo version mới, *Add Input* output của version trước (hoặc Dataset / Drive chứa `checkpoints_<model>.zip`),
điền `OLD_CHECKPOINT` = thư mục `outputs/<model>` hoặc file zip đó, rồi chạy lại. Code chỉ chạy tiếp khi cấu hình, hash dữ liệu và hash vocabulary
khớp checkpoint; kết quả giống train liền mạch. Nếu checkpoint đã train xong, notebook không train thêm mà chỉ nạp best model và đánh giá lại.
Có thể train tiếp bằng commit mới hơn nếu commit đó không đổi logic thực nghiệm (xem phần so sánh), cả 2 commit đều được ghi lại.

**Đưa kết quả lên GitHub**

1. `results_<model>.zip` (metrics, history, config, biểu đồ loss / ROUGE-L) → giải nén vào `BTTH4/results/<model>/`.
2. Notebook đã chạy: trong version đã chạy xong, tải file `.ipynb` có output về `notebooks/raw/` (thư mục bị `.gitignore` chặn), rồi lọc:

   ```bash
   python clean_notebook.py notebooks/raw/03_bahdanau.ipynb notebooks/03_bahdanau.ipynb
   ```

   Giữ nguyên source (kể cả `GIT_COMMIT`) và output: log train / dev từng epoch, loss, ROUGE-L, bảng, biểu đồ, thông tin GPU, 5 câu dịch minh họa
   và 3 attention heatmap (ô có tag `phomt-examples`). Chỉ bỏ: các dòng câu dev in trong log train, tên tài khoản trong đường dẫn
   `/kaggle/input/datasets/<owner>/`, id dataset / kernel trong metadata, các lần cập nhật trung gian của thanh tiến trình. Ngoài ô minh họa,
   nếu output còn đoạn 6 từ liên tiếp trùng câu của small-PhoMT thì script dừng và không ghi file.
3. Khi đủ 3 bài, chạy `05_comparison.ipynb` ở máy, rồi commit `results/` và notebook đã lọc.

**Không push**: dataset, checkpoint (`*.pth`, `checkpoints_*.zip`), vocabulary, `test_predictions.json` / `test_samples.json` (đủ 2.000 câu dịch),
`run_info.json`, `status.json`; `.gitignore` chặn các file này.

### Local / dòng lệnh

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
python checks.py --data_dir small-PhoMT --timing_limit 500   # unit + overfit + smoke (không có GPU thì giới hạn bước đo thời gian)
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

`05_comparison.ipynb` chỉ so sánh khi `validate_results` (`src/experiment.py`) xác nhận: cả 3 là bản train đầy đủ (không phải smoke), siêu tham số và seed
đúng `configs/base.yaml`, cùng hash dữ liệu và vocabulary, cùng 2.000 câu test với cùng thứ tự câu tham chiếu, và mọi commit đã dùng (lúc bắt đầu
và lúc kết thúc train của từng bài, code sạch) **tương đương về logic thực nghiệm**: các file quyết định kết quả (`configs/base.yaml`, `src/vocab.py`,
`src/dataset.py`, `src/metrics.py`, `src/trainer.py`, `src/models/*.py`) giống hệt nhau giữa các commit (đọc bằng `git show`). Các bài vì vậy có thể
train ở commit khác nhau nếu commit sau chỉ đổi cách tổ chức code / notebook; notebook in bảng commit của từng bài.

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
- Trước khi ghi bất kỳ file nào, `run_experiment` kiểm tra checkpoint cũ: khác cấu hình, khác SHA-256 dữ liệu hoặc vocabulary thì dừng, không ghi đè config / vocab cũ.
- `metrics.json` ghi git commit lúc bắt đầu và lúc kết thúc, hash dữ liệu/vocabulary, phiên bản thư viện và toàn bộ cấu hình.
- Cùng seed vẫn có thể lệch nhẹ giữa các loại GPU / phiên bản PyTorch / cuDNN.

## Kiểm thử (máy local: CPU và Apple MPS)

- 31 unit test đạt: tokenize/vocab, padding, shape và hidden size 256 × 3 lớp, padding không làm đổi kết quả, attention bằng 0 ở vị trí padding,
  teacher forcing song song khớp vòng lặp từng bước (logits + gradient), ROUGE-L, atomic save, đóng gói / khôi phục checkpoint từ zip và thư mục,
  train liên tục 3 epoch so với train 1 epoch rồi resume (trọng số giống hệt; test fail nếu bỏ khôi phục RNG của DataLoader hoặc RNG toàn cục),
  resume trên GPU (tự bỏ qua nếu máy không có GPU), time budget được kiểm tra trước mỗi epoch, lọc notebook (giữ kết quả, bỏ câu trong log,
  phát hiện câu còn sót), kiểm tra kết quả trước khi so sánh (nhận commit tương đương, từ chối commit khác logic / cấu hình khác / smoke).
- `checks.py`: overfit 32 cặp câu thật đạt ROUGE-L 1.0 cho cả 3 mô hình; unit + overfit + smoke đạt trên MPS với Luong (bước đo thời gian giới hạn 300 câu).
- `main.py --limit 64`: chạy liền 3 epoch và chạy 1 epoch rồi resume cho trọng số, history và câu dịch test giống hệt (DataLoader `num_workers=2`).
- Dừng theo `--time_budget_hours` rồi chạy tiếp; resume bị từ chối khi đổi `batch_size`, `limit` hoặc sửa file dữ liệu, và config / vocab cũ không bị ghi đè.
- So với commit `7b4011e` (trước khi chuyển phần điều phối vào `src/experiment.py`): cùng lệnh `--limit 64 --max_epochs 2` cho history, metrics,
  câu dịch test và trọng số best model giống hệt; checkpoint train 1 epoch bằng code cũ, train tiếp bằng code mới cũng giống train liền.
- Notebook 02, 03 chạy thật bằng kernel Jupyter trên MPS (300 cặp câu, 2 epoch), lọc bằng `clean_notebook.py` đạt; notebook 05 chạy với kết quả từ 2 commit tương đương.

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
| Commit (bắt đầu / kết thúc train) | | | |

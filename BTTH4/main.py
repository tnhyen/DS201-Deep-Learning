import argparse
import os

from src.experiment import CONFIG_PATH, ROOT, run_experiment
from src.models import MODELS


def parse_args():
    parser = argparse.ArgumentParser(description="DS201 Lab 4 - dịch máy Anh-Việt với LSTM Encoder-Decoder")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--output_dir", default=os.path.join(ROOT, "outputs"))
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="chỉ lấy N cặp câu đầu mỗi tập (smoke test)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--time_budget_hours", type=float, default=None,
                        help="dừng train (đã lưu last.pth) trước khi vượt quá số giờ này, ví dụ 11 trên Kaggle")
    parser.add_argument("--no_resume", action="store_true", help="xóa kết quả cũ trong output_dir/<model>, train lại từ đầu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args.model, args.data_dir, args.output_dir, args.config, args.max_epochs, args.batch_size,
                   args.limit, args.device, args.time_budget_hours, args.no_resume)

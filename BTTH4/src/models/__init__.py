from .bahdanau import BahdanauSeq2Seq
from .luong import LuongSeq2Seq
from .seq2seq import Seq2SeqLSTM

MODELS = {
    "seq2seq": Seq2SeqLSTM,
    "bahdanau": BahdanauSeq2Seq,
    "luong": LuongSeq2Seq
}


def build_model(name: str, src_vocab_size: int, tgt_vocab_size: int, model_config: dict):
    if name not in MODELS:
        raise ValueError(f"Không có mô hình '{name}', chọn một trong {list(MODELS)}")
    kwargs = dict(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        embedding_dim=model_config["embedding_dim"],
        hidden_size=model_config["hidden_size"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"]
    )
    if name == "luong":
        kwargs["score"] = model_config.get("luong_score", "dot")
    return MODELS[name](**kwargs)

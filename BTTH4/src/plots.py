import matplotlib.pyplot as plt
import pandas as pd


def plot_history(history: pd.DataFrame, title: str = "", save_path: str | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="train")
    axes[0].plot(history["epoch"], history["dev_loss"], marker="o", label="dev")
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["dev_rouge_l"], marker="o", color="tab:green")
    axes[1].set(xlabel="epoch", ylabel="ROUGE-L F1", title="Dev ROUGE-L")
    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_attention(attention, src_tokens: list[str], tgt_tokens: list[str], title: str = "", save_path: str | None = None):
    '''attention: (len(tgt_tokens), len(src_tokens))'''
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(src_tokens)), max(4, 0.4 * len(tgt_tokens))))
    image = ax.imshow(attention, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(src_tokens)), src_tokens, rotation=60, ha="right")
    ax.set_yticks(range(len(tgt_tokens)), tgt_tokens)
    ax.set(xlabel="source (English)", ylabel="output (Vietnamese)", title=title)
    fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_attention_examples(run_dir: str, sources: list[str], n: int = 3, min_len: int = 6, max_len: int = 14):
    '''Heatmap attention của best model khi dịch n câu nguồn có độ dài trong [min_len, max_len] token.'''
    import os
    import torch
    from .trainer import load_trained, translate_sentence

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, config = load_trained(run_dir, device)
    os.makedirs(os.path.join(run_dir, "figures"), exist_ok=True)
    chosen = [s for s in sources if min_len <= len(s.split()) <= max_len][:n]
    for i, sentence in enumerate(chosen):
        src_tokens, hypothesis, attention = translate_sentence(model, sentence, src_vocab, tgt_vocab, device)
        tgt_tokens = hypothesis + ["<eos>"] if attention.shape[0] > len(hypothesis) else hypothesis
        plot_attention(attention, src_tokens, tgt_tokens, title=f"{config['model_name']}: {sentence}",
                       save_path=os.path.join(run_dir, "figures", f"{config['model_name']}_attention_{i}.png"))

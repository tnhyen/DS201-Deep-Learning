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

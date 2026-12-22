"""Class 7-5：保存小型 GPT 与词表，再创建新模型加载并继续生成。

运行：/opt/sglang/bin/python save_load_codex.py
文件写到本脚本所在目录的 demo_artifacts/。这是模型使用练习，不含优化器恢复。
"""

import json
from pathlib import Path

import torch

from data_codex import SEQ_LEN
from generate_codex import generate
from model_codex import TinyGPT
from train_codex import train_model


def main():
    model, char_to_id, id_to_char, device = train_model(epochs=8)
    output_dir = Path(__file__).resolve().parent / "demo_artifacts"
    output_dir.mkdir(exist_ok=True)
    weights_path = output_dir / "tiny_gpt_weights.pth"
    vocab_path = output_dir / "vocab.json"

    # state_dict 只保存参数和持久化缓冲区；结构要由 Python 代码重新创建。
    torch.save(model.state_dict(), weights_path)
    vocab_path.write_text(json.dumps(char_to_id, ensure_ascii=False, indent=2),
                          encoding="utf-8")

    loaded_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    loaded_id_to_char = {i: char for char, i in loaded_vocab.items()}
    reloaded = TinyGPT(vocab_size=len(loaded_vocab), max_seq_len=SEQ_LEN).to(device)
    weights = torch.load(weights_path, map_location=device, weights_only=True)
    reloaded.load_state_dict(weights)

    # eval() 后，同一输入的 logits 应与保存前一致。
    model.eval()
    reloaded.eval()
    x = torch.tensor([[loaded_vocab[c] for c in "春眠"]], device=device)
    with torch.no_grad():
        before, after = model(x), reloaded(x)
    print("加载前后 logits 相同：", torch.allclose(before, after))
    assert torch.allclose(before, after)
    print("加载后生成：", generate(reloaded, "春眠", loaded_vocab,
                               loaded_id_to_char, device, greedy=True,
                               stop_char="。"))
    print("权重：", weights_path)
    print("词表：", vocab_path)


if __name__ == "__main__":
    main()

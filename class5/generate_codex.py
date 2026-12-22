"""Class 5-4：训练小型 GRU，逐 token 生成字符。

运行：/opt/sglang/bin/python generate_codex.py
每轮只向模型送入新生成的一个 token，隐藏状态负责保留此前的信息。
"""

import torch

from framework_rnn_codex import train_model


@torch.no_grad()
def generate(model, prompt, char_to_id, id_to_char, device, new_tokens=20):
    model.eval()
    # 字符词表只包含训练文本中的字符；提示词若出现新字符会报 KeyError。
    prompt_ids = [char_to_id[char] for char in prompt]
    if not prompt_ids:
        raise ValueError("提示词至少要有一个字符")

    # 先把整个提示词送入模型。最后一个位置的 logits 预测下一个 token。
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)  # (1,T)
    logits, state = model(x)
    result = prompt

    for _ in range(new_tokens):
        next_id = int(logits[0, -1].argmax())  # 贪心选择分数最高的字符。
        result += id_to_char[next_id]
        # 下一次只输入刚选出的 1 个 token，T=1；传入旧 state。
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, state = model(x, state)
    return result


def main():
    model, char_to_id, id_to_char, device = train_model("GRU", epochs=8)
    print("生成结果：", generate(model, "春眠", char_to_id, id_to_char, device))
    # 这里的窗口互相重叠但训练时每批状态都从零开始。
    # 若要跨批次保留 state，需要保持序列顺序，并在合适位置 detach。


if __name__ == "__main__":
    main()

"""Class 7-4：小型 GPT 逐 token 生成、temperature、top-k 与停止条件。

运行：/opt/sglang/bin/python generate_codex.py
本例每一步重新计算最近 T 个 token；尚未实现 KV cache。
"""

import torch

from train_codex import train_model


@torch.no_grad()
def generate(model, prompt, char_to_id, id_to_char, device,
             max_new_tokens=20, temperature=1.0, top_k=None,
             stop_char=None, greedy=False):
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")
    if not prompt:
        raise ValueError("提示词不能为空")
    model.eval()
    ids = [char_to_id[char] for char in prompt]  # 未登录字符会触发 KeyError。
    stop_id = char_to_id[stop_char] if stop_char is not None else None

    for _ in range(max_new_tokens):
        # 位置嵌入只支持最多 T 个位置，所以仅保留最近的 T 个 token。
        context = torch.tensor([ids[-model.max_seq_len:]], device=device)
        logits = model(context)[0, -1]  # 最后位置预测下一个 token，形状 (V,)。
        logits = logits / temperature
        if top_k is not None:
            if not 1 <= top_k <= logits.numel():
                raise ValueError("top_k 必须在 1 到词表大小之间")
            threshold = torch.topk(logits, top_k).values[-1]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        if greedy:
            next_id = int(logits.argmax())
        else:
            probabilities = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probabilities, num_samples=1))
        ids.append(next_id)
        if next_id == stop_id:
            break
    return "".join(id_to_char[i] for i in ids)


def main():
    model, char_to_id, id_to_char, device = train_model(epochs=8)
    print("贪心生成：", generate(model, "春眠", char_to_id, id_to_char, device,
                              greedy=True, stop_char="。"))
    torch.manual_seed(7)  # 固定采样随机起点，便于复现实验。
    print("采样生成：", generate(model, "春眠", char_to_id, id_to_char, device,
                              temperature=0.8, top_k=5, stop_char="。"))


if __name__ == "__main__":
    main()

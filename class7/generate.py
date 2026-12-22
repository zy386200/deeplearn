import torch

from train import train_model

@torch.no_grad()
def generate(model, prompt, char_to_id, id_to_char, device, max_new_tokens=20,temperature=1.0, top_k=None, stop_char=None, greedy=False):
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0")
    if not prompt:
        raise ValueError("提示词不能为空")
    model.eval()
    ids = [char_to_id[char] for char in prompt]
    stop_id = char_to_id[stop_char] if stop_char is not None else None

    for _ in rang(max_new_tokens):
        context = torch.tensor([ids[-model.max_seq_len:]], device=device)
        # `ids[-model.max_seq_len:]` 已经是一个列表。外面再套一层 []，是为了增加batch 维度，表示“这一批有 1 条序列”。
        logits = model(context)[0, -1] # 类似cpp的数组取数，array[0][3]
        logits = logits / temperature
        if top_k is not None:
            if not 1 <= top_k <= logits.numel():
                raise ValueError("top_k 必须在1 - vocab_size之间")
            threshold = torch.topk(logits, top_k).values[-1]
            # torch.topk(logits, 2) 找出最大的 2 个分数，返回的结果包含：
            # values  = [2.0, 1.5]  分数，默认从大到小排列  
            # indices = [3, 1]      这些分数原来的位置
            # .values 取其中的分数；`[-1]` 取最后一个，也就是第 top_k 大的分数。
            logits = logits.masked_fill(logits < threshold, float("-inf"))
            # masked_fill 的意思是：根据布尔掩码，把指定位置替换成某个值。
            # logits < threshold, PyTorch 会把张量中的每个元素分别与 threshold 比较，返回一个形状相同的布尔张量
            # 但是pytorch张量才可以这样比较，普通列表不行
            
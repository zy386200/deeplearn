"""第 4 阶段·练习 4：使用已有模型目录中的现成 Tokenizer。

运行：python tokenizer_codex.py
或：python tokenizer_codex.py /你的/模型目录
需要该目录包含 tokenizer 文件；这里只加载 tokenizer，不加载模型权重。
"""

import sys
from pathlib import Path

from transformers import AutoTokenizer

DEFAULT_MODEL_DIR = Path("/sw_home/o26383/models/Qwen3-4B-Instruct-2507-HF")


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL_DIR
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到本地模型目录：{model_dir}")

    # local_files_only=True：只使用服务器现有文件，不访问网络。
    # .from_pretrained(...)（加载预训练配置的类方法）
    # 在步骤 1 里，你是自己写 build_vocab 从零统计字符建词表；
    # 而真实大模型的词表（比如几万到十几万个子词）都是提前训练好、存成文件（如 tokenizer.json）的。
    # 调用 .from_pretrained(...) 就是直接把这套现成的“词表 + 切词规则”读进内存。
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    # tokenizer 是AutoTokenizer自动根据模型选取分词器类创建的实例
    print("Tokenizer 类型：", type(tokenizer))
    print("Tokenizer 类型：", type(tokenizer).__name__)
    print("词表大小 V：", len(tokenizer))
    print("PAD/EOS token：", tokenizer.pad_token, tokenizer.eos_token)

    texts = ["你好，今天怎么样？", "你好！"]
    # truncation=True（长的截断）：开启截断开关。如果某条句子切出来的 token 数量超过了上限，直接把超出部分切掉，防止超长句子撑爆显存或超出模型限制。
    # max_length=32（长度上限）：配合 truncation=True 生效，规定每条样本最多只保留 32 个 token（也就是最终张量的时间步维度 T <= 32）。
    batch = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
    print("input_ids：\n", batch["input_ids"])
    print("attention_mask：\n", batch["attention_mask"])
    print("形状：", tuple(batch["input_ids"].shape))  # (B,T)
    print("第一条解码：", tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True))

    # 子词 tokenizer 的 token 不一定恰好等于一个汉字；观察实际切分结果。
    first_ids = batch["input_ids"][0].tolist()
    print("第一条的 token：", tokenizer.convert_ids_to_tokens(first_ids))


if __name__ == "__main__":
    main()

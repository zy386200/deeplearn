import sys
from pathlib import Path
from transformers import AutoTokenizer

DEFAULT_MODEL_DIR = Path("/sw_home/o26383/models/Qwen3-4B-Instruct-2507-HF")

def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL_DIR
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到本地模型目录：{model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    print("Tokenizer 类型：", type(tokenizer).__name__)
    print("词表大小 V：", len(tokenizer))
    print("PAD/EOS token：", tokenizer.pad_token, tokenizer.eos_token)

    texts = ["你好，今天怎么样？", "你好！", "吃饭了吗？", "学习深度学习class4"]
    batch = tokenizer(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
    print("input_ids：\n", batch["input_ids"])
    print("attention_mask：\n", batch["attention_mask"])
    print("形状：", tuple(batch["input_ids"].shape))  # (B,T)

    for num_raw, text in enumerate(batch["input_ids"]):
        print(f"第{num_raw}行的语句解码得到的句子为：{tokenizer.decode(text, skip_special_tokens=True)}")

if __name__ == "__main__":
    main()

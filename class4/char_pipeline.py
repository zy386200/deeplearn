text = "hello world! hello pytorch!"

# ==========================================
# 步骤 1：字符词表（Character Vocabulary）
# ==========================================

# 1. 去重并排序，得到词表里的所有不重复字符
chars = sorted(set(text))
vocab_size = len(chars)  # 词表大小 V

# 2. 建立双向查表字典：字符 <-> 整数 ID
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s: str) -> list[int]:
    """把字符串变成整数 ID 列表"""
    return [stoi[ch] for ch in s]


def decode(ids: list[int]) -> str:
    """把整数 ID 列表还原回字符串"""
    return "".join([itos[i] for i in ids])


# ==========================================
# 步骤 2：下一个 token 标签（Next-Token Prediction）
# ==========================================

all_ids = encode(text)

# 输入 X 去掉最后一个字，目标 y 去掉第一个字，刚好错开一位
X = all_ids[:-1]
y = all_ids[1:]


# ==========================================
# 运行结果与可视化检查
# ==========================================
if __name__ == "__main__":
    print(f"词表大小 V = {vocab_size}")
    print(f"词表内容: {chars}")
    print(f"编码结果 (前 10 个): {all_ids[:10]}")

    restored = decode(all_ids)
    assert restored == text, f"还原失败！期望 {text!r}，实际 {restored!r}"
    print("步骤 1 验收通过：encode -> decode 无损还原！")

    assert len(X) == len(y) == len(all_ids) - 1
    print("\n前 8 个位置的预测任务 (输入 -> 目标):")
    for i in range(8):
        in_id, tgt_id = X[i], y[i]
        print(f"位置 {i}: 输入 {itos[in_id]!r} (ID={in_id:2d})  -->  预测 {itos[tgt_id]!r} (ID={tgt_id:2d})")
    print("\n步骤 2 验收通过！")
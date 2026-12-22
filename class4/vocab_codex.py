"""第 4 阶段·练习 1：字符词表、编码与解码。直接运行本文件。"""

TEXT = "你好，你好！"


def build_vocab(text: str):
    # set 去重；sorted 固定编号顺序，避免每次运行得到不同的 ID。
    chars = sorted(set(text))
    char_to_id = {char: index for index, char in enumerate(chars)}
    id_to_char = {index: char for char, index in char_to_id.items()}
    return char_to_id, id_to_char


def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    # 字符级方案：这里的一个 token 就是一个字符，包括标点。
    return [char_to_id[char] for char in text]


def decode(ids: list[int], id_to_char: dict[int, str]) -> str:
    return "".join(id_to_char[index] for index in ids)


def main():
    char_to_id, id_to_char = build_vocab(TEXT)
    ids = encode(TEXT, char_to_id)
    restored = decode(ids, id_to_char)

    print("原文：", TEXT)
    print("词表：", char_to_id)
    print("词表大小 V：", len(char_to_id))
    print("编码后的 ID：", ids)
    print("解码后的文本：", restored)
    assert restored == TEXT

    # 思考：如果 encode("再见", char_to_id)，其中的新字符会发生什么？
    # 真实 tokenizer 通常有处理未知 token 的策略；我们先用这个错误发现问题。


if __name__ == "__main__":
    main()

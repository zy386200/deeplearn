
TEXT = "你好，这是深度学习的第四节课，vocab.py"


def build_vocab(text: str):
    chars = sorted(set(text))
    char_to_id = {char: id for id, char in enumerate(chars)}
    id_to_char = {id: char for char, id in char_to_id.items()}
    return char_to_id, id_to_char

def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    return [char_to_id[char] for char in text]

def decode(ids: list[int], id_to_char: dict[int, str]) -> str:
    return "".join([id_to_char[id] for id in ids])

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

if __name__ == "__main__":
    main()

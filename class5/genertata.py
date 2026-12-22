import torch

from framework_rnn import train


@torch.no_grad()
def generate(model, prompt, char_to_id, id_to_char, device, new_tokens=20):
    model.eval()
    prompt_ids = [char_to_id[char] for char in prompt]
    if not prompt_ids:
            raise ValueError("提示词至少要有一个字符")

    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, state = model(x)
    result = prompt

    for i in range(new_tokens):
        next_id = int(logits[0, -1].argmax())
        result += id_to_char[next_id]
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, state = model(x, state)
    return result

def main():
    model, char_to_id, id_to_char, device = train("RNN", epochs=15)
    result = generate(model=model, prompt="三", char_to_id=char_to_id, id_to_char=id_to_char, device=device, new_tokens=1000)
    print(f"输出结果：「{result}」")

if __name__ == "__main__":
    main()
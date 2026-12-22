"""Class 5-3：在同一字符任务中对照 GRU 和 LSTM。

运行：/opt/sglang/bin/python gated_rnn_codex.py
重点观察 h 与 c 的形状；这里只对照结构，不根据小数据损失评判优劣。
"""

from framework_rnn_codex import train_model


def main():
    for kind in ("GRU", "LSTM"):
        print("\n=====", kind, "=====")
        train_model(kind, epochs=8)


if __name__ == "__main__":
    main()

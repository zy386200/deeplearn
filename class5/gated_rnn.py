from framework_rnn import train


def main():
    for kind in ("GRU", "LSTM"):
        print("\n=====", kind, "=====")
        train(kind, epochs=8)


if __name__ == "__main__":
    main()
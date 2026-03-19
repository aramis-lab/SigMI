import random

TRAIN = 0.8
VAL = 0.1
TEST = 0.1

SEED = 42

datasets = {
    "synth_alle": 185,
    "synth_bigb": 290,
    "synth_mida": 184,
    "synth_skul": 488,
    "synth_vasc": 196,
    "remind": 114,
}


def gen_splits(n):
    random.seed(SEED)
    idxs = list(range(n))
    random.shuffle(idxs)
    train_end = int(n * TRAIN)
    val_end = train_end + int(n * VAL)
    train = idxs[:train_end]
    val = idxs[train_end:val_end]
    test = idxs[val_end:]
    return train, val, test


def main():
    for dataset, n in datasets.items():
        train, val, test = gen_splits(n)
        print(f"{dataset}:")
        print(f"  train: {train}")
        print(f"  val: {val}")
        print(f"  test: {test}")


if __name__ == "__main__":
    main()

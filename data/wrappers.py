import monai.data


class TransformedDataset(monai.data.Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __getitem__(self, index):
        return self.transform(self.base_dataset[index])

    def __len__(self):
        return len(self.base_dataset)


class RepeatedDataset(monai.data.Dataset):
    def __init__(self, base_dataset, repeats: int):
        assert repeats >= 1, "repeats must be >= 1"
        self.base_dataset = base_dataset
        self.repeats = repeats

    def __getitem__(self, index):
        base_idx = index // self.repeats
        sample = self.base_dataset[base_idx]
        sample["patch_id"] = index % self.repeats
        return sample

    def __len__(self):
        return len(self.base_dataset) * self.repeats

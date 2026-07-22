import monai.data
from monai.transforms import Randomizable


class RandomChoice(Randomizable):
    """choose one item with a reproducible MONAI random stream."""

    def __call__(self, items):
        return items[self.R.randint(len(items))]


class VariantDataset:
    """expose one random variant and modality pair per logical sample access."""

    def __init__(
        self,
        base_dataset,
        sample_variants,
        modality_subsets,
        extra_tensor_keys,
    ):
        self.base_dataset = base_dataset
        self.sample_variants = sample_variants
        self.modality_subsets = modality_subsets
        self.extra_tensor_keys = extra_tensor_keys
        self.transform = RandomChoice()

    def __getitem__(self, index):
        variants = self.sample_variants[index]
        variant = variants[0] if len(variants) == 1 else self.transform(variants)
        selections = {}
        for target_modality, candidate_modalities in self.modality_subsets.items():
            available = [
                modality
                for modality in candidate_modalities
                if modality in variant["modalities"]
            ]
            modality = (
                available[0] if len(available) == 1 else self.transform(available)
            )
            selections[target_modality] = modality

        selected_modalities = list(dict.fromkeys(selections.values()))
        tensor_keys = list(
            dict.fromkeys([*selected_modalities, *self.extra_tensor_keys])
        )
        sample = self.base_dataset.get_item(
            variant["index"],
            tensor_keys=tensor_keys,
        )
        result = {
            key: value
            for key, value in sample.items()
            if key not in selected_modalities
        }
        for target_modality, source_modality in selections.items():
            result[target_modality] = sample[source_modality]
            result[f"{target_modality}_modality"] = source_modality
        return result

    def __len__(self):
        return len(self.sample_variants)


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

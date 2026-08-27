import monai.data
from monai.transforms import Randomizable


class RandomChoice(Randomizable):
    """choose one item with a reproducible MONAI random stream."""

    def __call__(self, items):
        return items[self.R.randint(len(items))]


class VariantDataset:
    """expose one variant and distinct modality pair per logical sample."""

    def __init__(
        self,
        base_dataset,
        sample_variants,
        modality_subsets,
        extra_tensor_keys,
        resample_each_access,
        seed,
    ):
        self.base_dataset = base_dataset
        self.sample_variants = sample_variants
        self.modality_subsets = modality_subsets
        self.extra_tensor_keys = extra_tensor_keys
        self.resample_each_access = resample_each_access
        self.transform = RandomChoice()
        self.transform.set_random_state(seed=seed)
        if resample_each_access:
            self.static_variant_selections = None
            self.static_selections = None
        else:
            self.static_variant_selections = [
                [
                    (variant, self._sample_modalities(variant))
                    for variant in variants
                ]
                for variants in sample_variants
            ]
            self.static_selections = [
                selections[0]
                if len(selections) == 1
                else self.transform(selections)
                for selections in self.static_variant_selections
            ]

    def _sample_modalities(self, variant):
        available_by_target = {
            target_modality: [
                modality
                for modality in candidate_modalities
                if modality in variant["modalities"]
            ]
            for target_modality, candidate_modalities in self.modality_subsets.items()
        }
        c1_candidates = [
            modality
            for modality in available_by_target["c1"]
            if any(
                c2_modality != modality
                for c2_modality in available_by_target["c2"]
            )
        ]
        assert c1_candidates, (
            f"Variant '{variant['variant']}' has no distinct c1/c2 modality pair"
        )
        c1_modality = (
            c1_candidates[0]
            if len(c1_candidates) == 1
            else self.transform(c1_candidates)
        )
        c2_candidates = [
            modality
            for modality in available_by_target["c2"]
            if modality != c1_modality
        ]
        c2_modality = (
            c2_candidates[0]
            if len(c2_candidates) == 1
            else self.transform(c2_candidates)
        )
        return {"c1": c1_modality, "c2": c2_modality}

    def _sample_selection(self, variants):
        variant = variants[0] if len(variants) == 1 else self.transform(variants)
        return variant, self._sample_modalities(variant)

    def _load_selection(self, variant, selections):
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
            result[f"modality_{target_modality}"] = source_modality
        return result

    def __getitem__(self, index):
        if self.static_selections is None:
            variant, selections = self._sample_selection(self.sample_variants[index])
        else:
            variant, selections = self.static_selections[index]
        return self._load_selection(variant, selections)

    def get_variant(self, index, variant_index):
        if self.static_variant_selections is None:
            variant = self.sample_variants[index][variant_index]
            selections = self._sample_modalities(variant)
        else:
            variant, selections = self.static_variant_selections[index][variant_index]
        return self._load_selection(variant, selections)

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

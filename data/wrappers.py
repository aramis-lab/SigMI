import monai.data
from monai.transforms import Randomizable


class RandomChoice(Randomizable):
    """choose one item with a reproducible MONAI random stream."""

    def __call__(self, items):
        return items[self.R.randint(len(items))]


class VariantDataset:
    """expose one configured variant/modality pair per logical sample."""

    def __init__(
        self,
        base_dataset,
        sample_variants,
        modality_subsets,
        extra_tensor_keys,
        resample_each_access,
        seed,
        cross_variant_probability=0.0,
        cross_variant_subsets=None,
    ):
        self.base_dataset = base_dataset
        self.sample_variants = sample_variants
        self.modality_subsets = modality_subsets
        self.extra_tensor_keys = extra_tensor_keys
        self.resample_each_access = resample_each_access
        self.cross_variant_probability = float(cross_variant_probability)
        self.cross_variant_subsets = cross_variant_subsets
        assert 0.0 <= self.cross_variant_probability <= 1.0, (
            "cross_variant_probability must be between 0 and 1"
        )
        if self.cross_variant_probability > 0.0:
            assert self.cross_variant_subsets is not None, (
                "cross_variant sampling requires c1/c2 modality lists"
            )
            assert all(len(variants) >= 2 for variants in sample_variants), (
                "cross_variant sampling requires at least two variants per sample"
            )
        self.transform = RandomChoice()
        self.transform.set_random_state(seed=seed)
        if resample_each_access:
            self.static_variant_selections = None
            self.static_selections = None
        else:
            self.static_variant_selections = [
                [
                    self._sample_selection(variants, anchor_variant=variant)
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

    def _sample_modalities(self, variant, modality_subsets, distinct):
        available_by_target = {
            target_modality: [
                modality
                for modality in candidate_modalities
                if modality in variant["modalities"]
            ]
            for target_modality, candidate_modalities in modality_subsets.items()
        }
        c1_candidates = available_by_target["c1"]
        if distinct:
            c1_candidates = [
                modality
                for modality in c1_candidates
                if any(
                    c2_modality != modality
                    for c2_modality in available_by_target["c2"]
                )
            ]
        assert c1_candidates, (
            f"Variant '{variant['variant']}' has no valid c1 modality"
        )
        c1_modality = (
            c1_candidates[0]
            if len(c1_candidates) == 1
            else self.transform(c1_candidates)
        )
        c2_candidates = available_by_target["c2"]
        if distinct:
            c2_candidates = [
                modality for modality in c2_candidates if modality != c1_modality
            ]
        assert c2_candidates, (
            f"Variant '{variant['variant']}' has no valid c2 modality"
        )
        c2_modality = (
            c2_candidates[0]
            if len(c2_candidates) == 1
            else self.transform(c2_candidates)
        )
        return {"c1": c1_modality, "c2": c2_modality}

    def _sample_modality(self, variant, candidates, target_modality):
        available = [
            modality for modality in candidates if modality in variant["modalities"]
        ]
        assert available, (
            f"Variant '{variant['variant']}' has no valid {target_modality} modality"
        )
        return available[0] if len(available) == 1 else self.transform(available)

    def _sample_selection(self, variants, anchor_variant=None):
        anchor_variant = anchor_variant or (
            variants[0] if len(variants) == 1 else self.transform(variants)
        )
        sample_cross_variant = (
            self.cross_variant_probability > 0.0
            and self.transform.R.random_sample() < self.cross_variant_probability
        )
        if not sample_cross_variant:
            modalities = self._sample_modalities(
                anchor_variant,
                modality_subsets=self.modality_subsets,
                distinct=True,
            )
            return {
                "c1": (anchor_variant, modalities["c1"]),
                "c2": (anchor_variant, modalities["c2"]),
            }

        other_variants = [
            variant
            for variant in variants
            if variant["index"] != anchor_variant["index"]
        ]
        other_variant = (
            other_variants[0]
            if len(other_variants) == 1
            else self.transform(other_variants)
        )
        c1_modality = self._sample_modality(
            anchor_variant,
            candidates=self.cross_variant_subsets["c1"],
            target_modality="c1",
        )
        c2_modality = self._sample_modality(
            other_variant,
            candidates=self.cross_variant_subsets["c2"],
            target_modality="c2",
        )
        return {
            "c1": (anchor_variant, c1_modality),
            "c2": (other_variant, c2_modality),
        }

    def _load_selection(self, selection):
        c1_variant, c1_modality = selection["c1"]
        c2_variant, c2_modality = selection["c2"]
        same_variant = c1_variant["index"] == c2_variant["index"]
        c1_tensor_keys = list(
            dict.fromkeys(
                [
                    c1_modality,
                    *([c2_modality] if same_variant else []),
                    *self.extra_tensor_keys,
                ]
            )
        )
        c1_sample = self.base_dataset.get_item(
            c1_variant["index"],
            tensor_keys=c1_tensor_keys,
        )
        c2_sample = (
            c1_sample
            if same_variant
            else self.base_dataset.get_item(
                c2_variant["index"],
                tensor_keys=[c2_modality],
            )
        )
        if not same_variant:
            assert c1_sample[c1_modality].shape == c2_sample[c2_modality].shape, (
                "cross_variant sampling requires equal c1/c2 volume shapes"
            )
        result = {
            key: value
            for key, value in c1_sample.items()
            if key not in {c1_modality, c2_modality}
        }
        result.update(
            c1=c1_sample[c1_modality],
            c2=c2_sample[c2_modality],
            modality_c1=c1_modality,
            modality_c2=c2_modality,
            variant_c1=c1_variant["variant"],
            variant_c2=c2_variant["variant"],
        )
        return result

    def __getitem__(self, index):
        if self.static_selections is None:
            selection = self._sample_selection(self.sample_variants[index])
        else:
            selection = self.static_selections[index]
        return self._load_selection(selection)

    def get_variant(self, index, variant_index):
        if self.static_variant_selections is None:
            variant = self.sample_variants[index][variant_index]
            selection = self._sample_selection(
                self.sample_variants[index],
                anchor_variant=variant,
            )
        else:
            selection = self.static_variant_selections[index][variant_index]
        return self._load_selection(selection)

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

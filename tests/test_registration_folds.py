import json

from utils.scripts.create_registration_folds import create_registration_folds


def _pair(sample_id, category):
    return {
        "sample_id": sample_id,
        "category": category,
        "transform_type": "provided",
    }


def test_create_registration_folds_uses_category_strides_and_complements(
    tmp_path,
):
    source_pairs = [
        _pair("a0", "a"),
        _pair("x0", "excluded"),
        _pair("b0", "b"),
        _pair("a1", "a"),
        _pair("b1", "b"),
        _pair("a2", "a"),
        _pair("b2", "b"),
        _pair("a3", "a"),
        _pair("b3", "b"),
        _pair("a4", "a"),
        _pair("b4", "b"),
        _pair("a5", "a"),
        _pair("b5", "b"),
    ]
    categories = {
        "default": {
            "splits": {
                "train": {"n_samples": 2, "samples": [{"id": 0}, {"id": 1}]},
                "val": {"n_samples": 0, "samples": []},
                "test": {"n_samples": 0, "samples": []},
            }
        }
    }
    metadata = {
        "source": {"name": "synthetic"},
        "categories": categories,
        "registration_pairs": {
            "train": source_pairs,
            "val": [],
            "test": [],
        },
    }
    metadata_path = tmp_path / "dataset_metadata.json"
    metadata_path.write_text(json.dumps(metadata))

    output_paths = create_registration_folds(
        metadata_path=metadata_path,
        source_split="train",
        n_folds=3,
        excluded_categories=["excluded"],
    )

    assert output_paths == [
        tmp_path / "dataset_metadata_fold_0.json",
        tmp_path / "dataset_metadata_fold_1.json",
        tmp_path / "dataset_metadata_fold_2.json",
    ]
    expected_validation_ids = [
        ["a0", "b0", "a3", "b3"],
        ["a1", "b1", "a4", "b4"],
        ["a2", "b2", "a5", "b5"],
    ]
    all_validation_ids = []
    eligible_ids = {
        pair["sample_id"]
        for pair in source_pairs
        if pair["category"] != "excluded"
    }
    for fold_index, output_path in enumerate(output_paths):
        fold = json.loads(output_path.read_text())
        validation_ids = [
            pair["sample_id"]
            for pair in fold["registration_pairs"]["val"]
        ]
        test_ids = {
            pair["sample_id"]
            for pair in fold["registration_pairs"]["test"]
        }
        assert validation_ids == expected_validation_ids[fold_index]
        assert set(validation_ids).isdisjoint(test_ids)
        assert set(validation_ids) | test_ids == eligible_ids
        assert fold["registration_pairs"]["train"] == []
        assert fold["categories"] == categories
        assert fold["registration_fold"]["stride"] == {
            "start": fold_index,
            "step": 3,
        }
        assert fold["registration_fold"]["included_category_sizes"] == {
            "a": 6,
            "b": 6,
        }
        assert fold["registration_fold"][
            "validation_sample_ids_by_category"
        ] == {
            "a": [f"a{fold_index}", f"a{fold_index + 3}"],
            "b": [f"b{fold_index}", f"b{fold_index + 3}"],
        }
        all_validation_ids.extend(validation_ids)

    assert set(all_validation_ids) == eligible_ids
    assert len(all_validation_ids) == len(eligible_ids)

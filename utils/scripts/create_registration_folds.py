import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def _source_sha256(metadata_path):
    return hashlib.sha256(metadata_path.read_bytes()).hexdigest()


def create_registration_folds(
    metadata_path,
    source_split,
    n_folds,
    excluded_categories,
    max_folds=None,
):
    """create category-aware strided folds beside registration metadata.

    each generated fold validates on one stride and tests on its complement.
    """
    metadata_path = Path(metadata_path)
    metadata = json.loads(metadata_path.read_text())
    source_pairs = metadata["registration_pairs"][source_split]
    excluded_categories = set(excluded_categories)

    assert n_folds > 1
    if max_folds is None:
        max_folds = n_folds
    assert 0 < max_folds <= n_folds

    assert source_pairs
    assert all("category" in pair for pair in source_pairs)
    assert all("sample_id" in pair for pair in source_pairs)
    sample_ids = [pair["sample_id"] for pair in source_pairs]
    assert len(sample_ids) == len(set(sample_ids))

    pairs_by_category = defaultdict(list)
    for pair in source_pairs:
        pairs_by_category[pair["category"]].append(pair)
    assert excluded_categories <= pairs_by_category.keys()

    included_pairs_by_category = {
        category: pairs
        for category, pairs in sorted(pairs_by_category.items())
        if category not in excluded_categories
    }
    assert included_pairs_by_category
    assert all(
        len(pairs) % n_folds == 0
        for pairs in included_pairs_by_category.values()
    )

    source_position = {
        pair["sample_id"]: index for index, pair in enumerate(source_pairs)
    }
    source_hash = _source_sha256(metadata_path)
    output_paths = []
    for fold_index in range(max_folds):
        validation_pairs_by_category = {
            category: pairs[fold_index::n_folds]
            for category, pairs in included_pairs_by_category.items()
        }
        validation_ids = {
            pair["sample_id"]
            for pairs in validation_pairs_by_category.values()
            for pair in pairs
        }
        eligible_pairs = [
            pair
            for pairs in included_pairs_by_category.values()
            for pair in pairs
        ]
        validation_pairs = sorted(
            (
                pair
                for pairs in validation_pairs_by_category.values()
                for pair in pairs
            ),
            key=lambda pair: source_position[pair["sample_id"]],
        )
        test_pairs = sorted(
            (
                pair
                for pair in eligible_pairs
                if pair["sample_id"] not in validation_ids
            ),
            key=lambda pair: source_position[pair["sample_id"]],
        )

        fold_metadata = copy.deepcopy(metadata)
        fold_metadata["registration_pairs"] = {
            "train": [],
            "val": validation_pairs,
            "test": test_pairs,
        }
        fold_metadata["registration_fold"] = {
            "index": fold_index,
            "n_folds": n_folds,
            "n_generated_folds": max_folds,
            "method": "category_aware_stride",
            "source_file": metadata_path.name,
            "source_sha256": source_hash,
            "source_split": source_split,
            "ordering": f"registration_pairs.{source_split} source order",
            "stride": {
                "start": fold_index,
                "step": n_folds,
            },
            "excluded_categories": sorted(excluded_categories),
            "included_category_sizes": {
                category: len(pairs)
                for category, pairs in included_pairs_by_category.items()
            },
            "validation_sample_ids_by_category": {
                category: [pair["sample_id"] for pair in pairs]
                for category, pairs in validation_pairs_by_category.items()
            },
            "test_sample_ids": [pair["sample_id"] for pair in test_pairs],
        }
        output_path = metadata_path.with_name(
            f"{metadata_path.stem}_fold_{fold_index}{metadata_path.suffix}"
        )
        output_path.write_text(json.dumps(fold_metadata, indent=4) + "\n")
        output_paths.append(output_path)

    return output_paths


def main():
    parser = argparse.ArgumentParser(
        description="create category-aware registration folds beside metadata"
    )
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--source-split", required=True)
    parser.add_argument("--n-folds", type=int, required=True)
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="write only the first N folds while retaining the n-fold stride",
    )
    parser.add_argument(
        "--exclude-category",
        action="append",
        default=[],
        dest="excluded_categories",
    )
    args = parser.parse_args()

    output_paths = create_registration_folds(
        metadata_path=args.metadata,
        source_split=args.source_split,
        n_folds=args.n_folds,
        excluded_categories=args.excluded_categories,
        max_folds=args.max_folds,
    )
    print(f"Wrote {len(output_paths)} folds beside {args.metadata}")
    for output_path in output_paths:
        print(f"- {output_path}")


if __name__ == "__main__":
    main()

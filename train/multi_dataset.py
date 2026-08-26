from collections.abc import Iterable, Iterator, Mapping


def _batch_counts(dataset_batches_per_step):
    counts = dict(dataset_batches_per_step)
    assert all(type(dataset_name) is str for dataset_name in counts), (
        "dataset names must be strings"
    )
    assert all(type(batch_count) is int for batch_count in counts.values()), (
        "dataset batch counts must be integers"
    )
    return counts


def accumulation_batches(dataset_batches_per_step):
    """count dataset-pure microbatches in one optimizer step."""
    counts = _batch_counts(dataset_batches_per_step)
    assert counts, "dataset_batches_per_step must not be empty"
    assert all(batch_count >= 0 for batch_count in counts.values()), (
        "dataset batch counts must be non-negative"
    )
    total = sum(counts.values())
    assert total > 0, "at least one dataset batch count must be positive"
    return total


class MultiDatasetTrainLoader(Iterable):
    """interleave separate loaders in fixed optimizer-step groups.

    each yielded microbatch belongs to exactly one dataset. the fixed schedule
    aligns with Lightning's gradient-accumulation boundary.
    """

    def __init__(self, loaders: Mapping, dataset_batches_per_step: Mapping):
        counts = _batch_counts(dataset_batches_per_step)
        accumulation_batches(counts)
        active_counts = {
            dataset_name: batch_count
            for dataset_name, batch_count in counts.items()
            if batch_count > 0
        }
        assert set(loaders) == set(active_counts), (
            "loaders must match datasets with positive batch counts"
        )

        self.loaders = dict(loaders)
        self.schedule = tuple(
            dataset_name
            for dataset_name, batch_count in active_counts.items()
            for _ in range(batch_count)
        )
        self.next_schedule_index = 0
        self.consumed_datasets = set()
        self.epoch_complete = False
        self.state_loaded = False

    def __iter__(self):
        if not self.state_loaded:
            self._reset_iteration_state()
        self.state_loaded = False
        return _MultiDatasetTrainIterator(self)

    def state_dict(self):
        return {
            "loaders": {
                dataset_name: loader.state_dict()
                for dataset_name, loader in self.loaders.items()
            },
            "next_schedule_index": self.next_schedule_index,
            "consumed_datasets": sorted(self.consumed_datasets),
            "epoch_complete": self.epoch_complete,
        }

    def load_state_dict(self, state_dict):
        assert set(state_dict) == {
            "loaders",
            "next_schedule_index",
            "consumed_datasets",
            "epoch_complete",
        }
        assert set(state_dict["loaders"]) == set(self.loaders)
        for dataset_name, loader in self.loaders.items():
            loader.load_state_dict(state_dict["loaders"][dataset_name])

        self.next_schedule_index = int(state_dict["next_schedule_index"])
        self.consumed_datasets = set(state_dict["consumed_datasets"])
        self.epoch_complete = bool(state_dict["epoch_complete"])
        assert 0 <= self.next_schedule_index < len(self.schedule)
        assert self.consumed_datasets <= set(self.loaders)
        self.state_loaded = True

    def _reset_iteration_state(self):
        self.next_schedule_index = 0
        self.consumed_datasets = set()
        self.epoch_complete = False


class _MultiDatasetTrainIterator(Iterator):
    def __init__(self, loader):
        self.loader = loader
        self.iterators = {
            dataset_name: iter(dataset_loader)
            for dataset_name, dataset_loader in loader.loaders.items()
        }

    def __iter__(self):
        return self

    def __next__(self):
        if self.loader.epoch_complete:
            self.loader._reset_iteration_state()
            raise StopIteration

        dataset_name = self.loader.schedule[self.loader.next_schedule_index]
        try:
            batch = next(self.iterators[dataset_name])
        except StopIteration:
            self.loader.consumed_datasets.add(dataset_name)
            self.iterators[dataset_name] = iter(self.loader.loaders[dataset_name])
            try:
                batch = next(self.iterators[dataset_name])
            except StopIteration as error:
                raise RuntimeError(
                    f"training dataset {dataset_name} produced no microbatches"
                ) from error

        self.loader.next_schedule_index += 1
        if self.loader.next_schedule_index == len(self.loader.schedule):
            self.loader.next_schedule_index = 0
            self.loader.epoch_complete = (
                self.loader.consumed_datasets == set(self.loader.loaders)
            )

        assert type(batch) is dict, "training loaders must yield dictionaries"
        assert "dataset_name" not in batch
        batch["dataset_name"] = dataset_name
        return batch

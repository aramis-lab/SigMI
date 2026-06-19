import argparse
import time

import numpy as np


PATCH_SIZE = (32, 32, 32)


def axis_offsets(spatial_shape, patch_size):
    offsets = []
    for axis_size, patch_axis_size in zip(spatial_shape, patch_size):
        if axis_size <= patch_axis_size:
            offsets.append([0])
            continue
        max_offset = min(patch_axis_size - 1, axis_size - patch_axis_size)
        offsets.append(list(range(max_offset + 1)))
    return offsets


def grid_shape(spatial_shape, patch_size, offset):
    return tuple(
        max(1, 1 + (axis_size - patch_axis_size - axis_offset) // patch_axis_size)
        for axis_size, patch_axis_size, axis_offset in zip(
            spatial_shape, patch_size, offset
        )
    )


def current_offset(rng, spatial_shape, patch_size, count):
    feasible = []
    offsets = axis_offsets(spatial_shape, patch_size)
    for z in offsets[0]:
        for y in offsets[1]:
            for x in offsets[2]:
                offset = (z, y, x)
                shape = grid_shape(spatial_shape, patch_size, offset)
                if np.prod(shape) >= count:
                    feasible.append((offset, shape))
    idx = rng.randint(len(feasible))
    return feasible[idx]


def memoized_current_offset(cache, rng, spatial_shape, patch_size, count):
    key = (spatial_shape, patch_size, count)
    if key not in cache:
        feasible = []
        offsets = axis_offsets(spatial_shape, patch_size)
        for z in offsets[0]:
            for y in offsets[1]:
                for x in offsets[2]:
                    offset = (z, y, x)
                    shape = grid_shape(spatial_shape, patch_size, offset)
                    if np.prod(shape) >= count:
                        feasible.append((offset, shape))
        cache[key] = feasible
    feasible = cache[key]
    idx = rng.randint(len(feasible))
    return feasible[idx]


def axis_offset_buckets(axis_size, patch_axis_size):
    if axis_size <= patch_axis_size:
        return [(1, 0, 1)]

    max_offset = min(patch_axis_size - 1, axis_size - patch_axis_size)
    remainder = (axis_size - patch_axis_size) % patch_axis_size
    high_grid_size = 1 + (axis_size - patch_axis_size) // patch_axis_size
    split = min(remainder, max_offset) + 1

    buckets = [(high_grid_size, 0, split)]
    if split <= max_offset:
        buckets.append((high_grid_size - 1, split, max_offset + 1))
    return buckets


def grouped_offset(rng, spatial_shape, patch_size, count):
    axis_buckets = [
        axis_offset_buckets(axis_size, patch_axis_size)
        for axis_size, patch_axis_size in zip(spatial_shape, patch_size)
    ]
    feasible = []
    weights = []
    for z in axis_buckets[0]:
        for y in axis_buckets[1]:
            for x in axis_buckets[2]:
                shape = (z[0], y[0], x[0])
                if np.prod(shape) >= count:
                    feasible.append((z, y, x, shape))
                    weights.append((z[2] - z[1]) * (y[2] - y[1]) * (x[2] - x[1]))

    weights = np.asarray(weights, dtype=np.int64)
    choice = int(np.searchsorted(np.cumsum(weights), rng.randint(int(weights.sum()))))
    z, y, x, shape = feasible[choice]
    offset = (
        int(rng.randint(z[1], z[2])),
        int(rng.randint(y[1], y[2])),
        int(rng.randint(x[1], x[2])),
    )
    return offset, shape


def all_grid_indices(rng, grid_shape_, count):
    grid_indices = list(
        np.ndindex(int(grid_shape_[0]), int(grid_shape_[1]), int(grid_shape_[2]))
    )
    chosen_positions = rng.choice(len(grid_indices), size=count, replace=False)
    return [grid_indices[int(pos)] for pos in chosen_positions]


def flat_grid_indices(rng, grid_shape_, count):
    total = int(np.prod(grid_shape_))
    chosen = set()
    while len(chosen) < count:
        chosen.add(int(rng.randint(total)))
    axis_1 = int(grid_shape_[1])
    axis_2 = int(grid_shape_[2])
    indices = []
    for flat_idx in chosen:
        z = flat_idx // (axis_1 * axis_2)
        rem = flat_idx % (axis_1 * axis_2)
        indices.append((z, rem // axis_2, rem % axis_2))
    return indices


def sample_current(rng, spatial_shape, count):
    _, shape = current_offset(rng, spatial_shape, PATCH_SIZE, count)
    return all_grid_indices(rng, shape, count)


def sample_memoized(cache, rng, spatial_shape, count):
    _, shape = memoized_current_offset(cache, rng, spatial_shape, PATCH_SIZE, count)
    return all_grid_indices(rng, shape, count)


def sample_grouped(rng, spatial_shape, count):
    _, shape = grouped_offset(rng, spatial_shape, PATCH_SIZE, count)
    return all_grid_indices(rng, shape, count)


def sample_grouped_fast(rng, spatial_shape, count):
    _, shape = grouped_offset(rng, spatial_shape, PATCH_SIZE, count)
    return flat_grid_indices(rng, shape, count)


def time_sampler(name, shapes, count, repeats):
    rng = np.random.RandomState(0)
    cache = {}
    start = time.perf_counter()
    for _ in range(repeats):
        for shape in shapes:
            if name == "current":
                sample_current(rng, shape, count)
            elif name == "memoized":
                sample_memoized(cache, rng, shape, count)
            elif name == "grouped":
                sample_grouped(rng, shape, count)
            elif name == "grouped_fast":
                sample_grouped_fast(rng, shape, count)
            else:
                raise ValueError(f"unknown sampler {name}")
    elapsed = time.perf_counter() - start
    return 1000.0 * elapsed / (repeats * len(shapes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-shapes", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()

    rng = np.random.RandomState(123)
    shapes = [
        tuple(int(v) for v in rng.randint(80, 360, size=3))
        for _ in range(args.n_shapes)
    ]

    print(f"patch_size={PATCH_SIZE} count={args.count}")
    print(f"shapes={shapes}")
    for name in ["current", "memoized", "grouped", "grouped_fast"]:
        ms = time_sampler(name, shapes, args.count, args.repeats)
        print(f"{name:13s} {ms:8.4f} ms/sample")


if __name__ == "__main__":
    main()

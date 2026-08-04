import argparse
from pathlib import Path

from eval.registration.upstream_parity.common import checked_out_commit


LOCOR_COMMIT = "d1b67058ba5e54d09283bb31b9d12d058881188f"
CONVEX_ADAM_COMMIT = "b229e52e44b114e2040a503334c92269750c16b2"
ANATOMIX_COMMIT = "a29b8a8e17b8667554014cf6003520587ef4af6f"
PROJECT_ROOT = Path(__file__).parents[3]


def _identical_files(upstream_directory, project_directory, names=None):
    project_files = (
        sorted(project_directory.glob("*.py"))
        if names is None
        else [project_directory / name for name in names]
    )
    assert project_files
    rows = []
    for project_path in project_files:
        upstream_path = upstream_directory / project_path.name
        assert upstream_path.is_file(), f"missing upstream source {upstream_path}"
        identical = project_path.read_bytes() == upstream_path.read_bytes()
        rows.append((project_path.name, identical))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--locor-root",
        type=Path,
        default=Path(__file__).parent / ".upstream" / "locor",
    )
    parser.add_argument(
        "--convex-adam-root",
        type=Path,
        default=Path(__file__).parent / ".upstream" / "convexAdam",
    )
    parser.add_argument(
        "--anatomix-root",
        type=Path,
        default=Path(__file__).parent / ".upstream" / "anatomix",
    )
    args = parser.parse_args()

    checked_out_commit(args.locor_root, LOCOR_COMMIT)
    checked_out_commit(args.convex_adam_root, CONVEX_ADAM_COMMIT)
    checked_out_commit(args.anatomix_root, ANATOMIX_COMMIT)
    rows = []
    rows.extend(
        (f"LoCoR/{name}", identical)
        for name, identical in _identical_files(
            args.locor_root / "src" / "locor",
            PROJECT_ROOT / "eval" / "registration" / "locor_upstream",
        )
    )
    rows.extend(
        (f"ConvexAdam/{name}", identical)
        for name, identical in _identical_files(
            args.convex_adam_root / "src" / "convexAdam",
            PROJECT_ROOT / "eval" / "registration" / "convex_adam_upstream",
            names=["convex_adam_utils.py"],
        )
    )
    rows.extend(
        (f"Anatomix/{name}", identical)
        for name, identical in _identical_files(
            args.anatomix_root / "anatomix" / "model",
            PROJECT_ROOT / "eval" / "registration" / "anatomix_upstream",
            names=["network.py"],
        )
    )
    for name, identical in rows:
        print(f"{'PASS' if identical else 'FAIL'} {name}")
    assert all(identical for _, identical in rows), "an upstream snapshot differs"


if __name__ == "__main__":
    main()

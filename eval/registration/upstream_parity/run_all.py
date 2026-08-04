import argparse
from pathlib import Path
import subprocess
import sys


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
    parity_root = Path(__file__).parent
    commands = (
        [
            sys.executable,
            "-m",
            "eval.registration.upstream_parity.source_snapshots",
            "--locor-root",
            str(args.locor_root),
            "--convex-adam-root",
            str(args.convex_adam_root),
            "--anatomix-root",
            str(args.anatomix_root),
        ],
        [
            sys.executable,
            "-m",
            "eval.registration.upstream_parity.convex_adam",
            "--upstream-root",
            str(args.convex_adam_root),
        ],
        [
            sys.executable,
            "-m",
            "eval.registration.upstream_parity.locor",
            "--upstream-root",
            str(args.locor_root),
        ],
        [
            sys.executable,
            "-m",
            "eval.registration.upstream_parity.anatomix",
            "--upstream-root",
            str(args.anatomix_root),
        ],
    )
    for command in commands:
        print(f"running {' '.join(command)}")
        subprocess.run(command, check=True, cwd=parity_root.parents[2])


if __name__ == "__main__":
    main()

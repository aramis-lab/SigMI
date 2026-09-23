"""losslessly migrate old integration files; verify every record before unlinking.

This is an explicit one-time conversion, not a second runtime storage format.
Run with python -m pmi_estimation_bmi.consolidate RUN_DIRECTORY.
"""

import argparse
import hashlib
import json
from pathlib import Path

from pmi_estimation_bmi.integration_store import read_integrations, write_integrations


def consolidate_fit(directory):
    legacy = directory / 'integration'
    files = sorted(legacy.glob('*.json'))
    table_path = directory / 'integration.json'
    table = read_integrations(table_path)
    for path in files:
        row = json.loads(path.read_text())
        if path.stem in table:
            assert table[path.stem] == row, f'Conflicting record: {path}'
        table[path.stem] = row
    if not files:
        return 0
    write_integrations(table_path, table)
    verified = read_integrations(table_path)
    for path in files:
        assert verified[path.stem] == json.loads(path.read_text()), f'Round-trip mismatch: {path}'
    # Atomic table is durable before any original is removed. Interrupted migration
    # can be repeated: matching duplicates are verified above, never overwritten.
    for path in files:
        path.unlink()
    # A quota failure can leave an uncommitted *.tmp; retain it as evidence.
    if not list(legacy.iterdir()):
        legacy.rmdir()
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    root = args.run_directory.resolve()
    directories = sorted(root.glob('*/seed_*/batch_*/*/integration'))
    # A study root is explicit: no recursive search outside the named study.
    receipt = []
    for legacy in directories:
        count = consolidate_fit(legacy.parent)
        if count:
            table = legacy.parent / 'integration.json'
            receipt.append(dict(fit=str(legacy.parent.relative_to(root)), records=count,
                sha256=hashlib.sha256(table.read_bytes()).hexdigest()))
    if receipt:
        path = root / 'integration_migration.json'
        previous = json.loads(path.read_text()) if path.exists() else []
        write_integrations_receipt = previous + receipt
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(write_integrations_receipt, indent=2) + '\n')
        temporary.replace(path)
    print(f'Consolidated {sum(row["records"] for row in receipt)} records across {len(receipt)} fits.', flush=True)


if __name__ == '__main__':
    main()

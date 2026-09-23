"""one atomically replaced integration table per fit, including partial sweeps."""

import json


def read_integrations(path):
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())
    assert all(key == integration_key(row['n_points'], row['evaluation_seed'])
               for key, row in rows.items())
    return rows


def integration_key(n, seed):
    return f'n{n}_seed{seed}'


def write_integrations(path, rows):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

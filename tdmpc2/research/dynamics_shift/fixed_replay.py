"""Read one trusted shifted adaptation trajectory set as a fixed optimizer bank."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_fixed_replay(run: Path, *, parameter: str, severity: float,
                      adaptation_seed: int, expected_nominal_sha256: str):
    import numpy as np
    import torch

    run = run.resolve(strict=True)
    manifest = json.loads((run/'manifest.json').read_text())
    completion = json.loads((run/'completion.json').read_text())
    identity = manifest['identity']
    if (completion.get('status') != 'PASS' or
            manifest.get('checkpoint_sha256') != expected_nominal_sha256 or
            identity.get('parameter') != parameter or
            float(identity.get('severity')) != severity or
            identity.get('adaptation_seed') != adaptation_seed or
            identity.get('schedule') != 'fixed'):
        raise ValueError('Fixed replay source identity or completion mismatch')
    files = sorted(run.glob('online-*.npz'))
    if not files or len(files) != manifest['configuration']['episodes_per_stream']:
        raise ValueError('Fixed replay source episode count mismatch')
    records = []
    sources = []
    for episode, path in enumerate(files):
        with np.load(path, allow_pickle=False) as data:
            observations = data['observations']
            actions = data['actions']
            if (observations.ndim != 2 or actions.ndim != 2 or
                    len(observations) != len(actions) + 1 or
                    not np.isfinite(observations).all() or not np.isfinite(actions).all()):
                raise ValueError(f'Invalid fixed replay trajectory: {path}')
            for step, action in enumerate(actions):
                records.append(tuple(torch.as_tensor(value, dtype=torch.float32).clone()
                                     for value in (observations[step], action,
                                                   observations[step+1])))
            sources.append(dict(file=str(path), sha256=file_sha256(path),
                                episode=episode, transitions=len(actions)))
    if len(records) != completion['metrics']['adaptation_transitions']:
        raise ValueError('Fixed replay transition count differs from completion')
    return records, sources

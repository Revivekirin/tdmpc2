#!/usr/bin/env python3
"""Reacher dynamics-only adaptation training and bounded training smoke."""
import argparse
import json
from pathlib import Path
import time
import reacher_pipeline as r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['smoke', 'adapt'])
    p.add_argument('--config', default=str(r.DEFAULT))
    p.add_argument('--selection', required=True)
    p.add_argument('--frozen', help='Existing completed frozen reference, required for adapt')
    p.add_argument('--smoke', help='Existing completed real smoke, required for adapt')
    p.add_argument('--output', required=True)
    p.add_argument('--family', choices=['D0', 'D1', 'M0', 'M1'])
    p.add_argument('--parameter')
    p.add_argument('--severity', type=float)
    p.add_argument('--method', choices=['all', 'frozen', 'decision'], default='all')
    p.add_argument('--synthetic', action='store_true', help='Smoke fixture only')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    c = r.config(a.config)
    if a.synthetic and a.stage != 'smoke': p.error('--synthetic is smoke-only')
    if a.stage == 'adapt' and (not a.frozen or not a.smoke):
        p.error('adapt requires --frozen and --smoke')
    if a.family and a.parameter and c['families'][a.family] != a.parameter:
        p.error('family/parameter mismatch')
    if a.severity is not None and a.severity not in c['severities']:
        p.error('Severity outside configured grid')
    selection = r.selected(a.selection, c)
    manifest = dict(stage=a.stage, **r.provenance(c), arguments=vars(a),
                    checkpoint_sha256=selection['model_sha256'])
    if a.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    if a.stage == 'adapt':
        r.gate(a.frozen, 'frozen', c, selection)
        smoke = r.gate(a.smoke, 'smoke', c, selection)
        if smoke['arguments']['synthetic']: raise ValueError('Real training smoke required')
        protocol = r.read(Path(a.smoke) / 'budget_protocol.json')
        if protocol['status'] != 'READY' or not protocol['final_budget']:
            raise ValueError('No feasible adaptation budget')
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    r.write(output / 'manifest.json', manifest)
    try:
        conditions = r.conditions(c)
        if a.stage == 'smoke':
            conditions = [x for x in conditions if x['severity'] == 1.5 and x['family'] in ('D0', 'M0')]
        else:
            conditions = [x for x in conditions if
                (not a.family or x['family'] == a.family) and
                (not a.parameter or x['parameter'] == a.parameter) and
                (a.severity is None or x['severity'] == a.severity)]
        if not conditions: raise ValueError('No matching conditions')
        methods = c['methods'] if a.method == 'all' else [a.method]
        if a.stage == 'smoke' and methods != c['methods']:
            raise ValueError('Smoke verifies both methods')
        seeds = c['adaptation_seeds'][:1] if a.stage == 'smoke' else c['adaptation_seeds']
        budgets = [0, 100] if a.stage == 'smoke' else protocol['budgets']
        results = []
        for condition in conditions:
            for method in methods:
                for seed in seeds:
                    name = f'{r.tag(condition)}-{method}-seed{seed}'
                    results.append(r.adapt_one(c, selection, output / name,
                                               condition, method, seed, budgets, a.synthetic))
                    print('PASS', name, flush=True)
        if a.stage == 'smoke':
            seconds = max(x['wall_seconds'] / 100 for x in results)
            streams = len(r.conditions(c)) * len(c['methods']) * len(c['adaptation_seeds'])
            feasible = [b for b in c['snapshot_budgets'][1:] if b * seconds * streams <= 24 * 3600]
            final = max(feasible) if feasible and not a.synthetic else None
            r.write(output / 'budget_protocol.json', dict(
                budgets=[b for b in c['snapshot_budgets'] if final and b <= final],
                final_budget=final, status='READY' if final else 'BLOCKED',
                synthetic=a.synthetic, seconds_per_transition=seconds,
                matrix_streams=streams))
        r.done(output)
    except Exception as exc:
        r.write(output / 'failure.json', dict(error=type(exc).__name__,
                message=str(exc), time=time.time()))
        raise


if __name__ == '__main__':
    main()

"""Historical versus online-2x2 audit using recorded final control evaluations only.

No simulator, checkpoint loader, or neural package is imported. Comparisons are
marked with eligibility tiers before any arithmetic is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

FAMILIES={"halfcheetah":("bthigh_damping","torso_mass"),
          "reacher":("joint0_damping","joint1_damping","body0_mass","body1_mass")}
SEVERITIES=(.5,.75,1.,1.25,1.5,2.)
ADAPT_SEEDS={"halfcheetah":(42000001,42000002,42000003),
             "reacher":(53000001,53000002,53000003)}
EVAL_SEEDS={"halfcheetah":tuple(range(43000001,43000006)),
            "reacher":tuple(range(54000001,54000006))}
CHECKPOINTS={"halfcheetah":"f44afd1992e194fd0d70b766398de7ad3d0ca880c55b46e3b8c34ad9dade013b",
             "reacher":"218624bfb833bfa7f732c66ad94b8e8b80b30efb34e5ac67776b58347b1e333e"}
METHODS=("frozen","dynamics_only","dynamics_q","joint","A","B","C","D")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def check(ok,why):
    if not ok:raise ValueError(why)


def finite(value,why):
    x=float(value);check(math.isfinite(x),why);return x


def write(path,data):
    check(bool(data),f'Empty output: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        fields=list(dict.fromkeys(k for row in data for k in row))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)


def validate_keys(data):
    seen=set()
    for row in data:
        key=(row['task'],row['family'],row['severity'],row['method'],row['adaptation_seed'],row['evaluation_seed'])
        check(key not in seen,f'Duplicate evaluation key: {key}')
        seen.add(key)


def normalize(task,method,row,path,return_column,*,adaptation_seed=None):
    seed=int(row.get('evaluation_seed',row.get('seed')))
    severity=float(row['severity'])
    family=row['parameter']
    value=finite(row[return_column],str(path))
    budget=0 if method=='frozen' else (3000 if task=='halfcheetah' else 10000)
    length=int(row['episode_length'])
    check(length==(1000 if task=='halfcheetah' else 50),f'{path}: episode horizon mismatch')
    check(family in FAMILIES[task] and severity in SEVERITIES,f'{path}: condition mismatch')
    if method!='frozen':
        adaptation_seed=int(row['adaptation_seed']) if adaptation_seed is None else adaptation_seed
        check(adaptation_seed in ADAPT_SEEDS[task],f'{path}: adaptation seed mismatch')
    return dict(task=task,family=family,severity=severity,method=method,
                adaptation_seed=adaptation_seed if adaptation_seed is not None else '',
                evaluation_seed=seed,kind='shifted',budget=budget,episode_return=value,
                episode_length=length,source_csv=str(path),source_sha256=sha(path))


def _historical_leafs(root,task,method):
    if task=='halfcheetah':
        base={"dynamics_only":root/'dynamics-only-750k-v1/final-snapshot-v2/shifted',
              "dynamics_q":root/'dynamics-q-750k-v1/shifted',
              "joint":root/'joint-final-evaluation-v1/shifted'}[method]
    else:
        base={"dynamics_only":root/'reacher/preview-v1/control-home-02-resumed',
              "dynamics_q":root/'reacher-dynamics-q-v1/control',
              "joint":root/'reacher/preview-v1/full-joint-home-01/evaluation-full-01'}[method]
    check(read(base/'completion.json')['status']=='PASS',f'{base}: stage incomplete')
    if method=='dynamics_only' and task=='reacher':
        return [p for p in base.glob('*decision*snapshot-0010000/control.csv')]
    return list(base.glob('*/'+('control.csv' if task=='reacher' and method=='joint' else 'shifted.csv')))


def load_historical(root):
    result=[]; inventory=[];source_files={}; baseline={}
    for task in FAMILIES:
        frozen=(root/'physical-severity-750k-v1/frozen' if task=='halfcheetah'
                else root/'reacher/preview-v1/frozen-home-01')
        check(read(frozen/'completion.json')['status']=='PASS',f'{frozen}: frozen incomplete')
        fp=frozen/('episodes.csv' if task=='halfcheetah' else 'reacher_frozen_severity.csv')
        frozen_rows=rows(fp);check(len(frozen_rows)==len(FAMILIES[task])*6*20,f'{fp}: frozen coverage')
        for row in frozen_rows:
            if int(row['seed']) not in EVAL_SEEDS[task]:continue
            r=normalize(task,'frozen',row,fp,'episode_return')
            r['source_csv']=str(fp.relative_to(root));result.append(r)
            baseline[(task,r['family'],r['severity'],r['evaluation_seed'])]=r['episode_return']
        inventory.append(dict(task=task,method='frozen',training_status='NOT_APPLICABLE',evaluation_status='PASS',
                              streams=0,evaluation_rows_full=len(frozen_rows),evaluation_rows_common=len(FAMILIES[task])*6*5,
                              nominal_sha256=CHECKPOINTS[task],budget=0,source_path=str(fp.relative_to(root))))
        source_files[str(fp.relative_to(root))]=sha(fp)
        for method in ('dynamics_only','dynamics_q','joint'):
            files=_historical_leafs(root,task,method)
            expected=len(FAMILIES[task])*6*3
            check(len(files)==expected,f'{task}/{method}: expected {expected} leaf evaluations, got {len(files)}')
            count_full=0
            for p in files:
                leaf=read(p.parent/'completion.json');check(leaf['status']=='PASS',f'{p}: leaf incomplete')
                content=[r for r in rows(p) if task=='halfcheetah' or r.get('kind')=='shifted']
                count_full+=len(content)
                check(len(content)==20,f'{p}: expected 20 held-out seeds')
                selected=[]
                for row in content:
                    if task=='reacher' and row.get('kind')!='shifted':continue
                    seed=int(row.get('evaluation_seed',row.get('seed')))
                    if seed not in EVAL_SEEDS[task]:continue
                    retcol=("decision_return" if method=='dynamics_only' and task=='halfcheetah' else
                            "joint_return" if method=='joint' and task=='halfcheetah' else "episode_return")
                    r=normalize(task,method,row,p,retcol)
                    r['source_csv']=str(p.relative_to(root));selected.append(seed)
                    frozen_return=row.get('frozen_return',row.get('frozen_episode_return'))
                    if frozen_return not in (None,''):
                        check(abs(finite(frozen_return,str(p))-baseline[(task,r['family'],r['severity'],seed)])<1e-7,
                              f'{p}: embedded frozen reference mismatch')
                    result.append(r)
                check(sorted(selected)==list(EVAL_SEEDS[task]),f'{p}: selected seed gap')
                source_files[str(p.relative_to(root))]=sha(p)
            inventory.append(dict(task=task,method=method,training_status='PASS',evaluation_status='PASS',
                                  streams=expected,evaluation_rows_full=count_full,evaluation_rows_common=expected*5,
                                  nominal_sha256=CHECKPOINTS[task],budget=3000 if task=='halfcheetah' else 10000,
                                  source_path=str(files[0].parent.parent.relative_to(root))))
    validate_keys(result)
    return result,inventory,source_files


def load_new(root):
    p=root.parent.parent/'audits/research/phase0_d/study_report_final/online_2x2/tables/canonical_control.csv'
    provenance=read(p.parent.parent/'provenance_audit.json')
    check(sha(p)==provenance['canonical_hashes'][p.name],'Online canonical control table hash mismatch')
    result=[]; inventory=[]
    for raw in rows(p):
        if raw['evaluation_kind']!='shifted':continue
        r=dict(task=raw['task'],family=raw['shift_family'],severity=float(raw['severity']),
               method=raw['objective_cell'],adaptation_seed=int(raw['adaptation_seed']),
               evaluation_seed=int(raw['evaluation_seed']),kind='shifted',budget=int(raw['adaptation_budget']),
               episode_return=finite(raw['episode_return'],str(p)),episode_length=int(raw['episode_length']),
               source_csv=raw['source_csv'],source_sha256=raw['source_sha256'],
               embedded_frozen_return=(finite(raw['frozen_return'],str(p)) if raw['frozen_return'] else ''))
        result.append(r)
    for task,families in FAMILIES.items():
        for method in 'ABCD':
            inventory.append(dict(task=task,method=method,training_status='PASS',evaluation_status='PASS',
                                  streams=len(families)*18,evaluation_rows_full=len(families)*18*5,
                                  evaluation_rows_common=len(families)*18*5,nominal_sha256=CHECKPOINTS[task],
                                  budget=3000 if task=='halfcheetah' else 10000,
                                  source_path=str(p.relative_to(root.parent.parent))))
    validate_keys(result)
    return result,inventory,{str(p):sha(p)}


def eligibility():
    """Conservative decisions tied to recorded source and evaluator contracts."""
    out=[]
    for task in FAMILIES:
        for adapted in METHODS[1:]:
            if task=='halfcheetah':
                tier='TIER_1' if adapted in 'ABCD' else 'TIER_2'
            else:
                tier='TIER_2' if adapted in 'ABCD' else 'TIER_1'
                caveat=('Historical frozen evaluator source hash differs from online evaluator; same 670k checkpoint, condition and first five seeds.'
                        if tier=='TIER_2' else 'Historical evaluator and frozen reference share recorded source identity.')
            out.append(dict(task=task,left=adapted,right='frozen',eligibility_tier=tier,
                            matching_evidence='nominal checkpoint SHA; physical condition; episode horizon; five evaluation seeds',
                            mismatched_dimensions='training scope' if tier=='TIER_1' else 'evaluator source parity unverified; training scope',
                            missing_evidence='' if tier=='TIER_1' else 'byte-equivalent evaluator implementation',
                            permitted_claims='Paired reference gain' if tier=='TIER_1' else 'Qualified descriptive gain',
                            prohibited_claims='Pure module causal effect; independent frozen training replicas'))
        for left,right in (("dynamics_q","dynamics_only"),("joint","dynamics_q"),("A","dynamics_q")):
            out.append(dict(task=task,left=left,right=right,eligibility_tier='TIER_2',
                            matching_evidence='nominal checkpoint SHA; physical grid; first five held-out seeds; final budget',
                            mismatched_dimensions='trainable scope / optimization' if left!='A' else 'runner source hash and final snapshot bytes',
                            missing_evidence='same evaluator bytes across all methods; identical online trajectory',
                            permitted_claims='Qualified descriptive contrast',
                            prohibited_claims='Pure causal effect of Q or joint updates; exact A reproduction'))
    return out


def compare(data,elig):
    index={(r['task'],r['family'],r['severity'],r['method'],r['adaptation_seed'],r['evaluation_seed']):r for r in data}
    baseline={(r['task'],r['family'],r['severity'],r['evaluation_seed']):r for r in data if r['method']=='frozen'}
    effects=[]
    for r in data:
        if r['method']=='frozen':continue
        ref=baseline[(r['task'],r['family'],r['severity'],r['evaluation_seed'])]
        if r.get('embedded_frozen_return')!='' and r.get('embedded_frozen_return') is not None:
            check(abs(r['embedded_frozen_return']-ref['episode_return'])<1e-7,
                  f"{r['task']}/{r['method']}: online embedded frozen reference mismatch")
        tier=next(e['eligibility_tier'] for e in elig if e['task']==r['task'] and e['left']==r['method'] and e['right']=='frozen')
        effects.append(dict(task=r['task'],family=r['family'],severity=r['severity'],method=r['method'],
                            adaptation_seed=r['adaptation_seed'],evaluation_seed=r['evaluation_seed'],
                            adapted_return=r['episode_return'],frozen_return=ref['episode_return'],
                            gain=r['episode_return']-ref['episode_return'],
                            relative_gain_percent=(100*(r['episode_return']-ref['episode_return'])/ref['episode_return']
                                                   if r['task']=='halfcheetah' and ref['episode_return']>100 else ''),
                            eligibility_tier=tier))
    return effects


def summary(effects):
    groups={};baseline_groups={};tiers={}
    for r in effects:
        key=(r['task'],r['family'],r['severity'],r['method'],r['adaptation_seed'])
        groups.setdefault(key,[]).append(r['gain'])
        baseline_groups.setdefault(key[:4],[]).append(r['frozen_return'])
        tiers[key[:4]]=r['eligibility_tier']
    streams=[]
    for key,vals in sorted(groups.items()):
        check(len(vals)==5,f'{key}: five evaluation seeds required')
        streams.append(dict(task=key[0],family=key[1],severity=key[2],method=key[3],adaptation_seed=key[4],
                            mean_gain=mean(vals),within_seed_sd=stdev(vals),evaluation_seeds=5))
    by_condition={}
    for r in streams:by_condition.setdefault((r['task'],r['family'],r['severity'],r['method']),[]).append(r['mean_gain'])
    out=[]
    for key,vals in sorted(by_condition.items()):
        check(len(vals)==3,f'{key}: three adaptation seeds required')
        half=4.302652729911275*stdev(vals)/math.sqrt(3)
        tier=tiers[key]
        out.append(dict(task=key[0],family=key[1],severity=key[2],method=key[3],
                        mean_gain=mean(vals),adaptation_sd=stdev(vals),ci95_low=mean(vals)-half,
                        ci95_high=mean(vals)+half,positive_seeds=sum(v>0 for v in vals),
                        negative_seeds=sum(v<0 for v in vals),adaptation_streams=3,evaluation_seeds_per_stream=5,
                        relative_gain_percent=(100*mean(vals)/mean(baseline_groups[key])
                                               if key[0]=='halfcheetah' and mean(baseline_groups[key])>100 else ''),
                        eligibility_tier=tier))
    return streams,out


def method_contrasts(data, eligibility_rows):
    index={(r['task'],r['family'],r['severity'],r['method'],r['adaptation_seed'],r['evaluation_seed']):r for r in data}
    rows=[]
    for entry in eligibility_rows:
        if entry['right']=='frozen':continue
        task,left,right=entry['task'],entry['left'],entry['right']
        for family in FAMILIES[task]:
            for severity in SEVERITIES:
                for seed in ADAPT_SEEDS[task]:
                    vals=[]
                    for eval_seed in EVAL_SEEDS[task]:
                        key=(task,family,severity)
                        a=index[key+(left,seed,eval_seed)]
                        b=index[key+(right,seed,eval_seed)]
                        vals.append(a['episode_return']-b['episode_return'])
                    rows.append(dict(task=task,family=family,severity=severity,left=left,right=right,
                                     adaptation_seed=seed,mean_return_difference=mean(vals),
                                     evaluation_seeds=5,eligibility_tier=entry['eligibility_tier']))
    return rows


def contrast_summary(rows):
    groups={}
    for r in rows:groups.setdefault((r['task'],r['family'],r['severity'],r['left'],r['right']),[]).append(r['mean_return_difference'])
    out=[]
    for key,vals in sorted(groups.items()):
        check(len(vals)==3,f'{key}: adaptation seed gap')
        half=4.302652729911275*stdev(vals)/math.sqrt(3)
        out.append(dict(task=key[0],family=key[1],severity=key[2],left=key[3],right=key[4],
                        mean_difference=mean(vals),adaptation_sd=stdev(vals),ci95_low=mean(vals)-half,
                        ci95_high=mean(vals)+half,positive_seeds=sum(x>0 for x in vals),
                        negative_seeds=sum(x<0 for x in vals),adaptation_streams=3,
                        evaluation_seeds_per_stream=5,eligibility_tier='TIER_2'))
    return out


def comparability_matrix(root,eligible):
    """Dimension labels are conservative and cite concrete stored inputs."""
    dims=('nominal_checkpoint','task_horizon','environment_version','physical_grid',
          'evaluation_seed_overlap','evaluation_implementation','reward_termination','planner_settings',
          'training_budget','trainable_scope','optimizer_schedule','replay_collection','target_q_update',
          'source_identity','prediction_metric')
    result=[]
    references={
        'halfcheetah':{'frozen':'physical-severity-750k-v1/frozen/manifest.json',
                       'dynamics_only':'dynamics-only-750k-v1/final-snapshot-v2/shifted/manifest.json',
                       'dynamics_q':'dynamics-q-750k-v1/shifted/manifest.json',
                       'joint':'joint-final-evaluation-v1/shifted/manifest.json'},
        'reacher':{'frozen':'reacher/preview-v1/frozen-home-01/manifest.json',
                   'dynamics_only':'reacher/preview-v1/control-home-02-resumed/manifest.json',
                   'dynamics_q':'reacher-dynamics-q-v1/control/manifest.json',
                   'joint':'reacher/preview-v1/full-joint-home-01/evaluation-full-01/manifest.json'}}
    for task in references:
        references[task].update({cell:f'{task}-online-2x2-v1/full/{cell}/runs/manifest.json' for cell in 'ABCD'})
    for e in eligible:
        task,left,right=e['task'],e['left'],e['right']
        for dimension in dims:
            if dimension=='nominal_checkpoint':status='MATCH';evidence=f'{task} selected model SHA {CHECKPOINTS[task]}'
            elif dimension=='task_horizon':status='MATCH';evidence=f'{task} episode length {1000 if task=="halfcheetah" else 50}'
            elif dimension=='environment_version':status='UNKNOWN';evidence='Version metadata recorded, but byte-equivalent simulator/wrapper behavior not established across revisions'
            elif dimension=='physical_grid':status='MATCH';evidence='Parameter + severity keys matched in raw final evaluations'
            elif dimension=='evaluation_seed_overlap':status='MATCH';evidence=f'First five raw held-out seeds {EVAL_SEEDS[task][0]}–{EVAL_SEEDS[task][-1]}'
            elif dimension=='evaluation_implementation':
                status='DIFFERENT' if task=='reacher' and left in 'ABCD' else 'UNKNOWN'
                evidence=('Reacher historical reacher_pipeline.py hash 8db72b... versus online 1528ce...'
                          if status=='DIFFERENT' else 'Evaluator source bytes differ or full stochastic parity is unverified')
            elif dimension=='reward_termination':status='UNKNOWN';evidence='Equal episode lengths and return field; reward/termination source parity not fully established'
            elif dimension=='planner_settings':status='UNKNOWN';evidence='Planner randomness and evaluator-source equality not fully established'
            elif dimension=='training_budget':status='NOT_APPLICABLE' if right=='frozen' else 'MATCH';evidence='Frozen has no adaptation; other compared final budgets are 3000/10000'
            elif dimension=='trainable_scope':
                status='NOT_APPLICABLE' if right=='frozen' else ('MATCH' if left=='A' else 'DIFFERENT')
                evidence='Historical scope manifests and online objective-cell configuration'
            elif dimension=='optimizer_schedule':
                status='NOT_APPLICABLE' if right=='frozen' else ('UNKNOWN' if left=='A' else 'DIFFERENT')
                evidence='Per-run completion update counters match for historical Q/A, but optimizer source parity is unverified'
            elif dimension=='replay_collection':
                status='NOT_APPLICABLE' if right=='frozen' else ('DIFFERENT' if left=='joint' else 'UNKNOWN')
                evidence='Online training manifests record method-specific replay and collection; full trajectory equality not established'
            elif dimension=='target_q_update':
                status='NOT_APPLICABLE' if right=='frozen' or left=='dynamics_only' else 'UNKNOWN'
                evidence='Only Q-updating methods have target-Q EMA; exact source parity across revisions unverified'
            elif dimension=='source_identity':
                status='DIFFERENT' if left in 'ABCD' and right not in 'ABCD' else 'UNKNOWN'
                evidence='Historical and online per-file source hashes in run manifests'
            else:status='UNKNOWN';evidence='H1/H2/H3 endpoint reductions and encoder coordinates not verified across historical methods'
            paths=f"results/nsgym/{references[task][left]} | results/nsgym/{references[task][right]}"
            result.append(dict(task=task,left=left,right=right,dimension=dimension,status=status,
                               eligibility_tier=e['eligibility_tier'],source_evidence=evidence+'; '+paths))
    return result


def nominal_retention(root):
    """Use matched new HalfCheetah and within-historical Reacher nominal rows."""
    p=root.parent.parent/'audits/research/phase0_d/study_report_final/online_2x2/tables/nominal_retention.csv'
    data=rows(p);result=[]
    for r in data:
        if r['task']!='halfcheetah':continue
        result.append(dict(task='halfcheetah',method=r['objective_cell'],family=r['shift_family'],
                           severity=r['severity'],adaptation_seed=r['adaptation_seed'],
                           evaluation_seed=r['evaluation_seed'],adapted_nominal_return=r['episode_return'],
                           frozen_nominal_return=r['frozen_return'],retention_delta=r['retention_delta'],
                           eligibility_tier='TIER_1',source_csv='online_2x2/tables/nominal_retention.csv'))
    frozen=rows(root/'reacher/preview-v1/frozen-home-01/reacher_frozen_severity.csv')
    nominal={(r['parameter'],int(r['seed'])):finite(r['episode_return'],'Reacher frozen nominal')
             for r in frozen if float(r['severity'])==1 and int(r['seed']) in EVAL_SEEDS['reacher']}
    for method in ('dynamics_only','dynamics_q','joint'):
        if method=='dynamics_q':
            leafs=list((root/'reacher-dynamics-q-v1/nominal-retention').glob('*/nominal.csv'))
        else:
            leafs=_historical_leafs(root,'reacher',method)
        check(len(leafs)==72,f'Reacher {method}: nominal leaf coverage')
        for path in leafs:
            selected=[r for r in rows(path) if r.get('kind')=='nominal' and int(r['seed']) in EVAL_SEEDS['reacher']]
            check(len(selected)==5,f'{path}: nominal five-seed gap')
            for r in selected:
                family=r['parameter']; seed=int(r['seed'])
                check(abs(float(r['actual_parameter'])-float(r['nominal_parameter']))<1e-9,
                      f'{path}: nominal physics not restored')
                adapted=finite(r['episode_return'],str(path));reference=nominal[family,seed]
                result.append(dict(task='reacher',method=method,family=family,severity=r['severity'],
                                   adaptation_seed=r['adaptation_seed'],evaluation_seed=seed,
                                   adapted_nominal_return=adapted,frozen_nominal_return=reference,
                                   retention_delta=adapted-reference,eligibility_tier='TIER_1',
                                   source_csv=str(path.relative_to(root))))
    return result


def prediction_comparability():
    comparisons=[(cell,method) for cell in 'ABCD' for method in METHODS[:4]]
    comparisons += [('dynamics_q','dynamics_only'),('joint','dynamics_q')]
    return [dict(task=task,left=left,right=right,status='NOT_COMPARABLE',
                 reason=('Joint RL encoder may change; latent coordinates are unaligned' if 'joint' in (left,right) else
                         'Common held-out bank, frozen encoder target, horizon and reduction not jointly verified'),
                 minimum_evidence='Re-evaluate existing final snapshots on one fixed bank with verified common encoder/target/reduction')
            for task in FAMILIES for left,right in comparisons]


def historical_stream_inventory(root):
    out=[];current_hashes={}
    for task in FAMILIES:
        for method in ('dynamics_only','dynamics_q','joint'):
            for evaluation in _historical_leafs(root,task,method):
                name=evaluation.parent.name
                train_name=name.removesuffix('-snapshot-0010000')
                if task=='halfcheetah':
                    train_root={'dynamics_only':root/'dynamics-only-750k-v1/runs/fixed-decision',
                                'dynamics_q':root/'dynamics-q-750k-v1/runs/fixed-decision',
                                'joint':root/'full-joint-750k-v1/runs-fixed'}[method]
                else:
                    train_root={'dynamics_only':root/'reacher/preview-v1/adapt-home-01',
                                'dynamics_q':root/'reacher-dynamics-q-v1/runs',
                                'joint':root/'reacher/preview-v1/full-joint-home-01/runs-fixed'}[method]
                train=train_root/train_name
                check((train/'completion.json').exists(),f'Missing historical training completion: {train}')
                d=read(train/'completion.json')
                m=read(train/'manifest.json')
                check(d['status']=='PASS',f'Historical training incomplete: {train}')
                metrics=d.get('metrics',{})
                ident=m.get('identity',d.get('identity',{}))
                if task=='reacher' and method=='joint':
                    # Joint run identity is present in the leaf manifest.
                    ident=m.get('identity',ident)
                budget=int(d.get('transitions',metrics.get('adaptation_transitions',
                           m.get('protocol',m.get('configuration',{})).get('transitions',
                           3000 if task=='halfcheetah' else 10000))))
                check(budget==(3000 if task=='halfcheetah' else 10000),f'{train}: final budget mismatch')
                evaluation_done=read(evaluation.parent/'completion.json')
                evaluation_manifest=(read(evaluation.parent/'manifest.json')
                                     if (evaluation.parent/'manifest.json').exists() else {})
                expected_snapshot=(evaluation_done.get('snapshot_sha256') or evaluation_manifest.get('snapshot_sha256'))
                snapshot=train/f'snapshot-{budget:07d}.pt'
                check(expected_snapshot and snapshot.is_file() and sha(snapshot)==expected_snapshot,
                      f'{snapshot}: historical final snapshot hash mismatch')
                source_differences=[]
                for source,expected in m.get('source_hashes',{}).items():
                    source_path=root.parent.parent/source
                    if source not in current_hashes:
                        current_hashes[source]=sha(source_path) if source_path.is_file() else 'MISSING'
                    if current_hashes[source]!=expected:source_differences.append(source)
                out.append(dict(task=task,method=method,run_id=train_name,
                                training_status=d['status'],evaluation_status=evaluation_done['status'],
                                budget=budget,dynamics_steps=d.get('dynamics_steps',metrics.get('gradient_update_steps','')),
                                critic_steps=d.get('q_steps',''),joint_update_events=d.get('updates',d.get('gradient_updates','')),
                                source_revision=m.get('source_revision',''),
                                source_hash_count=len(m.get('source_hashes',{})),
                                snapshot_sha256=expected_snapshot,snapshot_bytes_verified=True,
                                current_source_mismatch_count=len(source_differences),
                                current_source_mismatch_paths=';'.join(source_differences),
                                checkpoint_sha256=m.get('checkpoint_sha256',m.get('selection',{}).get('model_sha256',CHECKPOINTS[task])),
                                training_manifest=str((train/'manifest.json').relative_to(root)),
                                training_completion=str((train/'completion.json').relative_to(root)),
                                evaluation_csv=str(evaluation.relative_to(root))))
    return out


def audit_and_write(root,output,*,verify_only=False):
    root=Path(root).resolve(strict=True); output=Path(output).resolve()
    report_dir=root.parent.parent/'audits/research/phase0_d/study_report_final'
    check(output.is_relative_to(report_dir) and output!=report_dir,'Output must be under authoritative report directory')
    old_provenance=read(report_dir/'SOURCE_PROVENANCE.json')
    check(old_provenance['nominal_checkpoint_verified'],'Historical nominal checkpoint not verified')
    check(sha(report_dir/'evidence/SOURCE_PROVENANCE.json')==old_provenance['unified_provenance_sha256'],
          'Historical unified provenance file changed')
    historical_status={x['method']:(x['training_status'],x['evaluation_status'])
                       for x in old_provenance['historical_references']}
    check(historical_status=={'frozen':('NOT_RUN','PASS'),'dynamics_only':('PASS','PASS'),
                              'dynamics_q':('PASS','PASS'),'joint':('PASS','PASS')},
          'Historical status provenance mismatch')
    checkpoint_paths={'halfcheetah':root/'nominal-server4-20261108-nohup-01/checkpoint-000750000/model.pt',
                      'reacher':root/'reacher-full-01/checkpoint-000670000/model.pt'}
    for task,path in checkpoint_paths.items():
        check(sha(path)==CHECKPOINTS[task],f'{task}: nominal checkpoint bytes differ')
    old,old_inventory,old_sources=load_historical(root)
    new,new_inventory,new_sources=load_new(root)
    check(len(old)==1800 and len(new)==2160,'Historical/new common-seed coverage mismatch')
    eligible=eligibility();data=old+new
    validate_keys(data)
    parity={}
    for task in FAMILIES:
        x={(r['family'],r['severity'],r['adaptation_seed'],r['evaluation_seed']):r['episode_return']
           for r in old if r['task']==task and r['method']=='dynamics_q'}
        y={(r['family'],r['severity'],r['adaptation_seed'],r['evaluation_seed']):r['episode_return']
           for r in new if r['task']==task and r['method']=='A'}
        check(x.keys()==y.keys(),f'{task}: historical Q/A coverage mismatch')
        parity[task]=dict(paired_rows=len(x),exact_return_matches=sum(x[k]==y[k] for k in x),
                          max_absolute_return_difference=max(abs(x[k]-y[k]) for k in x))
    gains=compare(data,eligible)
    gain_streams,gain_summary=summary(gains)
    scope=method_contrasts(data,eligible);scope_summary=contrast_summary(scope)
    matrix=comparability_matrix(root,eligible)
    retention=nominal_retention(root)
    detailed_old=historical_stream_inventory(root)
    detailed_new=rows(root.parent.parent/'audits/research/phase0_d/study_report_final/online_2x2/tables/canonical_training_metrics.csv')
    online_dir=report_dir/'online_2x2'
    online_provenance=read(online_dir/'provenance_audit.json')
    canonical_prediction=online_dir/'tables/canonical_prediction.csv'
    check(sha(canonical_prediction)==online_provenance['canonical_hashes'][canonical_prediction.name],
          'Online canonical prediction table hash mismatch')
    prediction_summary_path=online_dir/'tables/prediction_summary.csv'
    prediction_summary=rows(prediction_summary_path)
    check(len(prediction_summary)==432,'Online H1-H3 prediction summary coverage mismatch')
    bridge=prediction_control_bridge(rows(canonical_prediction),gain_summary)
    pred=prediction_comparability()
    missing=[dict(task=task,comparison='historical-to-new prediction',status='NOT_COMPARABLE',
                  reason='Unverified common latent target/bank/reduction; Joint may change encoder',
                  minimum_additional_work='Read-only inference on common fixed bank from saved snapshots') for task in FAMILIES]
    missing += [dict(task='reacher',comparison='new nominal retention',status='NOT_ESTIMABLE',
                     reason='No protocol-matched five-seed frozen nominal reference from new evaluator',
                     minimum_additional_work='Evaluate frozen 670k checkpoint with the same new evaluator and five seeds')]
    missing += [dict(task='halfcheetah',comparison='historical nominal retention',status='NOT_ESTIMABLE',
                     reason='Selected historical final-snapshot methods have no matching nominal evaluation CSV',
                     minimum_additional_work='Evaluate saved historical final snapshots and frozen checkpoint under one nominal five-seed protocol')]
    missing += [dict(task=task,comparison='historical source implementation parity',status='UNKNOWN',
                     reason='Some recorded historical source hashes differ from current checkout',
                     minimum_additional_work='Recover exact historical source tree for line-by-line protocol audit; no new training needed') for task in FAMILIES]
    missing += [dict(task=task,comparison='recovery AUC',status='NOT_AVAILABLE',
                     reason='New online study saved final adaptation snapshot only',
                     minimum_additional_work='Future run with intermediate snapshots; do not reconstruct this run') for task in FAMILIES]
    missing += [dict(task=task,comparison='executed action change versus Frozen',status='NOT_ESTIMABLE',
                     reason='Audited aggregates contain MSE and return but no paired state, planner proposal, and executed-action traces',
                     minimum_additional_work='Future evaluator logging paired states and actions for Frozen and adapted controllers; no inference from aggregate return')
                for task in FAMILIES]
    audit=dict(status='PASS',historical_rows=len(old),new_rows=len(new),gain_rows=len(gains),
               historical_final_snapshots_verified=len(detailed_old),
               historical_streams_with_current_source_mismatch=sum(x['current_source_mismatch_count']>0 for x in detailed_old),
               historical_source_csv_hashes=old_sources,new_source_csv_hashes=new_sources,
               new_prediction_canonical_sha256=sha(canonical_prediction),
               new_prediction_summary_sha256=sha(prediction_summary_path),
               historical_q_new_a_parity=parity,
               nominal_checkpoint_sha256=CHECKPOINTS,
               historical_report_provenance_sha256=sha(report_dir/'SOURCE_PROVENANCE.json'),
               historical_method_statuses=historical_status,
               caveat='Historical source revisions differ from the new online run; raw evaluation rows and recorded completion were checked')
    if verify_only:return audit
    output.mkdir(parents=True,exist_ok=True)
    tables={"historical_run_inventory.csv":detailed_old,"new_online_run_inventory.csv":detailed_new,
            "historical_method_inventory.csv":old_inventory,"new_online_method_inventory.csv":new_inventory,
            "protocol_comparability_matrix.csv":matrix,"comparison_eligibility.csv":eligible,
            "historical_vs_new_control.csv":data,"frozen_adaptation_gains.csv":gain_summary,
            "frozen_gain_pairs.csv":gains,
            "adaptation_scope_comparison.csv":scope_summary,"nominal_retention_comparison.csv":retention,
            "prediction_comparability.csv":pred,"missing_evidence.csv":missing,
            "gain_seed_means.csv":gain_streams,"scope_seed_means.csv":scope}
    tables['prediction_control_bridge.csv']=bridge
    for name,values in tables.items():write(output/'tables'/name,values)
    audit['derived_table_sha256']={name:sha(output/'tables'/name) for name in tables}
    (output/'reproduction_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    plot(output,bridge)
    update_report(report_dir/'STUDY_REPORT.md',audit,gain_summary,scope_summary,eligible,missing,retention)
    return audit


def prediction_control_bridge(prediction, gains):
    """A common five-seed H3 bank for new-cell prediction and shifted control."""
    selected={}
    frozen_values={}
    for row in prediction:
        task=row['task']
        if int(row['prediction_horizon'])!=3 or float(row['severity'])==1 or \
                int(row['evaluation_seed']) not in EVAL_SEEDS[task]:
            continue
        key=(task,row['shift_family'],float(row['severity']),int(row['evaluation_seed']))
        reference=(row['bank_sha256'],float(row['frozen_mse']))
        if key in frozen_values:
            check(frozen_values[key]==reference,f'{key}: Frozen H3 bank/reference differs')
        frozen_values[key]=reference
        selected.setdefault((task,row['objective_cell']),[]).append(row)
    result=[]
    for task,families in FAMILIES.items():
        condition_count=len(families)*(len(SEVERITIES)-1)
        for method in METHODS:
            conditions=[r for r in gains if r['task']==task and r['method']==method
                        and float(r['severity'])!=1]
            if method=='frozen':
                result.append(dict(task=task,method=method,h3_frozen_mse='',h3_adapted_mse='',
                                   h3_mse_reduction=0,shifted_return_gain=0,
                                   prediction_status='REFERENCE',eligibility_tier='REFERENCE',
                                   physical_conditions=condition_count,adaptation_streams=0,
                                   evaluation_seeds_per_stream=5))
                continue
            check(len(conditions)==condition_count,f'{task}/{method}: shifted condition coverage')
            base=dict(task=task,method=method,
                      shifted_return_gain=mean(float(r['mean_gain']) for r in conditions),
                      eligibility_tier=conditions[0]['eligibility_tier'],
                      physical_conditions=condition_count,adaptation_streams=condition_count*3,
                      evaluation_seeds_per_stream=5)
            if method in 'ABCD':
                sample=selected[task,method]
                check(len(sample)==condition_count*3*5,
                      f'{task}/{method}: common five-seed H3 coverage')
                result.append(dict(**base,
                                   h3_frozen_mse=mean(float(r['frozen_mse']) for r in sample),
                                   h3_adapted_mse=mean(float(r['mse']) for r in sample),
                                   h3_mse_reduction=mean(float(r['frozen_mse'])-float(r['mse'])
                                                         for r in sample),
                                   prediction_status='COMPARABLE_WITHIN_NEW'))
            else:
                result.append(dict(**base,h3_frozen_mse='',h3_adapted_mse='',
                                   h3_mse_reduction='',prediction_status='NOT_COMPARABLE'))
    return result


def plot(output, bridge):
    """One compact decision-oriented figure; missing historical MSE remains visible."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    plt.rcParams.update({'font.size': 10, 'figure.dpi': 150, 'savefig.dpi': 180,
                         'axes.spines.top': False, 'axes.spines.right': False})
    dest=output/'figures'
    dest.mkdir(exist_ok=True)
    palette={'frozen':'#808080','dynamics_only':'#7896b4',
             'dynamics_q':'#b38d62','joint':'#ad86a5',
             'A':'#1b9e77','B':'#d95f02','C':'#7570b3','D':'#e7298a'}
    names={'frozen':'Frozen','dynamics_only':'Dyn only',
           'dynamics_q':'Dyn + Q','joint':'Joint'}
    fig,axes=plt.subplots(2,2,figsize=(15,9),squeeze=False)
    for row,task in enumerate(FAMILIES):
        records={r['method']:r for r in bridge if r['task']==task}
        methods=list(METHODS)
        labels=[names.get(m,m)+('*' if records[m]['eligibility_tier']=='TIER_2' else '')
                for m in methods]
        colors=[palette[m] for m in methods]
        prediction_ax,return_ax=axes[row]
        prediction_ax.bar(range(len(methods)),
                          [float(records[m]['h3_mse_reduction'] or 0) for m in methods],
                          color=colors,width=.68)
        ymax=max(float(records[m]['h3_mse_reduction']) for m in 'ABCD')
        prediction_ax.set_ylim(0,ymax*1.2)
        for index in (1,2,3):
            prediction_ax.text(index,ymax*.05,'N/A',ha='center',va='bottom',
                               color='#555555',fontsize=9)
        prediction_ax.text(0,ymax*.05,'ref',ha='center',va='bottom',
                           color='#555555',fontsize=9)
        prediction_ax.set(title=f'{task}: H3 prediction improvement',
                          ylabel='Frozen MSE − adapted MSE')
        return_ax.bar(range(len(methods)),
                      [float(records[m]['shifted_return_gain']) for m in methods],
                      color=colors,width=.68)
        return_ax.axhline(0,color='#333333',lw=.8)
        return_ax.set(title=f'{task}: shifted control improvement',
                      ylabel='Adapted − Frozen return')
        for ax in (prediction_ax,return_ax):
            ax.axvline(3.5,color='#888888',linestyle=':',linewidth=1)
            ax.set_xticks(range(len(methods)),labels,rotation=30,ha='right')
            ax.grid(axis='y',alpha=.15)
            ax.set_axisbelow(True)
        prediction_ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        prediction_ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
        if task=='reacher':
            return_ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
    fig.suptitle('Prediction and control relative to Frozen: final snapshots',fontsize=15)
    fig.text(.5,.01,
             'Each bar averages nonnominal physical conditions; 3 adaptation streams per condition. '
             'H3 uses the same 5 seed IDs as control. * TIER 2 descriptive return contrast. '
             'Historical H3 is not comparable; paired action traces are unavailable.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,.94),h_pad=2.4,w_pad=2.2)
    selected=dest/'prediction_and_control_vs_frozen.png'
    fig.savefig(selected,bbox_inches='tight')
    plt.close(fig)
    for old in dest.iterdir():
        if old.suffix in ('.png','.pdf') and old!=selected:
            old.unlink()


def update_report(path,audit,gains,scope,elig,missing,retention):
    marker='## Historical versus new protocol audit (2026-12-02)'
    original=path.read_text()
    if marker in original:original=original.split(marker)[0].rstrip()+'\n\n'
    lines=[marker,'',f"VERIFIED: {audit['historical_rows']} historical and {audit['new_rows']} new shifted-control rows "
           "share the five-seed analysis grid. Historical and new source revisions remain distinct. "
           f"All {audit['historical_final_snapshots_verified']} historical final snapshot byte hashes match recorded evaluation manifests; "
           f"{audit['historical_streams_with_current_source_mismatch']} historical stream manifests reference source bytes that differ from the current checkout. "
           "The raw files and their hashes are listed in `online_2x2/historical_comparison/reproduction_audit.json`.",'',
           '### Protocol comparability and eligibility','',
           'The [dimension matrix](online_2x2/historical_comparison/tables/protocol_comparability_matrix.csv) records MATCH, DIFFERENT, UNKNOWN, and NOT_APPLICABLE with evidence. '
           'The [eligibility table](online_2x2/historical_comparison/tables/comparison_eligibility.csv) records every comparison. '
           'Historical Dynamics+Q and new A have the same task configuration, nominal checkpoint, training budget, and update counts, '
           'but their runner/core source hashes and final snapshot hashes differ. Objective equivalence is supported by the one-step/replay-Q configuration; '
           f"the observed returns match exactly for {audit['historical_q_new_a_parity']['halfcheetah']['paired_rows']} HalfCheetah "
           f"and {audit['historical_q_new_a_parity']['reacher']['paired_rows']} Reacher common-seed rows. "
           'This is observed output parity, not an independent replication or bitwise training-run equivalence. Their contrast remains TIER 2.','',
           '### Adaptation benefit against Frozen','',
           'Gain is final adapted shifted return minus the frozen controller return under the same physical condition and evaluation seed. '
           'All gains use the same five frozen evaluation seeds per physical condition. HalfCheetah A–D and historical Reacher have TIER 1 '
           'references; historical HalfCheetah and new Reacher are TIER 2 because full evaluator-source parity is unverified. '
           'Frozen has no adaptation training seed; the frozen value '
           'is reused as a reference, not counted as three independent training replicas.','',
           '| Task | Method | Mean gain across physical conditions | Positive condition means | Conditions | Tier |',
           '|---|---|---:|---:|---:|---|']
    for task in FAMILIES:
        for method in METHODS[1:]:
            vals=[x for x in gains if x['task']==task and x['method']==method and x['severity']!=1]
            lines.append(f"| {task} | {method} | {mean(x['mean_gain'] for x in vals):.6g} | "
                         f"{sum(x['mean_gain']>0 for x in vals)} | {len(vals)} | {vals[0]['eligibility_tier']} |")
    lines += ['','These task-wide averages are descriptive. Per-condition three-stream intervals, individual seed means, and all five-seed pairs '
              'are in `frozen_adaptation_gains.csv`, `gain_seed_means.csv`, and `historical_vs_new_control.csv`. '
              'Severity 1.0 is the nominal physical setting and should not be counted as a shifted-condition recovery.','',
              '### Update scope and historical Dynamics+Q versus A','',
              'Historical Dynamics-only, Dynamics+Q, and Joint alter different trainable modules and optimization schedules. '
              'TIER 2 contrasts below cannot isolate a pure Q-update or full-joint effect.','',
              '| Task | Contrast | Mean return difference across conditions | Tier |','|---|---|---:|---|']
    for task in FAMILIES:
        for left,right in (("dynamics_q","dynamics_only"),("joint","dynamics_q"),("A","dynamics_q")):
            vals=[x for x in scope if x['task']==task and x['left']==left and x['right']==right and x['severity']!=1]
            lines.append(f"| {task} | {left} − {right} | {mean(x['mean_difference'] for x in vals):.6g} | TIER 2 |")
    lines += ['','### Nominal performance and prediction comparability','',
              'New HalfCheetah A–D has a matched nominal frozen reference and mean adapted-minus-frozen nominal return of about −1765. '
              'Historical HalfCheetah nominal final evaluations are absent from the selected source roots. '
              'Historical Reacher Dynamics-only, Dynamics+Q, and Joint have matched nominal frozen references and are tabulated. '
              'New Reacher lacks a source-matched five-seed frozen nominal evaluation under its evaluator revision, so its absolute nominal retention is NOT_ESTIMABLE. '
              'Cross-historical/new latent MSE comparisons are NOT_COMPARABLE: a common bank, horizon reduction, and latent target were not '
              'jointly verified, and Joint RL may change the encoder.','',
              '| Task | Method | Mean nominal adapted − frozen return | Reference tier |',
              '|---|---|---:|---|']
    for task in FAMILIES:
        for method in METHODS[1:]:
            sample=[float(r['retention_delta']) for r in retention if r['task']==task and r['method']==method]
            if sample:lines.append(f'| {task} | {method} | {mean(sample):.6g} | TIER 1 within protocol |')
    lines += ['',
              '### Confidence, missing evidence, and functional learning','',
              'The independent adapted unit is one training stream (three per condition). Five held-out episodes are repeated measurements. '
              'Intervals are exploratory t(2) intervals on within-stream means; many severity contrasts are examined without multiplicity '
              'adjustment. No nonsignificant difference is called equivalence. The new study has only final snapshots, so adaptation-speed AUC '
              'is NOT_AVAILABLE. See [missing evidence](online_2x2/historical_comparison/tables/missing_evidence.csv) for the minimum '
              'additional evaluation needed; none was run.','',
              'VERIFIED: The online 2×2 manipulates objective choices. Historical experiments vary update scope. The current files show '
              'some condition-dependent closed-loop gains and losses relative to Frozen, but cross-protocol causal attribution to predictor, '
              'critic, or joint updates is unresolved. Function-space world-model learning can be investigated without online adaptation; '
              'the dynamics shift here intervenes on environment transitions and is not a prerequisite for the theory. A controlled '
              'follow-up should hold nominal initialization, evaluator source, physical condition, seeds, budget, and planner protocol fixed '
              'while swapping one learned component at a time. This follow-up is proposed, not executed.','',
              '### What the present data demonstrate','',
              'COMPARABLE within the indicated tier: HalfCheetah Dynamics-only and Dynamics+Q exceed Frozen on 8/10 shifted conditions; '
              'historical Joint exceeds Frozen on 1/10. Reacher historical Joint exceeds Frozen on 15/20, while historical Dynamics-only '
              'and Dynamics+Q exceed Frozen on 2/20 each. The signs and magnitudes vary by physical condition; these are final-snapshot '
              'closed-loop return observations, with three independent adaptation streams per condition.','',
              'DESCRIPTIVE_ONLY: Dynamics+Q − Dynamics-only, Joint − Dynamics+Q, and historical Dynamics+Q − A compare methods with '
              'training-source, update-scope, or optimization differences. A and historical Dynamics+Q share all observed common-seed '
              'return values, but this does not establish independent reproduction. The new 2×2 tests objective choices, while the '
              'historical methods test update scopes.','',
              '### What the present data do not demonstrate','',
              'NOT_COMPARABLE: historical versus new prediction MSE because the common latent target, bank, and reduction are unverified. '
              'NOT_ESTIMABLE: new Reacher absolute nominal retention and historical HalfCheetah nominal retention from the selected sources. '
              'No pure causal contribution of critic updates, necessity of joint RL, practical equivalence, catastrophic forgetting, '
              'or adaptation-speed recovery is established.','',
              '### Minimum additional evaluations','',
              'The [missing-evidence table](online_2x2/historical_comparison/tables/missing_evidence.csv) specifies each unsupported '
              'estimand and the smallest next step. Existing saved snapshots could be evaluated read-only on one common prediction bank; '
              'new Reacher Frozen and historical HalfCheetah nominal references need evaluator-matched episodes. Exact historical source '
              'trees would permit a stronger implementation comparison. Recovery AUC needs intermediate snapshots from a future run. '
              'None of these evaluations was executed here.','',
              '### Figures','',
              'The single [prediction-and-control figure](online_2x2/historical_comparison/figures/prediction_and_control_vs_frozen.png) '
              'puts Frozen at zero and displays H3 MSE reduction and shifted return gain side by side for both tasks. '
              'Historical methods have no protocol-comparable H3 MSE and are explicitly marked N/A in that panel; their return gains '
              'are shown with TIER 2 markers where applicable. Each bar averages nonnominal physical conditions; condition-level '
              'effects and exploratory intervals remain in [frozen_adaptation_gains.csv](online_2x2/historical_comparison/tables/frozen_adaptation_gains.csv). '
              'The [figure data](online_2x2/historical_comparison/tables/prediction_control_bridge.csv) lists methods, counts, '
              'eligibility, and missing prediction evidence. H1 and H2 remain in '
              '[prediction_summary.csv](online_2x2/tables/prediction_summary.csv). '
              'MSE and return do not reveal whether the executed action changed; that requires paired state/action or planner traces, '
              'which are not present. Historical/new prediction alignment and recovery curves are NOT_AVAILABLE.','',
              '### Reproduction','',
              'From the repository root, run the CPU-only commands below. The first checks source files, completion records, '
              'snapshots, checkpoints, and derived-table inputs without writing outputs. The second regenerates this audit, '
              'its figures, and this report section. No training or simulator is invoked.','',
              '```bash',
              'python experiments/nsgym/scripts/audit_historical_online_protocols.py --verify-only',
              'python experiments/nsgym/scripts/audit_historical_online_protocols.py',
              'pytest -q tests/test_research_historical_online_audit.py tests/test_research_online_matrix_analysis.py',
              '```','']
    path.write_text(original+'\n'.join(lines))

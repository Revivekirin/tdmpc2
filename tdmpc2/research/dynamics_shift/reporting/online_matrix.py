"""Read-only audit and paired analysis of the completed online 2x2 study.

The experimental unit is an adaptation stream. Evaluation seeds are repeated
measurements within that stream. Historical records never enter these tables.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev

CELLS = {
    "A": ("one_step_dynamics_consistency", "replay_encoded_critic"),
    "B": ("one_step_dynamics_consistency", "imagined_multi_position_critic"),
    "C": ("multi_step_imagined_dynamics_consistency", "replay_encoded_critic"),
    "D": ("multi_step_imagined_dynamics_consistency", "imagined_multi_position_critic"),
}
TASKS = {
    "halfcheetah": dict(families=("bthigh_damping", "torso_mass"), budget=3000,
                      adaptation_seeds=(42000001, 42000002, 42000003),
                      evaluation_seeds=tuple(range(43000001, 43000021)),
                      control_seeds=tuple(range(43000001, 43000006)),
                      prediction_stage="prediction-horizons", checkpoint=("nominal-server4-20261108-nohup-01", "checkpoint-000750000")),
    "reacher": dict(families=("joint0_damping", "joint1_damping", "body0_mass", "body1_mass"), budget=10000,
                    adaptation_seeds=(53000001, 53000002, 53000003),
                    evaluation_seeds=tuple(range(54000001, 54000006)),
                    control_seeds=tuple(range(54000001, 54000006)),
                    prediction_stage="prediction-horizons-seeds5-v1", checkpoint=("reacher-full-01", "checkpoint-000670000")),
}
SEVERITIES = (0.5, 0.75, 1., 1.25, 1.5, 2.)
CONTRASTS = {"B-A": {"B": 1, "A": -1}, "C-A": {"C": 1, "A": -1},
             "D-A": {"D": 1, "A": -1}, "D-B": {"D": 1, "B": -1},
             "D-C": {"D": 1, "C": -1}, "B-C": {"B": 1, "C": -1},
             "dynamics": {"C": .5, "A": -.5, "D": .5, "B": -.5},
             "critic_regime": {"B": .5, "A": -.5, "D": .5, "C": -.5},
             "interaction": {"D": 1, "C": -1, "B": -1, "A": 1}}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def required(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def number(value, label: str) -> float:
    result = float(value)
    required(math.isfinite(result), f"Nonfinite {label}")
    return result


def cell_objectives(cell: str, config: dict) -> bool:
    expected = CELLS[cell]
    # A's historical runner omits explicit objective names; its one-step,
    # replay-encoded gradient input is the documented golden baseline.
    if cell == "A" and not config.get("dynamics_objective"):
        return config.get("q_gradient_input") == "detached_actual_encoding"
    return (config.get("dynamics_objective"), config.get("critic_objective")) == expected


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify_seed_coverage(actual: list[int], expected: tuple[int, ...], label: str) -> None:
    required(sorted(actual) == list(expected), f"{label}: evaluation seed coverage/duplicate")


def verify_unique_keys(rows: list[dict], keys: tuple[str, ...]) -> None:
    seen=set()
    for row in rows:
        key=tuple(row[k] for k in keys)
        required(key not in seen, f"Duplicate canonical key: {key}")
        seen.add(key)


def audit(root: Path, *, hash_snapshots: bool = True) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Fail closed on any expected stream, source, snapshot, or evaluation gap."""
    root = root.resolve(strict=True)
    control, prediction, training = [], [], []
    sources, checkpoints, banks, configs, excluded = {}, {}, {}, {}, []
    for task, spec in TASKS.items():
        study = root / f"{task}-online-2x2-v1" / "full"
        checkpoint = root / spec["checkpoint"][0] / spec["checkpoint"][1] / "model.pt"
        checkpoints[task] = sha256(checkpoint)
        for cell in CELLS:
            objective_path=root.parent.parent/"experiments/nsgym/configs/objective_matrix"/f"{task}-{cell}.json"
            objective_config=read_json(objective_path)
            configs[f"{task}-{cell}"]=sha256(objective_path)
            base = study / cell
            stages = ("runs", "audit", spec["prediction_stage"], "shifted-seeds5-v1", "nominal-seeds5-v1")
            for sibling in base.iterdir():
                if sibling.is_dir() and sibling.name not in stages:
                    excluded.append(dict(path=str(sibling.relative_to(root)),reason="Nonprimary gate, superseded evaluation, or interrupted attempt"))
            for stage in stages:
                top = read_json(base / stage / "completion.json")
                required(top["status"] == "PASS", f"{task}/{cell}/{stage}: incomplete")
                required(top.get("expected", top.get("streams")) == len(spec["families"]) * 6 * 3,
                         f"{task}/{cell}/{stage}: wrong stream count")
            audit_dir=base/"audit"
            audit_rows=(read_json(audit_dir/"audit.json")["inventory"] if task=="halfcheetah"
                        else _rows(audit_dir/"inventory.csv"))
            audit_keys={(r["parameter"],float(r["severity"]),int(r["adaptation_seed"])):r for r in audit_rows}
            required(len(audit_keys)==len(spec["families"])*18, f"{audit_dir}: duplicate/missing audit inventory")
            completed_names=[]
            for family in spec["families"]:
                for severity in SEVERITIES:
                    for adapt_seed in spec["adaptation_seeds"]:
                        matches = list((base / "runs").glob(f"*-k{severity:g}-dynamics-q-seed{adapt_seed}"))
                        matches = [m for m in matches if m.is_dir() and read_json(m / "manifest.json")["identity"]["parameter"] == family]
                        required(len(matches) == 1, f"{task}/{cell}/{family}/{severity}/{adapt_seed}: run identity")
                        run = matches[0]
                        completed_names.append(run.name)
                        manifest, done = read_json(run / "manifest.json"), read_json(run / "completion.json")
                        ident, cfg = manifest["identity"], manifest["configuration"]
                        required(ident["parameter"] == family and float(ident["severity"]) == severity
                                 and int(ident["adaptation_seed"]) == adapt_seed,
                                 f"{run}: manifest identity mismatch")
                        required(cell_objectives(cell, cfg), f"{run}: wrong objective cell")
                        for key in ("dynamics_objective","critic_objective","rollout_horizon","temporal_discount"):
                            if key in objective_config:
                                required(cfg.get(key)==objective_config[key],f"{run}: config mismatch for {key}")
                        required(cfg["transitions"] == spec["budget"] and done["transitions"] == spec["budget"]
                                 and done["status"] == "PASS", f"{run}: incomplete adaptation")
                        required(manifest.get("checkpoint_sha256", checkpoints[task]) == checkpoints[task],
                                 f"{run}: nominal checkpoint mismatch")
                        if task == "reacher":
                            required(manifest["selection"]["model_sha256"] == checkpoints[task],
                                     f"{run}: selected nominal checkpoint mismatch")
                        required(done["identity"] == ident, f"{run}: completion identity mismatch")
                        audited=audit_keys.get((family,severity,adapt_seed))
                        required(audited is not None and audited["snapshot_sha256"]==done["snapshot_sha256"],
                                 f"{run}: audit inventory mismatch")
                        for path, expected_hash in manifest["source_hashes"].items():
                            source = Path(path)
                            required(not source.is_absolute() and ".." not in source.parts, f"Unsafe source path: {path}")
                            if path not in sources:
                                sources[path] = sha256(root.parent.parent / source)
                            actual_hash = sources[path]
                            required(actual_hash == expected_hash, f"Source hash mismatch: {path}")
                        snapshot = run / f"snapshot-{spec['budget']:07d}.pt"
                        required(snapshot.is_file(), f"Missing snapshot: {snapshot}")
                        if hash_snapshots:
                            required(sha256(snapshot) == done["snapshot_sha256"], f"Snapshot hash mismatch: {snapshot}")
                        shared = dict(task=task, shift_family=family, severity=severity, objective_cell=cell,
                                      adaptation_seed=adapt_seed, adaptation_budget=spec["budget"],
                                      snapshot_sha256=done["snapshot_sha256"])
                        training.append(dict(**shared, dynamics_steps=done["dynamics_steps"], critic_steps=done["q_steps"],
                                             adaptation_wall_seconds=number(done["wall_seconds"], "wall_seconds"),
                                             update_wall_seconds=number(done["update_seconds"], "update_seconds"),
                                             source_manifest=str((run / "manifest.json").relative_to(root))))
                        for stage, kind in ((spec["prediction_stage"], "prediction"),
                                            ("shifted-seeds5-v1", "shifted"), ("nominal-seeds5-v1", "nominal")):
                            leaf = base / stage / run.name
                            finished = read_json(leaf / "completion.json")
                            raw = leaf / ("prediction_horizons.csv" if kind == "prediction" else f"{kind}.csv")
                            expected_seeds = spec["evaluation_seeds"] if kind == "prediction" else spec["control_seeds"]
                            required(finished["status"] == "PASS" and finished["rows"] == len(expected_seeds)
                                     and finished["snapshot_sha256"] == done["snapshot_sha256"]
                                     and finished["optimizer_steps"] == finished["replay_writes"] == 0,
                                     f"{leaf}: bad completion")
                            required(sha256(raw) == finished["csv_sha256"], f"{raw}: CSV hash mismatch")
                            rows = _rows(raw)
                            required(len(rows) == len(expected_seeds), f"{raw}: wrong row count")
                            actual_seeds = []
                            for row in rows:
                                seed = int(row["evaluation_seed"] if task == "halfcheetah" or kind == "prediction" else row["seed"])
                                actual_seeds.append(seed)
                                required(row["parameter"] == family and float(row["severity"]) == severity,
                                         f"{raw}: condition mismatch")
                                required(int(row["adaptation_seed"]) == adapt_seed, f"{raw}: adaptation seed mismatch")
                                required(row["snapshot_sha256"] == done["snapshot_sha256"] if "snapshot_sha256" in row else True,
                                         f"{raw}: snapshot mismatch")
                                common = dict(**shared, evaluation_seed=seed, evaluation_kind=kind,
                                              source_csv=str(raw.relative_to(root)), source_sha256=finished["csv_sha256"])
                                if kind == "prediction":
                                    bank_name = Path(row["bank_file"])
                                    required(bank_name.name == str(bank_name), f"{raw}: unsafe bank name")
                                    bank_root = (root / "physical-severity-750k-v1" / "frozen" if task == "halfcheetah"
                                                 else root / "reacher" / "preview-v1" / "frozen-home-01")
                                    bank_path = bank_root / bank_name
                                    if str(bank_path) not in banks:
                                        banks[str(bank_path)] = sha256(bank_path)
                                    bank_actual = banks[str(bank_path)]
                                    required(bank_actual == row["bank_sha256"], f"{raw}: source bank hash mismatch")
                                    for horizon in (1, 2, 3):
                                        required(int(row[f"h{horizon}_windows"]) > 0, f"{raw}: no prediction windows")
                                        prediction.append(dict(**common, prediction_horizon=horizon, metric_name="latent_endpoint_mse",
                                                               mse=number(row[f"h{horizon}_mse"], "MSE"),
                                                               frozen_mse=number(row[f"frozen_h{horizon}_mse"], "frozen MSE"),
                                                               windows=int(row[f"h{horizon}_windows"]),
                                                               bank_sha256=row["bank_sha256"], bank_file=row["bank_file"]))
                                else:
                                    ret=number(row["episode_return"], "episode_return")
                                    required(row.get("mode", row.get("kind")) == kind,
                                             f"{raw}: evaluation kind mismatch")
                                    for metric in ("forward_velocity","control_cost","action_saturation",
                                                   "reward_dist","reward_ctrl","distance_mean","distance_final",
                                                   "latent_mse","force_rms"):
                                        if row.get(metric) not in (None,""):
                                            number(row[metric],metric)
                                    control.append(dict(**common, episode_return=ret,
                                                        frozen_return=(number(row["frozen_return"], "frozen_return")
                                                                       if row.get("frozen_return") else ""),
                                                        episode_length=int(row["episode_length"]),
                                                        forward_velocity=row.get("forward_velocity", ""),
                                                        control_cost=row.get("control_cost", ""),
                                                        action_saturation=row.get("action_saturation", "")))
                            verify_seed_coverage(actual_seeds, expected_seeds, str(raw))
            for stage in ("runs",spec["prediction_stage"],"shifted-seeds5-v1","nominal-seeds5-v1"):
                completed=read_json(base/stage/"completion.json")["completed"]
                required(sorted(completed)==sorted(completed_names),f"{base/stage}: completion inventory mismatch")
        for cell in CELLS:
            pilot=root/f"{task}-online-2x2-v1"/cell
            if pilot.is_dir():
                excluded.append(dict(path=str(pilot.relative_to(root)),reason="Pilot outputs outside full online matrix"))
    for table, keys in ((control, ("task","shift_family","severity","objective_cell","adaptation_seed","evaluation_seed","evaluation_kind","adaptation_budget")),
                        (prediction, ("task","shift_family","severity","objective_cell","adaptation_seed","evaluation_seed","evaluation_kind","adaptation_budget","prediction_horizon","metric_name"))):
        verify_unique_keys(table, keys)
    return (dict(status="PASS", source_hashes=sources, objective_config_hashes=configs,
                 checkpoint_sha256=checkpoints,
                 verified_prediction_banks=len(banks),
                 training_streams=len(training), control_rows=len(control), prediction_rows=len(prediction),
                 excluded=excluded, snapshot_bytes_verified=hash_snapshots,
                 note="Pilot/interrupted and historical folders intentionally excluded"), control, prediction, training)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def stream_means(rows: list[dict], metric: str) -> list[dict]:
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ("task","shift_family","severity","objective_cell","adaptation_seed","evaluation_kind"))
        if "prediction_horizon" in row: key += (row["prediction_horizon"],)
        groups.setdefault(key,[]).append(row)
    result=[]
    for key, sample in sorted(groups.items()):
        first=sample[0]
        result.append(dict(task=key[0],shift_family=key[1],severity=key[2],objective_cell=key[3],
                           adaptation_seed=key[4],evaluation_kind=key[5],prediction_horizon=key[6] if len(key)>6 else "",
                           mean_value=mean(number(r[metric],metric) for r in sample),evaluation_seed_count=len(sample),
                           within_stream_sd=stdev(number(r[metric],metric) for r in sample)))
    return result


def summarize(streams: list[dict]) -> list[dict]:
    groups={}
    for row in streams:
        key=tuple(row[k] for k in ("task","shift_family","severity","objective_cell","evaluation_kind","prediction_horizon"))
        groups.setdefault(key,[]).append(row)
    out=[]
    for key, sample in sorted(groups.items()):
        values=[r["mean_value"] for r in sample]
        sd=stdev(values)
        # t(2) interval; exploratory with three adaptation streams.
        half=4.302652729911275*sd/math.sqrt(len(values))
        boot_low,boot_high=bootstrap_interval(values)
        out.append(dict(task=key[0],shift_family=key[1],severity=key[2],objective_cell=key[3],
                        evaluation_kind=key[4],prediction_horizon=key[5],mean=mean(values),adaptation_sd=sd,
                        ci95_low=mean(values)-half,ci95_high=mean(values)+half,
                        bootstrap_low=boot_low,bootstrap_high=boot_high,
                        adaptation_streams=len(values),evaluation_seeds_per_stream=sample[0]["evaluation_seed_count"]))
    return out


def contrasts(streams: list[dict]) -> list[dict]:
    groups={}
    for row in streams:
        key=tuple(row[k] for k in ("task","shift_family","severity","adaptation_seed","evaluation_kind","prediction_horizon"))
        groups.setdefault(key,{})[row["objective_cell"]]=row["mean_value"]
    out=[]
    for key, cells in sorted(groups.items()):
        required(set(cells)==set(CELLS),f"Unpaired cell comparison: {key}")
        for label,weights in CONTRASTS.items():
            out.append(dict(task=key[0],shift_family=key[1],severity=key[2],adaptation_seed=key[3],
                            evaluation_kind=key[4],prediction_horizon=key[5],contrast=label,
                            effect=sum(cells[c]*w for c,w in weights.items())))
    return out


def summarize_contrasts(rows: list[dict]) -> list[dict]:
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ("task","shift_family","severity","evaluation_kind","prediction_horizon","contrast"))
        groups.setdefault(key,[]).append(row["effect"])
    out=[]
    for key,values in sorted(groups.items()):
        sd=stdev(values); half=4.302652729911275*sd/math.sqrt(len(values))
        boot_low,boot_high=bootstrap_interval(values)
        out.append(dict(task=key[0],shift_family=key[1],severity=key[2],evaluation_kind=key[3],
                        prediction_horizon=key[4],contrast=key[5],mean=mean(values),adaptation_sd=sd,
                        ci95_low=mean(values)-half,ci95_high=mean(values)+half,
                        bootstrap_low=boot_low,bootstrap_high=boot_high,
                        positive_seeds=sum(v>0 for v in values),negative_seeds=sum(v<0 for v in values),
                        adaptation_streams=len(values)))
    return out


def bootstrap_interval(values: list[float], *, seed: int = 20261202, draws: int = 2000) -> tuple[float,float]:
    """Percentile interval resampling whole adaptation streams, not eval rows."""
    required(len(values)>=2, "At least two adaptation streams required")
    rng=random.Random(seed)
    n=len(values)
    means=sorted(mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(draws))
    return means[int(.025*(draws-1))],means[int(.975*(draws-1))]


def aggregate(root: Path, output: Path, *, verify_only: bool = False) -> dict:
    provenance, control, prediction, training = audit(root)
    if verify_only:
        return provenance
    canonical_report=(root.resolve().parent.parent/"audits/research/phase0_d/study_report_final").resolve()
    required(output.resolve().is_relative_to(canonical_report) and output.resolve()!=canonical_report,
             "Analysis outputs must be under the authoritative study report directory")
    output.mkdir(parents=True, exist_ok=True)
    tables = output / "tables"
    write_csv(tables / "canonical_control.csv", control)
    write_csv(tables / "canonical_prediction.csv", prediction)
    write_csv(tables / "canonical_training_metrics.csv", training)
    control_streams = stream_means(control, "episode_return")
    prediction_streams = stream_means(prediction, "mse")
    write_csv(tables / "control_stream_means.csv", control_streams)
    write_csv(tables / "prediction_stream_means.csv", prediction_streams)
    control_summary, prediction_summary = summarize(control_streams), summarize(prediction_streams)
    write_csv(tables / "control_summary.csv", control_summary)
    write_csv(tables / "prediction_summary.csv", prediction_summary)
    control_effects, prediction_effects = contrasts(control_streams), contrasts(prediction_streams)
    write_csv(tables / "control_seed_contrasts.csv", control_effects)
    write_csv(tables / "prediction_seed_contrasts.csv", prediction_effects)
    control_contrasts, prediction_contrasts = summarize_contrasts(control_effects), summarize_contrasts(prediction_effects)
    write_csv(tables / "control_contrasts.csv", control_contrasts)
    write_csv(tables / "prediction_contrasts.csv", prediction_contrasts)
    retention=[]
    for row in control:
        if row["evaluation_kind"] != "nominal": continue
        retention.append(dict(**row, retention_delta=(row["episode_return"]-row["frozen_return"]
                                                 if row["frozen_return"] != "" else ""),
                              reference_status=("MATCHED_FROZEN_REFERENCE" if row["frozen_return"] != ""
                                                else "NOT_ESTIMABLE")))
    write_csv(tables / "nominal_retention.csv", retention)
    alignment=[]
    pred_index={(r["task"],r["shift_family"],r["severity"],r["adaptation_seed"],r["contrast"],r["prediction_horizon"]):r["effect"]
                for r in prediction_effects}
    for row in control_effects:
        if row["evaluation_kind"] != "shifted" or row["contrast"] not in ("B-A","C-A","D-A"): continue
        key=(row["task"],row["shift_family"],row["severity"],row["adaptation_seed"],row["contrast"],3)
        delta_e=pred_index[key]
        alignment.append(dict(task=row["task"],shift_family=row["shift_family"],severity=row["severity"],
                              adaptation_seed=row["adaptation_seed"],contrast=row["contrast"],
                              delta_h3_mse=delta_e,delta_shifted_return=row["effect"],
                              category=("both_improve" if delta_e<0 and row["effect"]>0 else
                                        "prediction_only" if delta_e<0 else
                                        "control_only" if row["effect"]>0 else "neither")))
    write_csv(tables / "prediction_control_alignment.csv", alignment)
    candidates = select_candidates(control_summary, control_contrasts, prediction_contrasts)
    write_csv(tables / "candidate_conditions.csv", candidates)
    coverage=[]
    for task,spec in TASKS.items():
        for cell in CELLS:
            coverage.append(dict(task=task,objective_cell=cell,training_streams=len(spec["families"])*18,
                                 prediction_models=len(spec["families"])*18,
                                 prediction_seeds=len(spec["evaluation_seeds"]),
                                 shifted_models=len(spec["families"])*18,shifted_seeds=5,
                                 nominal_models=len(spec["families"])*18,nominal_seeds=5,
                                 final_snapshot_budget=spec["budget"],intermediate_snapshots=0,status="PASS"))
    write_csv(tables / "coverage.csv", coverage)
    provenance["canonical_hashes"]={p.name:sha256(p) for p in tables.glob('*.csv')}
    provenance["source_immutability"]="Inputs opened read-only; no raw path is an output path"
    (output/"provenance_audit.json").write_text(json.dumps(provenance,indent=2)+"\n")
    (output/"excluded_records.json").write_text(json.dumps(provenance["excluded"],indent=2)+"\n")
    plot_all(output, control_summary, prediction_summary, control_contrasts, control_streams,
             prediction_effects, control_effects, training, retention, coverage)
    report = make_report(provenance, control_summary, prediction_summary, control_contrasts,
                         prediction_contrasts, control_effects, prediction_effects, alignment,
                         retention, training, coverage, candidates)
    (output.parent/"STUDY_REPORT.md").write_text(report)
    return provenance


def select_candidates(control_summary, control_contrasts, prediction_contrasts) -> list[dict]:
    """Fixed transparent rules select follow-up cases, not confirmatory findings."""
    def annotate(row, reason):
        h3=next(r for r in prediction_contrasts if r["task"]==row["task"] and
                r["shift_family"]==row["shift_family"] and r["severity"]==row["severity"] and
                r["contrast"]==row["contrast"] and r["prediction_horizon"]==3)
        return dict(task=row["task"],shift_family=row["shift_family"],severity=row["severity"],
                    contrast=row["contrast"],mean_return_effect=row["mean"],return_seed_sd=row["adaptation_sd"],
                    positive_seeds=row["positive_seeds"],negative_seeds=row["negative_seeds"],
                    h3_mse_effect=h3["mean"],reason=reason)
    hc=[]
    for r in control_contrasts:
        if r["task"]!="halfcheetah" or r["evaluation_kind"]!="shifted" or r["severity"]==1 \
                or r["contrast"] not in ("B-A","C-A","D-A") or max(r["positive_seeds"],r["negative_seeds"])!=3:
            continue
        baseline=next(s["mean"] for s in control_summary if s["task"]=="halfcheetah" and
                      s["shift_family"]==r["shift_family"] and s["severity"]==r["severity"] and
                      s["objective_cell"]=="A" and s["evaluation_kind"]=="shifted")
        if abs(r["mean"])>=.01*abs(baseline): hc.append(r)
    hc.sort(key=lambda r:abs(r["mean"])/(r["adaptation_sd"]+1e-12),reverse=True)
    low=[r for r in control_contrasts if r["task"]=="reacher" and r["evaluation_kind"]=="shifted"
         and r["severity"]!=1 and r["contrast"]=="D-A"]
    low.sort(key=lambda r:abs(r["mean"]))
    return [annotate(hc[0],"Largest |return effect|/seed SD among nonnominal HalfCheetah primary contrasts with same sign in 3 seeds and >=1% of A return"),
            annotate(low[0],"Smallest absolute D-A shifted return effect among nonnominal Reacher conditions; low-effect comparison")]


def _lines(ax, rows, families, *, ylabel: str, title: str, log: bool = False, streams=()):
    palette={"A":"#4c78a8","B":"#f58518","C":"#54a24b","D":"#b279a2"}
    for cell,color in palette.items():
        for family in families:
            subset=sorted((r for r in rows if r["objective_cell"]==cell and r["shift_family"]==family),key=lambda x:x["severity"])
            if not subset: continue
            x=[r["severity"] for r in subset]; y=[r["mean"] for r in subset]
            for seed_index,seed in enumerate(TASKS[subset[0]["task"]]["adaptation_seeds"]):
                points=[r for r in streams if r["objective_cell"]==cell and r["shift_family"]==family
                        and r["adaptation_seed"]==seed]
                if points:
                    ax.scatter([r["severity"]+(.008*(seed_index-1)) for r in points],
                               [r["mean_value"] for r in points],color=color,s=10,alpha=.25,zorder=2)
            ax.plot(x,y,marker="o",lw=1.7,ms=4,color=color,alpha=.95,label=cell)
            ax.fill_between(x,[r["ci95_low"] for r in subset],[r["ci95_high"] for r in subset],color=color,alpha=.09)
    ax.set(title=title,xlabel="Physical multiplier",ylabel=ylabel)
    ax.axvline(1,color="#888888",ls=":",lw=.9)
    if log: ax.set_yscale("log")
    ax.grid(alpha=.18)


def plot_all(output, control_summary, prediction_summary, contrasts, control_streams,
             prediction_effects, control_effects, training, retention, coverage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":160,"savefig.dpi":220})
    figures=output/"figures"; figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(figures/name,bbox_inches="tight");fig.savefig(figures/name.replace(".png",".pdf"),bbox_inches="tight");plt.close(fig)
    for task,spec in TASKS.items():
        families=spec["families"]
        shifted=[r for r in control_summary if r["task"]==task and r["evaluation_kind"]=="shifted"]
        nominal=[r for r in control_summary if r["task"]==task and r["evaluation_kind"]=="nominal"]
        fig,axes=plt.subplots(1,len(families),figsize=(4.2*len(families),3.5),squeeze=False)
        for ax,family in zip(axes[0],families):
            _lines(ax,shifted,(family,),ylabel="Held-out episode return",title=family,
                   streams=[r for r in control_streams if r["task"]==task and r["evaluation_kind"]=="shifted"])
        axes[0][-1].legend(title="Objective cell",fontsize=8)
        fig.suptitle(f"{task}: final shifted return (3 adaptation seeds, 5 evaluation seeds)")
        save(fig,f"{task}_shifted_return.png")
        fig,axes=plt.subplots(1,len(families),figsize=(4.2*len(families),3.5),squeeze=False)
        for ax,family in zip(axes[0],families):
            _lines(ax,nominal,(family,),ylabel="Nominal episode return",title=family,
                   streams=[r for r in control_streams if r["task"]==task and r["evaluation_kind"]=="nominal"])
        axes[0][-1].legend(title="Objective cell",fontsize=8)
        fig.suptitle(f"{task}: nominal control after adaptation")
        save(fig,f"{task}_nominal_return.png")
        for labels,name in (("B-A C-A D-A".split(),"paired_contrasts"),
                            (("dynamics","critic_regime","interaction"),"factorial_effects")):
            fig,axes=plt.subplots(1,len(families),figsize=(4.2*len(families),3.5),squeeze=False)
            for ax,family in zip(axes[0],families):
                ax.axhline(0,color="black",lw=.8)
                for label in labels:
                    subset=sorted((r for r in contrasts if r["task"]==task and r["shift_family"]==family
                                   and r["evaluation_kind"]=="shifted" and r["contrast"]==label),key=lambda x:x["severity"])
                    ax.errorbar([r["severity"] for r in subset],[r["mean"] for r in subset],
                                yerr=[[r["mean"]-r["ci95_low"] for r in subset],[r["ci95_high"]-r["mean"] for r in subset]],
                                marker="o",ms=3,lw=1,capsize=2,label=label)
                ax.set(title=family,xlabel="Physical multiplier",ylabel="Paired return difference");ax.grid(alpha=.15)
            axes[0][-1].legend(fontsize=8);fig.suptitle(f"{task}: {name.replace('_',' ')} (exploratory t interval, n=3)")
            save(fig,f"{task}_{name}.png")
        fig,axes=plt.subplots(1,len(families),figsize=(4.2*len(families),3.5),squeeze=False)
        colors={"A":"#4c78a8","B":"#f58518","C":"#54a24b","D":"#b279a2"}
        for ax,family in zip(axes[0],families):
            for cell,color in colors.items():
                for h,style in ((1,"-"),(2,"--"),(3,":")):
                    subset=sorted((r for r in prediction_summary if r["task"]==task and r["shift_family"]==family
                                   and r["objective_cell"]==cell and r["prediction_horizon"]==h),key=lambda x:x["severity"])
                    ax.plot([r["severity"] for r in subset],[r["mean"] for r in subset],marker="o",ms=2,
                            color=color,ls=style,lw=1.2,label=f"{cell} H{h}")
            ax.set(title=family,xlabel="Physical multiplier",ylabel="Latent endpoint MSE",yscale="log");ax.grid(alpha=.15)
        axes[0][-1].legend(ncol=3,fontsize=6);fig.suptitle(f"{task}: held-out prediction horizons")
        save(fig,f"{task}_prediction_horizons.png")
        fig,axes=plt.subplots(1,len(families),figsize=(4.2*len(families),3.5),squeeze=False)
        p={(r["task"],r["shift_family"],r["severity"],r["adaptation_seed"],r["contrast"]):r["effect"]
           for r in prediction_effects if r["prediction_horizon"]==3}
        for ax,family in zip(axes[0],families):
            for label,marker in (("B-A","o"),("C-A","s"),("D-A","^")):
                rows=[r for r in control_effects if r["task"]==task and r["shift_family"]==family
                      and r["evaluation_kind"]=="shifted" and r["contrast"]==label]
                ax.scatter([p[(task,family,r["severity"],r["adaptation_seed"],label)] for r in rows],
                           [r["effect"] for r in rows],s=22,alpha=.65,marker=marker,label=label)
            ax.axhline(0,color="black",lw=.7);ax.axvline(0,color="black",lw=.7)
            ax.set(title=family,xlabel="Paired H3 MSE difference (lower better)",ylabel="Paired shifted return difference (higher better)");ax.grid(alpha=.15)
        axes[0][-1].legend(fontsize=8);fig.suptitle(f"{task}: prediction/control contrasts (descriptive)")
        save(fig,f"{task}_prediction_control.png")
        fig,axes=plt.subplots(1,len(families),figsize=(4.2*len(families),3.5),squeeze=False)
        for ax,family in zip(axes[0],families):
            matrix=[]
            for label in ("B-A","C-A","D-A"):
                matrix.append([next(r["mean"] for r in contrasts if r["task"]==task and r["shift_family"]==family
                                    and r["evaluation_kind"]=="shifted" and r["contrast"]==label and r["severity"]==s)
                               for s in SEVERITIES])
            vmax=max(abs(v) for line in matrix for v in line) or 1
            im=ax.imshow(matrix,aspect="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax)
            ax.set(title=family,xticks=range(6),xticklabels=[str(s) for s in SEVERITIES],
                   yticks=range(3),yticklabels=["B−A","C−A","D−A"],xlabel="Physical multiplier")
            fig.colorbar(im,ax=ax,shrink=.75,label="Return difference")
        fig.suptitle(f"{task}: severity sensitivity of paired effects")
        save(fig,f"{task}_severity_effects.png")
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for column,task in enumerate(TASKS):
        ax=axes[0,column]
        values=[r for r in training if r["task"]==task]
        for col,label in (("dynamics_steps","Dynamics"),("critic_steps","Critic")):
            ax.plot(list(CELLS),[mean(r[col] for r in values if r["objective_cell"]==c) for c in CELLS],marker="o",label=label)
        ax.set(title=task,xlabel="Objective cell",ylabel="Optimizer steps per stream",
               ylim=(0,max(r["dynamics_steps"] for r in values)*1.15));ax.legend()
        wall=axes[1,column]
        wall.bar(list(CELLS),[mean(r["update_wall_seconds"] for r in values if r["objective_cell"]==c) for c in CELLS],
                 color=["#4c78a8","#f58518","#54a24b","#b279a2"])
        wall.set(xlabel="Objective cell",ylabel="Recorded update wall time (s)")
    fig.suptitle("Final adaptation budget and observed update time (shared load uncontrolled)")
    save(fig,"adaptation_updates.png")
    fig,ax=plt.subplots(figsize=(7,3.7))
    positions=range(len(coverage));ax.bar(positions,[r["training_streams"] for r in coverage],label="Training streams")
    ax.set(xticks=list(positions),xticklabels=[r["task"][:2].upper()+" "+r["objective_cell"] for r in coverage],ylabel="Verified models",title="Complete 2×2 training and evaluation coverage")
    ax.text(.01,.95,"Prediction, shifted and nominal: every final model evaluated",transform=ax.transAxes,va="top")
    save(fig,"coverage.png")


def make_report(provenance, control_summary, prediction_summary, control_contrasts,
                prediction_contrasts, control_effects, prediction_effects, alignment,
                retention, training, coverage, candidates):
    lines=["# Action-conditioned world-model adaptation under physical dynamics shifts", "",
           "## Current completed online 2×2 study", "",
           "This is the authoritative study report. Derived tables, figures, and audit records are in `online_2x2/`. "
           "Historical frozen, dynamics-only, dynamics-Q, and joint studies remain separate prior experiments; "
           "their original evidence is retained in `evidence/` and `SOURCE_PROVENANCE.json`. "
           "They are not cells of this online 2×2 analysis. Matched-replay 2×2: NOT_RUN.", "",
           "## Evidence and scope", "",
           "VERIFIED RESULT: 432 final adaptation streams passed source, checkpoint, snapshot-byte, identity, budget, and CSV-hash checks. "
           "HalfCheetah has 144 streams; Reacher has 288. The canonical prediction table has three horizon records per evaluation seed, "
           "which are repeated metrics from the same held-out sequence bank, not three independent observations.", "",
           "HalfCheetah prediction used 20 held-out seeds per model. Reacher prediction and both tasks' shifted/nominal control used five. "
           "The experimental unit is the adaptation stream; evaluation seeds are repeated measurements. "
           "Each cell × physical condition has only three adaptation seeds. Only final snapshots exist (3000 and 10000 transitions). "
           "Recovery curves and AUC: NOT_AVAILABLE.", "",
           f"Verified nominal checkpoint SHA-256: HalfCheetah `{provenance['checkpoint_sha256']['halfcheetah']}`; "
           f"Reacher `{provenance['checkpoint_sha256']['reacher']}`. "
           f"Verified held-out prediction bank files: {provenance['verified_prediction_banks']}. "
           "The analysis excludes pilot/interrupted folders; no expected full-study row was excluded.", "",
           "## Experimental design and estimands", "",
           "A: one-step/replay Q; B: one-step/imagined multi-position Q; C: multi-step/replay Q; D: multi-step/imagined multi-position Q. "
           "The critic factor jointly changes latent source and supervised temporal positions. All cells update Q. "
           "Within each task, shift family, severity, and adaptation seed, evaluation seeds are averaged first; paired cell effects are then calculated. "
           "Summary tables include exploratory t(2) intervals and percentile bootstrap intervals over three whole adaptation streams "
           "(2000 draws, fixed seed 20261202); paired effects are formed before resampling. With n=3 the bootstrap has very limited support "
           "and neither interval establishes robust significance. "
           "The paired seed identifies a matched experimental protocol, not identical stochastic trajectories.", "",
           "## Task-wide descriptive results", "",
           "Task-wide means below average all physical conditions and adaptation streams equally. They are descriptive, not a pooled independent-sample test.", "",
           "| Task | Cell | Shifted return | Nominal return | H1 MSE | H2 MSE | H3 MSE |", "|---|---|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        for cell in CELLS:
            def avg(rows,kind,h=""):
                return mean(r["mean"] for r in rows if r["task"]==task and r["objective_cell"]==cell
                            and r["evaluation_kind"]==kind and r["prediction_horizon"]==h)
            lines.append(f"| {task} | {cell} | {avg(control_summary,'shifted'):.6g} | {avg(control_summary,'nominal'):.6g} | "
                         f"{avg(prediction_summary,'prediction',1):.6g} | {avg(prediction_summary,'prediction',2):.6g} | "
                         f"{avg(prediction_summary,'prediction',3):.6g} |")
    lines += ["", "## Matched objective and factorial effects", "",
              "Effects are computed within condition and adaptation seed before averaging. Positive return differences favor the first named cell. "
              "Negative MSE differences favor the first named cell. Full severity-level estimates, seed signs, and exploratory intervals are in the tables.", "",
              "| Task | Shifted B−A | C−A | D−A | Dynamics effect | Critic-regime effect | Interaction |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        def effect(label):
            return mean(r["mean"] for r in control_contrasts if r["task"]==task and r["evaluation_kind"]=="shifted" and r["contrast"]==label)
        lines.append(f"| {task} | {effect('B-A'):.6g} | {effect('C-A'):.6g} | {effect('D-A'):.6g} | "
                     f"{effect('dynamics'):.6g} | {effect('critic_regime'):.6g} | {effect('interaction'):.6g} |")
    lines += ["", "## Shift-family results", "",
              "Each entry below averages six physical multipliers (including nominal severity 1.0); consult the severity tables and figures "
              "for condition-level effects. Reacher differences are small on its observed return scale.", "",
              "| Task | Shift family | A return | B return | C return | D return | H3 A | H3 D |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task,spec in TASKS.items():
        for family in spec["families"]:
            def family_mean(rows,cell,kind,h=""):
                return mean(r["mean"] for r in rows if r["task"]==task and r["shift_family"]==family
                            and r["objective_cell"]==cell and r["evaluation_kind"]==kind and r["prediction_horizon"]==h)
            lines.append(f"| {task} | {family} | " + " | ".join(f"{family_mean(control_summary,c,'shifted'):.6g}" for c in CELLS)
                         + f" | {family_mean(prediction_summary,'A','prediction',3):.6g} | "
                         f"{family_mean(prediction_summary,'D','prediction',3):.6g} |")
    lines += [""]
    for task in TASKS:
        primary=[r for r in control_contrasts if r["task"]==task and r["evaluation_kind"]=="shifted"
                 and r["contrast"] in ("B-A","C-A","D-A")]
        consistent=sum(max(r["positive_seeds"],r["negative_seeds"])==3 for r in primary)
        intervals=sum(r["ci95_low"]>0 or r["ci95_high"]<0 for r in primary)
        lines.append(f"{task}: {consistent}/{len(primary)} primary condition contrasts share a sign across all three adaptation seeds; "
                     f"{intervals}/{len(primary)} exploratory t intervals exclude zero. These are multiple exploratory comparisons, "
                     "not adjusted confirmatory findings.")
    lines += ["", "## Experimental contrast interpretation", ""]
    lines += ["The dynamics main effect is ((C−A)+(D−B))/2; the critic-regime main effect is ((B−A)+(D−C))/2; "
              "the interaction is D−C−B+A. These controlled objective assignments support effects of the *objective choices* under the protocol, "
              "not identification of their internal causal mechanisms.", "",
              "## Nominal retention", ""]
    for task in TASKS:
        sample=[r for r in retention if r["task"]==task]
        if task=="halfcheetah":
            lines.append(f"HalfCheetah: the selected evaluator records a protocol-matched frozen nominal return for each row. "
                         f"The adapted-minus-frozen nominal difference averaged {mean(r['retention_delta'] for r in sample):.6g} return units "
                         "across the observed conditions. See `online_2x2/tables/nominal_retention.csv` for each seed. A negative value is degradation, "
                         "not by itself proof of catastrophic forgetting.")
        else:
            lines.append("Reacher: adapted nominal returns are verified, but the five-seed evaluator did not record a "
                         "protocol-matched frozen nominal return. Absolute retention contrast: NOT_ESTIMABLE.")
    lines += ["", "## Prediction–control alignment", "",
              "The seed-level H3 MSE and shifted-return differences are paired for B−A, C−A, D−A. "
              "The four sign categories in `online_2x2/tables/prediction_control_alignment.csv` are descriptive only; very small changes are not treated as meaningful. "
              "Prediction error can change through dynamics learning while realized return also depends on the Q regime, planner coupling, "
              "online visitation, reward/value approximation, evaluation noise, and physical feasibility. These records cannot identify which channel caused a return change.", "",
              "## Compute and limits", ""]
    for task in TASKS:
        for cell in CELLS:
            rows=[r for r in training if r["task"]==task and r["objective_cell"]==cell]
            lines.append(f"- {task} {cell}: {rows[0]['adaptation_budget']} real transitions; "
                         f"{mean(r['dynamics_steps'] for r in rows):.0f} dynamics and {mean(r['critic_steps'] for r in rows):.0f} critic steps; "
                         f"mean recorded update time {mean(r['update_wall_seconds'] for r in rows):.3g}s and total run time "
                         f"{mean(r['adaptation_wall_seconds'] for r in rows):.3g}s. Shared GPU/load prevents controlled hardware-efficiency claims.")
    lines += ["", "Supervised temporal position counts are not consistently persisted in leaf completion records; a measured compute comparison by position is NOT_ESTIMABLE. "
              "Severity-specific contrasts are exploratory across many comparisons. A nonsignificant or near-zero difference does not establish equivalence. "
              "HalfCheetah and Reacher rewards and latent MSE scales are not directly comparable. Severity 1.0 is the nominal physical setting. "
              "There are no intermediate model snapshots, so this dataset cannot support recovery-versus-transition plots or recovery AUC.", "",
              "## Candidate conditions for functional intervention", "",
              "These are selected by the deterministic rules in `select_candidates`, using only completed nonnominal conditions. "
              "Selection is for a follow-up experiment and does not confirm general superiority.", "",
              "| Task | Condition | Contrast | Return effect | H3 MSE effect | Seed signs |", "|---|---|---|---:|---:|---|"]
    for row in candidates:
        lines.append(f"| {row['task']} | {row['shift_family']} × {row['severity']:g} | {row['contrast']} | "
                     f"{row['mean_return_effect']:.6g} | {row['h3_mse_effect']:.6g} | "
                     f"+{row['positive_seeds']}/−{row['negative_seeds']} |")
    lines += ["", "The HalfCheetah case has a visible same-sign return pattern, but its interval remains exploratory with n=3. "
              "The Reacher case is deliberately near zero and can test whether functional changes exist without a meaningful return separation.", "",
              "## Theory and next intervention", "",
              "Value equivalence asks whether a learned representation/model preserves decision values even when prediction errors differ. "
              "Simulation-lemma style bounds relate model error to return under assumptions absent from these logged aggregates. "
              "The performance-difference lemma relates policy return differences to advantages under policy visitation; true Q and advantage "
              "are not measured here. The executed controller is an MPC policy using the learned world model and critic, so predictive MSE "
              "alone is insufficient to establish closed-loop benefit. A follow-up should fix evaluation states and planner randomness, "
              "intervene on model/critic components, and measure proposed versus executed actions. This is a FUTURE EXPERIMENT, not an observed mechanism.", "",
              "## Figures and reproducibility", "",
              "The `online_2x2/figures/` directory contains task-separated shifted return, nominal return, paired contrasts, factorial effects, "
              "prediction horizons, prediction–control alignment, and severity sensitivity (PNG and PDF), plus update and coverage figures. "
              "The `online_2x2/provenance_audit.json` file records source and derived-table hashes. Raw inputs were read only.", "",
              "| Task | Final return | Paired effects | Factorial | Prediction | Alignment | Nominal | Severity |", "|---|---|---|---|---|---|---|---|"]
    for task in TASKS:
        links=[]
        for name,label in (("shifted_return","Return"),("paired_contrasts","Contrasts"),
                           ("factorial_effects","Factorial"),("prediction_horizons","Horizons"),
                           ("prediction_control","Alignment"),("nominal_return","Nominal"),
                           ("severity_effects","Severity")):
            links.append(f"[{label}](online_2x2/figures/{task}_{name}.png)")
        lines.append(f"| {task} | " + " | ".join(links) + " |")
    lines += ["", "[Update budget](online_2x2/figures/adaptation_updates.png) · [Coverage](online_2x2/figures/coverage.png)", ""]
    lines += ["## Reproduction", "", "From the repository root, using a Python environment with NumPy and Matplotlib:", "",
              "```bash", "python experiments/nsgym/scripts/analyze_online_objective_matrix.py --verify-only",
              "python experiments/nsgym/scripts/analyze_online_objective_matrix.py", "python -m unittest tests/test_research_online_matrix_analysis.py", "```", "",
              "The verify-only command hashes all completed snapshots, prediction banks, CSVs, source files, and nominal checkpoints; "
              "it writes no report. The analysis command writes only under this report directory. "
              "Original experiment trees are read only.", ""]
    return "\n".join(lines)

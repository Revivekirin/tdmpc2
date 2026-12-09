"""Read-only integration of saved P3, P4-A/B and P5-A measurements."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics as stats
from collections import defaultdict
from html import escape
from pathlib import Path


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def mean(values):
    values = [x for x in values if x is not None and math.isfinite(x)]
    return stats.mean(values) if values else None


def sd(values):
    values = [x for x in values if x is not None and math.isfinite(x)]
    return stats.stdev(values) if len(values) > 1 else None


def condition(parameter, severity):
    if parameter == "nominal":
        return "nominal"
    return f"{parameter}-k{float(severity):g}"


def condition_token(token):
    if token == "nominal":
        return token
    parameter, severity = token.rsplit("-k", 1)
    return condition(parameter, severity.replace("p", "."))


def evaluation_condition(text):
    value = json.loads(text)
    return "nominal" if value["mode"] == "nominal" else condition(value["parameter"], value["severity"])


def family(method):
    return method.replace("-SAM", "").replace("-Adam", "")


def method_parts(method):
    core, optimizer = method.split("-", 1)
    return ("multi" if core.endswith("H") else "one", "DQ" if core.startswith("DQ") else "D", optimizer)


def key(row):
    return (row["snapshot_sha256"], row["bank_sha256"])


def aggregate_control(rows):
    """Average evaluation seeds inside each independently trained checkpoint."""
    by = defaultdict(list)
    frozen_by = {}
    for row in rows:
        row = dict(row)
        row["evaluation_condition"] = evaluation_condition(row["evaluation_environment"])
        by[(row["experiment"], row["comparison_group"], row["method"],
            row["adaptation_seed"], row["environment_steps"],
            row["evaluation_condition"], row["snapshot_sha256"])].append(row)
        if row["method"] == "Frozen":
            frozen_by[(row["evaluation_condition"], row["evaluation_seed"])] = number(row["episode_return"])
    result = []
    for group, items in sorted(by.items()):
        experiment, comparison, method, seed, step, eval_cond, sha = group
        values = [number(x["episode_return"]) for x in items]
        paired = [number(x["episode_return"]) - frozen_by[(eval_cond, x["evaluation_seed"])]
                  for x in items if (eval_cond, x["evaluation_seed"]) in frozen_by]
        frozen_mean = mean([frozen_by[(eval_cond, x["evaluation_seed"])] for x in items
                            if (eval_cond, x["evaluation_seed"]) in frozen_by])
        result.append(dict(experiment=experiment, comparison_group=comparison, method=method,
                           adaptation_seed=seed, environment_steps=step, evaluation_condition=eval_cond,
                           snapshot_sha256=sha, training_condition=condition(items[0]["shift_parameter"], items[0]["shift_value"]),
                           training_radius=items[0]["radius"], mean_return=mean(values),
                           evaluation_seed_sd=sd(values), evaluation_seed_count=len(values),
                           frozen_mean_return=frozen_mean,
                           frozen_relative_improvement=mean(paired),
                           frozen_relative_fraction=(mean(paired) / abs(frozen_mean) if frozen_mean else None)))
    return result, frozen_by


def make_control_tables(control, frozen_by):
    final = [x for x in control if x["environment_steps"] == "10000"]
    groups = defaultdict(list)
    for row in final:
        groups[(row["experiment"], row["training_condition"], row["evaluation_condition"], row["method"], row["training_radius"])].append(row)
    comparisons = []
    for fields, rows in sorted(groups.items()):
        vals = [x["mean_return"] for x in rows]
        improv = [x["frozen_relative_improvement"] for x in rows]
        comparisons.append(dict(zip(("experiment", "training_condition", "evaluation_condition", "method", "training_radius"), fields),
                                mean_return=mean(vals), adaptation_seed_sd=sd(vals), adaptation_seed_count=len(rows),
                                frozen_relative_improvement=mean(improv),
                                frozen_relative_fraction=mean([x["frozen_relative_fraction"] for x in rows]),
                                evaluation_seeds_per_adaptation=min(x["evaluation_seed_count"] for x in rows)))
    lookup = {(x["experiment"], x["training_condition"], x["evaluation_condition"], x["adaptation_seed"], x["method"]): x for x in final}
    paired = []
    contrasts = [
        ("SAM_minus_Adam", "D1-SAM", "D1-Adam"), ("SAM_minus_Adam", "DQ1-SAM", "DQ1-Adam"),
        ("SAM_minus_Adam", "DH-SAM", "DH-Adam"), ("SAM_minus_Adam", "DQH-SAM", "DQH-Adam"),
        ("multi_minus_one", "DH-Adam", "D1-Adam"), ("multi_minus_one", "DH-SAM", "D1-SAM"),
        ("multi_minus_one", "DQH-Adam", "DQ1-Adam"), ("multi_minus_one", "DQH-SAM", "DQ1-SAM"),
        ("DQ_minus_D", "DQ1-Adam", "D1-Adam"), ("DQ_minus_D", "DQ1-SAM", "D1-SAM"),
        ("DQ_minus_D", "DQH-Adam", "DH-Adam"), ("DQ_minus_D", "DQH-SAM", "DH-SAM")]
    bases = sorted({k[:4] for k in lookup if k[0] == "e2-shifted"})
    factorial = []
    for base in bases:
        vals = {m: lookup[(*base, m)]["mean_return"] for m in
                ("D1-Adam", "D1-SAM", "DQ1-Adam", "DQ1-SAM", "DH-Adam", "DH-SAM", "DQH-Adam", "DQH-SAM")
                if (*base, m) in lookup}
        for kind, left, right in contrasts:
            if left in vals and right in vals:
                paired.append(dict(experiment=base[0], training_condition=base[1], evaluation_condition=base[2],
                                   adaptation_seed=base[3], contrast=kind, first_method=right, second_method=left,
                                   first_return=vals[right], second_return=vals[left], second_minus_first=vals[left]-vals[right]))
        if len(vals) == 8:
            z = {(method_parts(m)): v for m, v in vals.items()}
            for axis in ("horizon", "q", "sam", "horizon_x_q", "horizon_x_sam", "q_x_sam", "horizon_x_q_x_sam"):
                weight = []
                for (h, q, o), v in z.items():
                    signs = {"horizon": 1 if h == "multi" else -1,
                             "q": 1 if q == "DQ" else -1, "sam": 1 if o == "SAM" else -1}
                    sign = math.prod(signs[a] for a in axis.split("_x_"))
                    weight.append(sign*v)
                factorial.append(dict(training_condition=base[1], evaluation_condition=base[2], adaptation_seed=base[3],
                                      effect=axis, contrast=2*sum(weight)/8, complete_cells=8))
    radius = [x for x in final if x["experiment"] in ("e2-shifted", "e4-sam-radius")
              and x["training_condition"] in ("torso_mass-k1.5", "bthigh_damping-k0.5")
              and (x["experiment"] == "e4-sam-radius" or x["method"] in ("D1-SAM", "D1-Adam"))]
    return final, comparisons, paired, factorial, radius


def make_geometry(rows):
    out = []
    for row in rows:
        r = dict(row)
        base = number(r["baseline_gradient_norm_squared"])
        s0 = number(r["zeroth_order_sharpness_estimate"])
        s1 = number(r["first_order_sharpness_estimate"])
        eigen = number(r["max_positive_hessian_eigenvalue"])
        residual = number(r["max_eigen_residual_estimate"])
        r.update(negative_s0=s0 < 0, hessian_relative_residual=residual/(abs(eigen)+1e-12),
                 s1_minus_gradient_norm_squared=s1-base, s1_over_gradient_norm_squared=s1/(base+1e-12),
                 evaluation_radius=r["radius"], training_radius=(0.01 if r["method"].endswith("SAM") else 0.0),
                 geometry_scope="10 transitions; 3 Lanczos iterations; 4 search directions")
        out.append(r)
    return out


def make_propagation(steps, jacobians, geometry, control):
    jac = defaultdict(list)
    for r in jacobians:
        jac[(key(r), r["start"])].append(number(r["sampled_jacobian_spectral_norm"]))
    geo = {key(r): r for r in geometry if r["radius"] == "0.01"}
    ctl = defaultdict(list)
    for r in control:
        ctl[(r["snapshot_sha256"], r["evaluation_condition"])].append(r)
    by = defaultdict(list)
    for r in steps:
        by[(r["job_id"], r["horizon"])].append(r)
    integrated, bound, secant = [], [], []
    for (job, horizon), windows in sorted(by.items()):
        first = windows[0]
        k = key(first)
        train, bank = first["training_condition"], first["bank_condition"]
        g = geo.get(k)
        c = next((x for x in ctl.get((first["snapshot_sha256"], bank), [])
                  if x["adaptation_seed"] == first["adaptation_seed"]), None)
        v = lambda name: [number(x[name]) for x in windows]
        errors = v("rollout_error_l2")
        triangle = [number(x["rollout_error_l2"])+number(x["triangle_slack"]) for x in windows]
        sampled = [number(x["rollout_error_l2"])+number(x["sampled_k_bound_slack"]) for x in windows]
        gains = v("empirical_secant_gain")
        common = dict(job_id=job, method=first["method"], adaptation_seed=first["adaptation_seed"],
                      environment_steps=first["environment_steps"], training_condition=train, bank_condition=bank,
                      snapshot_sha256=k[0], bank_sha256=k[1], bank_seed=first["bank_seed"], horizon=horizon,
                      window_count=len(windows))
        row = dict(common, teacher_forced_mse=mean(v("teacher_forced_mse")),
                   rollout_mse=mean(v("rollout_mse")), teacher_forced_l2=mean(v("teacher_forced_l2")),
                   rollout_error_l2=mean(errors), dynamics_induced_l2=mean(v("dynamics_induced_l2")),
                   empirical_secant_gain=mean(gains), sampled_jacobian_spectral_norm=mean([mean(jac.get((k,x["start"]), [])) for x in windows]),
                   control_mean_return=c["mean_return"] if c else None,
                   control_evaluation_seed_count=c["evaluation_seed_count"] if c else 0,
                   geometry_evaluation_radius=g["radius"] if g else None,
                   geometry_base_loss=number(g["base_prediction_loss"]) if g else None,
                   hessian_positive_eigenvalue=number(g["max_positive_hessian_eigenvalue"]) if g else None,
                   geometry_s0=number(g["zeroth_order_sharpness_estimate"]) if g else None,
                   geometry_s1=number(g["first_order_sharpness_estimate"]) if g else None)
        integrated.append(row)
        bound.append(dict(common, actual_error_l2=mean(errors), triangle_bound_l2=mean(triangle),
                          sampled_jacobian_estimated_bound_l2=mean(sampled),
                          actual_over_triangle_bound=mean([a/b for a,b in zip(errors,triangle) if b>0]),
                          actual_over_sampled_bound=mean([a/b for a,b in zip(errors,sampled) if b>0]),
                          triangle_violations=sum(number(x["triangle_slack"]) < -1e-5 for x in windows),
                          sampled_bound_violations=sum(x["sampled_k_bound_violated"] == "True" for x in windows),
                          mean_triangle_slack=mean(v("triangle_slack")),
                          mean_sampled_slack=mean(v("sampled_k_bound_slack")),
                          bound_type="sampled local Jacobian estimate, not certified"))
        nonzero = [x for x in gains if x is not None]
        secant.append(dict(common, gain_mean=mean(nonzero), gain_median=stats.median(nonzero) if nonzero else None,
                           gain_sd=sd(nonzero), gain_above_one_fraction=sum(x>1 for x in nonzero)/len(nonzero) if nonzero else None,
                           gain_valid_windows=len(nonzero)))
    return integrated, bound, secant


def make_horizon_tables(integrated):
    frozen = {(r["bank_condition"], int(r["horizon"])): r for r in integrated if r["method"] == "Frozen"}
    horizon = []
    for r in integrated:
        row = dict(r)
        baseline = frozen.get((r["bank_condition"], int(r["horizon"])))
        row["frozen_rollout_mse"] = baseline["rollout_mse"] if baseline else None
        row["frozen_relative_mse_change"] = (r["rollout_mse"] / baseline["rollout_mse"]-1
                                             if baseline and baseline["rollout_mse"] else None)
        row["autoregressive_over_teacher_forced_mse"] = (r["rollout_mse"] / r["teacher_forced_mse"]
                                                           if r["teacher_forced_mse"] else None)
        horizon.append(row)
    lookup = {(r["training_condition"], r["bank_condition"], r["adaptation_seed"],
               r["environment_steps"], int(r["horizon"]), r["method"]): r for r in horizon}
    pairs = []
    contrasts = [("SAM_minus_Adam", "D1-SAM", "D1-Adam"), ("SAM_minus_Adam", "DH-SAM", "DH-Adam"),
                 ("SAM_minus_Adam", "DQ1-SAM", "DQ1-Adam"), ("SAM_minus_Adam", "DQH-SAM", "DQH-Adam"),
                 ("multi_over_one", "DH-Adam", "D1-Adam"), ("multi_over_one", "DH-SAM", "D1-SAM"),
                 ("multi_over_one", "DQH-Adam", "DQ1-Adam"), ("multi_over_one", "DQH-SAM", "DQ1-SAM"),
                 ("DQ_minus_D", "DQ1-Adam", "D1-Adam"), ("DQ_minus_D", "DQ1-SAM", "D1-SAM"),
                 ("DQ_minus_D", "DQH-Adam", "DH-Adam"), ("DQ_minus_D", "DQH-SAM", "DH-SAM")]
    for base in sorted({k[:5] for k in lookup if k[4] >= 1 and k[2] != "0"}):
        for kind, second, first in contrasts:
            a, b = lookup.get((*base, first)), lookup.get((*base, second))
            if a and b and a["bank_sha256"] == b["bank_sha256"]:
                pairs.append(dict(training_condition=base[0], bank_condition=base[1], adaptation_seed=base[2],
                                  environment_steps=base[3], horizon=base[4], contrast=kind,
                                  first_method=first, second_method=second, first_mse=a["rollout_mse"],
                                  second_mse=b["rollout_mse"], second_minus_first=b["rollout_mse"]-a["rollout_mse"],
                                  second_over_first=b["rollout_mse"]/a["rollout_mse"] if a["rollout_mse"] else None,
                                  bank_sha256=a["bank_sha256"]))
    return horizon, pairs


def make_training(p3_roots):
    """Stream P3 logs; only observed 100-step/episode and optimizer records are emitted."""
    files = {}
    for root in p3_roots:
        root = Path(root)
        for path in root.glob("runs/**/optimizer_updates.jsonl"):
            rel = path.relative_to(root / "runs")
            run_id = "/".join(rel.parts[:4])
            files[run_id] = path
    training, updates, coverage, prediction_monitor = [], [], [], []
    for run_id, path in sorted(files.items()):
        experiment, method, cond, radius_seed = run_id.split("/")
        run = path.parent
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest.get("source_dirty"):
            raise ValueError(f"Dirty P3 source: {run}")
        seed = radius_seed.rsplit("seed", 1)[-1]
        common = dict(run_id=run_id, experiment=experiment, method=method,
                      training_condition=condition_token(cond),
                      adaptation_seed=seed, training_radius=number(radius_seed.split("-seed")[0][1:].replace("p", ".")),
                      source_revision=manifest.get("source_revision"))
        env_file = run / ("environment_steps.jsonl" if (run / "environment_steps.jsonl").is_file() else "training.jsonl")
        env_count = 0
        if env_file.is_file():
            with env_file.open() as stream:
                for line in stream:
                    r = json.loads(line)
                    step = int(r.get("environment_step", r.get("global_step", r.get("adaptation_steps", 0))))
                    env_count += 1
                    if step % 100 == 0 or r.get("terminated") or r.get("truncated"):
                        training.append(dict(common, environment_steps=step, reward=r.get("actual_reward", r.get("reward")),
                                             episode_return_so_far=r.get("cumulative_episode_return", r.get("episode_return_so_far")),
                                             episode_id=r.get("episode_id", r.get("episode")),
                                             dynamics_optimizer_steps=r.get("dynamics_optimizer_step", r.get("dynamics_steps", r.get("gradient_updates"))),
                                             q_optimizer_steps=r.get("q_optimizer_step", r.get("q_steps", 0)),
                                             replay_size=r.get("replay_size"), runtime_seconds=r.get("runtime_seconds", r.get("wall_seconds")),
                                             terminated=r.get("terminated"), truncated=r.get("truncated"),
                                             source_file=env_file.name))
        n_updates = 0
        backward_total = 0
        sampled_total = 0
        runtime_total = 0.0
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                n_updates += 1
                backward_total += int(r.get("backward_count") or 0)
                sampled_total += int(r.get("valid_real_transitions") or 0)
                runtime_total += float(r.get("optimizer_runtime_seconds") or 0) + float(r.get("q_optimizer_runtime_seconds") or 0)
                updates.append(dict(common, environment_steps=r.get("environment_step"),
                                    dynamics_optimizer_steps=r.get("dynamics_optimizer_step"),
                                    q_optimizer_steps=r.get("q_optimizer_step"),
                                    dynamics_loss=r.get("dynamics_loss"), q_loss=r.get("q_loss"),
                                    dynamics_raw_gradient_norm=r.get("dynamics_raw_gradient_norm"),
                                    q_raw_gradient_norm=r.get("q_raw_gradient_norm"),
                                    dynamics_postclip_gradient_norm=r.get("dynamics_postclip_gradient_norm"),
                                    dynamics_parameter_update_norm=r.get("dynamics_parameter_update_norm"),
                                    dynamics_displacement_from_initial=r.get("dynamics_displacement_from_initial"),
                                    q_parameter_update_norm=r.get("q_parameter_update_norm"),
                                    sam_gradient_cosine=r.get("sam_gradient_cosine"),
                                    sam_perturbation_norm=r.get("sam_perturbation_norm"),
                                    backward_count=r.get("backward_count"), cumulative_backward_count=backward_total,
                                    valid_real_transitions=r.get("valid_real_transitions"),
                                    cumulative_sampled_transitions=sampled_total,
                                    optimizer_runtime_seconds=r.get("optimizer_runtime_seconds"),
                                    q_optimizer_runtime_seconds=r.get("q_optimizer_runtime_seconds"),
                                    cumulative_optimizer_runtime_seconds=runtime_total))
        prediction_file=run/"training_prediction.csv"
        prediction_count=0
        if prediction_file.is_file():
            for record in read_csv(prediction_file):
                prediction_monitor.append(dict(common, **record))
                prediction_count+=1
        coverage.append(dict(common, environment_records=env_count, optimizer_records=n_updates,
                             environment_log_present=env_file.is_file(), optimizer_log_present=True,
                             prediction_monitor_records=prediction_count))
    return training, updates, coverage, prediction_monitor


def make_mismatch(paired_control, horizon, geometry):
    pred = {(r["training_condition"], r["bank_condition"], r["adaptation_seed"], r["method"]): r
            for r in horizon if r["environment_steps"] == "10000" and int(r["horizon"]) == 3}
    geom = {(r["training_condition"], r["bank_condition"], r["adaptation_seed"], r["method"]): r
            for r in geometry if r["radius"] == "0.01"}
    result = []
    for c in paired_control:
        if c["contrast"] != "SAM_minus_Adam" or c["evaluation_condition"] != c["training_condition"]:
            continue
        k = (c["training_condition"], c["evaluation_condition"], c["adaptation_seed"])
        p0,p1 = pred.get((*k,c["first_method"])),pred.get((*k,c["second_method"]))
        g0,g1 = geom.get((*k,c["first_method"])),geom.get((*k,c["second_method"]))
        if not p0 or not p1 or not g0 or not g1:
            continue
        dh = number(g1["max_positive_hessian_eigenvalue"])-number(g0["max_positive_hessian_eigenvalue"])
        dp = p1["rollout_mse"]-p0["rollout_mse"]
        dr = c["second_minus_first"]
        if not ((dh<0 and dr<0) or (dp<0 and dr<0)):
            continue
        result.append(dict(training_condition=k[0], adaptation_seed=k[2], first_method=c["first_method"],
                           second_method=c["second_method"], hessian_change=dh, h3_mse_change=dp,
                           return_change=dr, curvature_lower_but_return_lower=dh<0 and dr<0,
                           prediction_better_but_return_lower=dp<0 and dr<0,
                           bank_sha256=p0["bank_sha256"], first_snapshot_sha256=p0["snapshot_sha256"],
                           second_snapshot_sha256=p1["snapshot_sha256"]))
    return result


COLORS = ("#176b88", "#bf5a36", "#5b8d54", "#8562a4", "#a98427", "#c36b9a", "#518c98", "#555555")


def _finite(rows, field):
    return [number(r.get(field)) for r in rows if number(r.get(field)) is not None and math.isfinite(number(r.get(field)))]


def _svg_start(title, subtitle, width=1100, height=650):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="68" y="37" font-size="21" font-family="sans-serif" font-weight="600">{escape(title)}</text>',
            f'<text x="68" y="60" font-size="12" font-family="sans-serif" fill="#555">{escape(subtitle)}</text>']


def _save_figure(directory, stem, rows, drawing):
    write_csv(directory / f"{stem}-source.csv", rows)
    (directory / f"{stem}.svg").write_text("\n".join(drawing + ["</svg>"]) + "\n")


def render_series(directory, stem, title, rows, xfield, yfield, seriesfield, *, ylabel=None, log_y=False, zero_y=False):
    """Show every seed value, mean and 95% t-agnostic descriptive SE bars."""
    rows = [r for r in rows if number(r.get(yfield)) is not None and r.get(xfield) is not None]
    if not rows:
        _save_figure(directory, stem, [], _svg_start(title, "No compatible measured rows"))
        return
    numeric_x = all(number(r[xfield]) is not None for r in rows)
    xs = sorted({r[xfield] for r in rows}, key=lambda x: float(x) if numeric_x else str(x))
    series = sorted({str(r.get(seriesfield, "all")) for r in rows})
    xidx = {x:i for i,x in enumerate(xs)}
    vals = _finite(rows, yfield)
    if log_y:
        vals = [v for v in vals if v > 0]
    bottom, top = min(vals), max(vals)
    if zero_y and not log_y:
        bottom = 0.0
    if bottom == top:
        bottom -= abs(bottom)*.05+1e-9
        top += abs(top)*.05+1e-9
    pad = .06*(top-bottom)
    if not zero_y:
        bottom -= pad
    top += pad
    tx = lambda x: 100+800*(xidx[x]/max(1,len(xs)-1))
    if log_y:
        lo, hi = math.log10(max(bottom, min(vals)*.8)), math.log10(top)
        ty = lambda y: 535-425*(math.log10(y)-lo)/(hi-lo) if y>0 else 535
    else:
        ty = lambda y: 535-425*(y-bottom)/(top-bottom)
    svg = _svg_start(title, f"{len(rows)} source rows · seed points and descriptive ±1.96 SE bars",
                     height=max(650, 130+len(series)*22))
    svg += ['<line x1="100" y1="535" x2="920" y2="535" stroke="#444"/>',
            '<line x1="100" y1="105" x2="100" y2="535" stroke="#444"/>',
            f'<text x="102" y="96" font-family="sans-serif" font-size="12">{escape(ylabel or yfield)}{" (log)" if log_y else ""}</text>',
            f'<text x="440" y="637" font-family="sans-serif" font-size="12">{escape(xfield)}</text>',
            f'<text x="33" y="535" font-size="11">{bottom:.3g}</text>',
            f'<text x="33" y="115" font-size="11">{top:.3g}</text>']
    step = max(1, math.ceil(len(xs)/12))
    for i,x in enumerate(xs):
        if i%step: continue
        svg.append(f'<text x="{tx(x):.1f}" y="556" text-anchor="end" transform="rotate(-30 {tx(x):.1f} 556)" font-family="sans-serif" font-size="10">{escape(str(x))}</text>')
    for si,s in enumerate(series):
        color = COLORS[si%len(COLORS)]
        points = []
        for x in xs:
            group = [number(r[yfield]) for r in rows if r[xfield]==x and str(r.get(seriesfield,"all"))==s]
            group = [v for v in group if v is not None and (not log_y or v>0)]
            if not group: continue
            cx,cy = tx(x),ty(mean(group))
            points.append((cx,cy))
            for j,v in enumerate(group):
                offset = (j-(len(group)-1)/2)*5
                svg.append(f'<circle cx="{cx+offset:.1f}" cy="{ty(v):.1f}" r="2.5" fill="{color}" opacity=".5"/>')
            if len(group)>1:
                err = 1.96*sd(group)/math.sqrt(len(group))
                lower=max(min(vals)*.01,mean(group)-err) if log_y else mean(group)-err
                svg.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{ty(lower):.1f}" y2="{ty(mean(group)+err):.1f}" stroke="{color}"/>')
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>')
        if len(points)>1:
            svg.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in points)}" fill="none" stroke="{color}" stroke-width="1.5"/>')
        svg.append(f'<rect x="945" y="{100+si*22}" width="10" height="10" fill="{color}"/>')
        svg.append(f'<text x="960" y="{110+si*22}" font-size="11" font-family="sans-serif">{escape(s)}</text>')
    _save_figure(directory, stem, rows, svg)


def render_scatter(directory, stem, title, rows, xfield, yfield, seriesfield, *, xlog=False, ylog=False):
    rows = [r for r in rows if number(r.get(xfield)) is not None and number(r.get(yfield)) is not None]
    if xlog: rows = [r for r in rows if number(r[xfield])>0]
    if ylog: rows = [r for r in rows if number(r[yfield])>0]
    if not rows:
        _save_figure(directory, stem, [], _svg_start(title,"No compatible measured rows"))
        return
    xv,yv = _finite(rows,xfield),_finite(rows,yfield)
    xlo,xhi,ylo,yhi = min(xv),max(xv),min(yv),max(yv)
    if xlo==xhi: xlo-=1e-9; xhi+=1e-9
    if ylo==yhi: ylo-=1e-9; yhi+=1e-9
    if xlog: xlo,xhi=math.log10(xlo),math.log10(xhi)
    if ylog: ylo,yhi=math.log10(ylo),math.log10(yhi)
    px=lambda x: 100+800*((math.log10(x) if xlog else x)-xlo)/(xhi-xlo)
    py=lambda y: 535-425*((math.log10(y) if ylog else y)-ylo)/(yhi-ylo)
    series=sorted({str(r.get(seriesfield,"all")) for r in rows})
    svg=_svg_start(title,f"{len(rows)} observed paired points; crosses show descriptive ±1 SD across shown points")
    svg += ['<line x1="100" y1="535" x2="920" y2="535" stroke="#444"/>',
            '<line x1="100" y1="105" x2="100" y2="535" stroke="#444"/>',
            f'<text x="400" y="610" font-size="12" font-family="sans-serif">{escape(xfield)}{" (log)" if xlog else ""}</text>',
            f'<text x="105" y="98" font-size="12" font-family="sans-serif">{escape(yfield)}{" (log)" if ylog else ""}</text>',
            f'<text x="100" y="552" font-size="10">{min(xv):.3g}</text>',
            f'<text x="890" y="552" font-size="10">{max(xv):.3g}</text>',
            f'<text x="38" y="535" font-size="10">{min(yv):.3g}</text>',
            f'<text x="38" y="110" font-size="10">{max(yv):.3g}</text>']
    if not xlog and xlo<0<xhi: svg.append(f'<line x1="{px(0):.1f}" y1="105" x2="{px(0):.1f}" y2="535" stroke="#aaa" stroke-dasharray="4,4"/>')
    if not ylog and ylo<0<yhi: svg.append(f'<line x1="100" y1="{py(0):.1f}" x2="920" y2="{py(0):.1f}" stroke="#aaa" stroke-dasharray="4,4"/>')
    for i,s in enumerate(series):
        color=COLORS[i%len(COLORS)]
        group=[r for r in rows if str(r.get(seriesfield,"all"))==s]
        for r in rows:
            if str(r.get(seriesfield,"all"))==s:
                svg.append(f'<circle cx="{px(number(r[xfield])):.1f}" cy="{py(number(r[yfield])):.1f}" r="4" fill="{color}" opacity=".68"/>')
        if len(group)>1:
            mx,my=mean([number(r[xfield]) for r in group]),mean([number(r[yfield]) for r in group])
            sx,sy=sd([number(r[xfield]) for r in group]),sd([number(r[yfield]) for r in group])
            x0=max(min(xv),mx-sx);x1=min(max(xv),mx+sx)
            y0=max(min(yv),my-sy);y1=min(max(yv),my+sy)
            if not xlog or x0>0:
                svg.append(f'<line x1="{px(x0):.1f}" y1="{py(my):.1f}" x2="{px(x1):.1f}" y2="{py(my):.1f}" stroke="{color}" stroke-width="2"/>')
            if not ylog or y0>0:
                svg.append(f'<line x1="{px(mx):.1f}" y1="{py(y0):.1f}" x2="{px(mx):.1f}" y2="{py(y1):.1f}" stroke="{color}" stroke-width="2"/>')
        svg.append(f'<rect x="945" y="{100+i*22}" width="10" height="10" fill="{color}"/>')
        svg.append(f'<text x="960" y="{110+i*22}" font-size="11" font-family="sans-serif">{escape(s)} (n={len(group)})</text>')
    _save_figure(directory,stem,rows,svg)


def render_heatmap(directory,stem,title,rows,xfield,yfield,valuefield,*,zero_center=False):
    rows=[r for r in rows if number(r.get(valuefield)) is not None]
    if not rows:
        _save_figure(directory,stem,[],_svg_start(title,"No compatible measured rows"));return
    xs=sorted({str(r[xfield]) for r in rows});ys=sorted({str(r[yfield]) for r in rows})
    by=defaultdict(list)
    for r in rows: by[(str(r[xfield]),str(r[yfield]))].append(number(r[valuefield]))
    vals=[mean(v) for v in by.values()]
    lo,hi=min(vals),max(vals)
    scale=max(abs(lo),abs(hi)) if zero_center else hi-lo or 1
    svg=_svg_start(title,f"{len(rows)} seed-level records; cells show mean ± SD, n and individual seed dots",width=max(1100,260+len(xs)*105),height=max(650,255+len(ys)*48))
    for i,x in enumerate(xs):
        xx=170+i*105
        svg.append(f'<text x="{xx+42}" y="176" text-anchor="start" transform="rotate(-48 {xx+42} 176)" font-size="10" font-family="sans-serif">{escape(x)}</text>')
    for j,y in enumerate(ys):
        yy=190+j*48
        svg.append(f'<text x="160" y="{yy+25}" text-anchor="end" font-size="11" font-family="sans-serif">{escape(y)}</text>')
        for i,x in enumerate(xs):
            group=by.get((x,y));xx=170+i*105
            if not group:
                svg.append(f'<rect x="{xx}" y="{yy}" width="98" height="43" fill="#eee"/>');continue
            v=mean(group)
            intensity=min(1,abs(v)/scale) if zero_center else (v-lo)/scale
            if zero_center:
                rgb=(int(255-110*intensity),int(255-160*intensity),int(255-160*intensity)) if v<0 else (int(255-180*intensity),int(255-90*intensity),int(255-150*intensity))
            else:
                rgb=(int(245-180*intensity),int(248-115*intensity),int(250-50*intensity))
            fill=f'#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}'
            svg.append(f'<rect x="{xx}" y="{yy}" width="98" height="43" fill="{fill}"/>')
            spread=sd(group)
            svg.append(f'<text x="{xx+49}" y="{yy+15}" text-anchor="middle" font-size="10" font-family="sans-serif">{v:.3g}{" ± "+format(spread,".2g") if spread is not None else ""}</text>')
            svg.append(f'<text x="{xx+49}" y="{yy+27}" text-anchor="middle" font-size="9" font-family="sans-serif">n={len(group)}</text>')
            for dot_index,seed_value in enumerate(group[:20]):
                relative=(seed_value-lo)/(hi-lo or 1)
                svg.append(f'<circle cx="{xx+8+82*max(0,min(1,relative)):.1f}" cy="{yy+35+(dot_index%2)*4}" r="2" fill="#222" opacity=".6"/>')
    _save_figure(directory,stem,rows,svg)


def render_relationship_panels(directory,rows):
    rows=[r for r in rows if all(number(r.get(field)) is not None for field in
                                 ("hessian_positive_eigenvalue","sampled_jacobian_spectral_norm","rollout_mse","control_mean_return"))]
    svg=_svg_start("F21 · Geometry, Jacobian, H3 error and held-out return",
                   f"{len(rows)} matched checkpoint/bank rows; method crosses show descriptive ±1 SD",width=1200,height=550)
    fields=("hessian_positive_eigenvalue","sampled_jacobian_spectral_norm","rollout_mse")
    methods=sorted({r["method"] for r in rows})
    colors={m:COLORS[i%len(COLORS)] for i,m in enumerate(methods)}
    for panel,field in enumerate(fields):
        left=75+panel*370;right=left+290;top=135;bottom=440
        vals=_finite(rows,field);ret=_finite(rows,"control_mean_return")
        if not vals or not ret:continue
        xlo,xhi=min(vals),max(vals);ylo,yhi=min(ret),max(ret)
        if xlo==xhi:xlo-=1e-9;xhi+=1e-9
        if ylo==yhi:ylo-=1e-9;yhi+=1e-9
        px=lambda v:left+(right-left)*(v-xlo)/(xhi-xlo)
        py=lambda v:bottom-(bottom-top)*(v-ylo)/(yhi-ylo)
        svg += [f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#444"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#444"/>',
                f'<text x="{left}" y="{top-12}" font-size="11" font-family="sans-serif">Return</text>',
                f'<text x="{left+25}" y="{bottom+27}" font-size="11" font-family="sans-serif">{escape(field)}</text>',
                f'<text x="{left-37}" y="{bottom}" font-size="9">{ylo:.3g}</text>',
                f'<text x="{left-37}" y="{top+5}" font-size="9">{yhi:.3g}</text>',
                f'<text x="{left}" y="{bottom+14}" font-size="9">{xlo:.3g}</text>',
                f'<text x="{right-25}" y="{bottom+14}" font-size="9">{xhi:.3g}</text>']
        for r in rows:
            svg.append(f'<circle cx="{px(number(r[field])):.1f}" cy="{py(number(r["control_mean_return"])):.1f}" r="3.3" fill="{colors[r["method"]]}" opacity=".7"/>')
        for method in methods:
            group=[r for r in rows if r["method"]==method]
            if len(group)<2:continue
            mx,my=mean([number(r[field]) for r in group]),mean([number(r["control_mean_return"]) for r in group])
            sx,sy=sd([number(r[field]) for r in group]),sd([number(r["control_mean_return"]) for r in group])
            svg.append(f'<line x1="{px(max(xlo,mx-sx)):.1f}" y1="{py(my):.1f}" x2="{px(min(xhi,mx+sx)):.1f}" y2="{py(my):.1f}" stroke="{colors[method]}" stroke-width="1.5"/>')
            svg.append(f'<line x1="{px(mx):.1f}" y1="{py(max(ylo,my-sy)):.1f}" x2="{px(mx):.1f}" y2="{py(min(yhi,my+sy)):.1f}" stroke="{colors[method]}" stroke-width="1.5"/>')
    for i,m in enumerate(methods):
        svg.append(f'<rect x="{70+i*135}" y="500" width="9" height="9" fill="{colors[m]}"/>')
        svg.append(f'<text x="{82+i*135}" y="509" font-size="10" font-family="sans-serif">{escape(m)}</text>')
    _save_figure(directory,"F21_geometry_prediction_control",rows,svg)


def render_trajectory_panels(directory,rows,*,xfield="environment_steps",stem="F07_training_trajectory"):
    metrics=("online reward","episode return so far","monitor H1 MSE","monitor H3 MSE",
             "dynamics loss","gradient norm","parameter displacement","backward count","optimizer runtime")
    methods=("D1-Adam","D1-SAM","DH-Adam","DH-SAM")
    svg=_svg_start("F07 · P3 training trajectories by measured metric",
                   f"{len(rows)} source records; dots = adaptation seeds, lines = seed means, bars = ±1.96 SE",
                   width=1500,height=1230)
    for index,method in enumerate(methods):
        color=COLORS[index]
        svg.append(f'<rect x="{70+index*160}" y="79" width="11" height="11" fill="{color}"/>')
        svg.append(f'<text x="{85+index*160}" y="89" font-size="12" font-family="sans-serif">{method}</text>')
    for index,metric in enumerate(metrics):
        subset=[r for r in rows if r["metric"]==metric and number(r.get(xfield)) is not None and number(r.get("value")) is not None]
        if not subset:continue
        col,row=index%3,index//3
        left=75+col*490;right=left+400;top=145+row*355;bottom=top+260
        xv=_finite(subset,xfield);yv=_finite(subset,"value")
        xlo,xhi=min(xv),max(xv);ylo,yhi=min(yv),max(yv)
        if xlo==xhi:xlo-=1;xhi+=1
        if ylo==yhi:ylo-=abs(ylo)*.05+1e-9;yhi+=abs(yhi)*.05+1e-9
        px=lambda x:left+(right-left)*(x-xlo)/(xhi-xlo)
        py=lambda y:bottom-(bottom-top)*(y-ylo)/(yhi-ylo)
        svg += [f'<text x="{left}" y="{top-18}" font-size="14" font-family="sans-serif" font-weight="600">{escape(metric)}</text>',
                f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#555"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#555"/>',
                f'<text x="{left-5}" y="{top+4}" text-anchor="end" font-size="10">{yhi:.3g}</text>',
                f'<text x="{left-5}" y="{bottom+4}" text-anchor="end" font-size="10">{ylo:.3g}</text>',
                f'<text x="{left}" y="{bottom+18}" font-size="10">{xlo:g}</text>',
                f'<text x="{right-35}" y="{bottom+18}" font-size="10">{xhi:g}</text>',
                f'<text x="{left+135}" y="{bottom+30}" font-size="10">{escape(xfield.replace("_"," "))}</text>']
        for method_index,method in enumerate(methods):
            colored=COLORS[method_index]
            group=defaultdict(list)
            for r in subset:
                if r["method"]==method:group[number(r[xfield])].append(number(r["value"]))
            points=[]
            for x,values in sorted(group.items()):
                m=mean(values);cx,cy=px(x),py(m)
                points.append((cx,cy))
                for v in values:
                    svg.append(f'<circle cx="{cx:.1f}" cy="{py(v):.1f}" r="1.7" fill="{colored}" opacity=".3"/>')
                if len(values)>1:
                    error=1.96*sd(values)/math.sqrt(len(values))
                    svg.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{py(max(ylo,m-error)):.1f}" y2="{py(min(yhi,m+error)):.1f}" stroke="{colored}" opacity=".5"/>')
            if len(points)>1:
                svg.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in points)}" fill="none" stroke="{colored}" stroke-width="1.6"/>')
    _save_figure(directory,stem,rows,svg)


def render_figures(directory, tables):
    f=Path(directory);f.mkdir(parents=True,exist_ok=True)
    final=tables["final_seed"];cmp=tables["final_method_comparison"];paired=tables["paired_contrasts"]
    geom=tables["geometry_diagnostics"];h=tables["horizon_comparison"];hp=tables["paired_horizon_contrasts"]
    sec=tables["secant_gain_summary"];bd=tables["bound_diagnostics"];integ=tables["integrated_checkpoint_metrics"]
    mismatch=tables["selected_mismatch_cases"]
    shifted=[r for r in final if r["experiment"]=="e2-shifted" and r["evaluation_condition"]==r["training_condition"]]
    render_heatmap(f,"F01_final_return_heatmap","F01 · Final shifted return",shifted,"training_condition","method","mean_return")
    render_heatmap(f,"F02_frozen_improvement_heatmap","F02 · Improvement over matched Frozen",shifted,"training_condition","method","frozen_relative_improvement",zero_center=True)
    sam=[r for r in paired if r["contrast"]=="SAM_minus_Adam" and r["evaluation_condition"]==r["training_condition"]]
    render_series(f,"F03_sam_adam_paired","F03 · SAM − Adam shifted return",sam,"training_condition","second_minus_first","second_method")
    by=defaultdict(dict)
    for r in final:
        if r["experiment"]=="e2-shifted":by[(r["training_condition"],r["method"],r["adaptation_seed"])][r["evaluation_condition"]]=r
    retention=[]
    for (cond,method,seed),pair in by.items():
        if cond in pair and "nominal" in pair:
            retention.append(dict(training_condition=cond,method=method,adaptation_seed=seed,
                                  shifted_recovery=pair[cond]["frozen_relative_improvement"],
                                  nominal_retention=pair["nominal"]["frozen_relative_improvement"]))
    render_scatter(f,"F04_recovery_retention","F04 · Shift recovery and nominal retention",retention,"shifted_recovery","nominal_retention","method")
    nominal_vs=[]
    for r in final:
        if r["experiment"]!="e2-shifted" or r["training_condition"] not in ("torso_mass-k1.5","bthigh_damping-k0.5"):continue
        if r["evaluation_condition"]!=r["training_condition"]:continue
        counterpart=next((x for x in final if x["experiment"]=="e3-nominal" and x["method"]==r["method"]
                          and x["adaptation_seed"]==r["adaptation_seed"] and x["evaluation_condition"]==r["evaluation_condition"]),None)
        if counterpart:nominal_vs.append(dict(training_condition=r["training_condition"],method=r["method"],adaptation_seed=r["adaptation_seed"],
                                              nominal_adaptation_return=counterpart["mean_return"],shifted_adaptation_return=r["mean_return"],
                                              shifted_minus_nominal=r["mean_return"]-counterpart["mean_return"]))
    render_series(f,"F05_nominal_vs_shifted_adaptation","F05 · Shifted − nominal adaptation",nominal_vs,"training_condition","shifted_minus_nominal","method")
    radius=[dict(r, radius_numeric=number(r["training_radius"])) for r in tables["radius_comparison"]
            if r["method"].startswith("D1-SAM") and r["evaluation_condition"]==r["training_condition"]]
    render_series(f,"F06_sam_training_radius","F06 · SAM training radius sensitivity",radius,"radius_numeric","mean_return","training_condition")
    trajectory=[]
    for r in tables["training_environment_trajectory"]:
        if r["experiment"]=="e2-shifted" and r["training_condition"]=="torso_mass-k1.5" and r["method"] in ("D1-Adam","D1-SAM","DH-Adam","DH-SAM"):
            trajectory.append(dict(environment_steps=r["environment_steps"],optimizer_steps=r["dynamics_optimizer_steps"],method=r["method"],metric="online reward",value=r["reward"],adaptation_seed=r["adaptation_seed"]))
            if int(r["environment_steps"] or 0)%1000==0:
                trajectory.append(dict(environment_steps=r["environment_steps"],optimizer_steps=r["dynamics_optimizer_steps"],method=r["method"],metric="episode return so far",value=r["episode_return_so_far"],adaptation_seed=r["adaptation_seed"]))
    for r in tables["training_optimizer_updates"]:
        if r["experiment"]!="e2-shifted" or r["training_condition"]!="torso_mass-k1.5" or r["method"] not in ("D1-Adam","D1-SAM","DH-Adam","DH-SAM"):continue
        if int(r["dynamics_optimizer_steps"] or 0)%5:continue
        for field,label in (("dynamics_loss","dynamics loss"),("dynamics_raw_gradient_norm","gradient norm"),
                            ("dynamics_displacement_from_initial","parameter displacement")):
            if number(r[field]) is not None:trajectory.append(dict(environment_steps=r["environment_steps"],optimizer_steps=r["dynamics_optimizer_steps"],method=r["method"],
                                                                    metric=label,value=r[field],adaptation_seed=r["adaptation_seed"]))
        if int(r["dynamics_optimizer_steps"] or 0)%20==0:
            for field,label in (("cumulative_backward_count","backward count"),
                                ("cumulative_optimizer_runtime_seconds","optimizer runtime")):
                trajectory.append(dict(environment_steps=r["environment_steps"],optimizer_steps=r["dynamics_optimizer_steps"],method=r["method"],metric=label,
                                       value=r[field],adaptation_seed=r["adaptation_seed"]))
    for r in trajectory:r["series"]=r["metric"]+" / "+r["method"]
    for r in tables["training_prediction_monitor"]:
        if r["experiment"]!="e2-shifted" or r["subset"]!="monitor" or r["training_condition"]!="torso_mass-k1.5":continue
        if r["method"] not in ("D1-Adam","D1-SAM","DH-Adam","DH-SAM") or r["horizon"] not in ("1","3"):continue
        if r["bank_label"]!="shifted":continue
        trajectory.append(dict(environment_steps=r["environment_steps"], optimizer_steps=r["optimizer_steps"],method=r["method"],
                               metric="monitor H"+r["horizon"]+" MSE", value=r["mean_latent_mse"],
                               adaptation_seed=r["adaptation_seed"],series="monitor H"+r["horizon"]+" MSE / "+r["method"]))
    render_trajectory_panels(f,trajectory)
    render_trajectory_panels(f,[r for r in trajectory if r["metric"] not in ("online reward","episode return so far")],
                             xfield="optimizer_steps",stem="F07_optimizer_step_trajectory")
    geo_shift=[r for r in geom if r["method"]!="Frozen" and r["bank_condition"]==r["training_condition"]]
    render_series(f,"F08_geometry_adam_sam","F08 · Geometry by optimizer",geo_shift,"method","max_positive_hessian_eigenvalue","training_condition")
    radius_geo=[dict(r,metric="S0",value=r["zeroth_order_sharpness_estimate"]) for r in geo_shift]
    radius_geo += [dict(r,metric="S1",value=r["first_order_sharpness_estimate"]) for r in geo_shift]
    render_series(f,"F09_evaluation_radius","F09 · Evaluation radius and S0/S1",radius_geo,"evaluation_radius","value","metric")
    render_scatter(f,"F10_geometry_diagnostics","F10 · Geometry diagnostics (negative S0 flagged)",geom,"hessian_relative_residual","s1_minus_gradient_norm_squared","negative_s0")
    geometry_return=[]
    for r in mismatch:geometry_return.append(dict(r,method_pair=f'{r["first_method"]}/{r["second_method"]}'))
    render_scatter(f,"F11_curvature_return","F11 · SAM curvature change and return change",geometry_return,"hessian_change","return_change","method_pair")
    representative=[dict(r,method_condition=r["method"]+" / "+r["training_condition"]) for r in h
                    if r["bank_condition"]==r["training_condition"] and r["environment_steps"]=="10000"]
    render_series(f,"F12_horizon_mse","F12 · Autoregressive MSE over H1–H20",representative,"horizon","rollout_mse","method_condition",log_y=True,zero_y=True)
    render_series(f,"F12_horizon_mse_linear","F12 · Autoregressive MSE, linear scale",representative,"horizon","rollout_mse","method_condition",zero_y=True)
    render_heatmap(f,"F13_frozen_horizon_improvement","F13 · Frozen-relative rollout MSE change",representative,"horizon","method_condition","frozen_relative_mse_change",zero_center=True)
    multi=[r for r in hp if r["contrast"]=="multi_over_one" and r["bank_condition"]==r["training_condition"] and r["environment_steps"]=="10000"]
    render_series(f,"F14_multistep_ratio","F14 · Multi-step / one-step MSE",multi,"horizon","second_over_first","second_method")
    sam_h=[r for r in hp if r["contrast"]=="SAM_minus_Adam" and r["bank_condition"]==r["training_condition"] and r["environment_steps"]=="10000"]
    render_series(f,"F15_sam_adam_horizon","F15 · SAM − Adam MSE by horizon",sam_h,"horizon","second_minus_first","second_method")
    render_scatter(f,"F16_teacher_autoregressive","F16 · Teacher-forced and autoregressive error",representative,"teacher_forced_mse","rollout_mse","method",xlog=True,ylog=True)
    sec_rep=[r for r in sec if r["bank_condition"]==r["training_condition"] and r["environment_steps"]=="10000"]
    render_series(f,"F17_secant_gain","F17 · Empirical secant gain",sec_rep,"horizon","gain_mean","method")
    render_series(f,"F17_dynamics_induced_error","F17 · Dynamics-induced error",representative,"horizon","dynamics_induced_l2","method_condition")
    jac_pairs=[]
    jlookup={(r["training_condition"],r["bank_condition"],r["adaptation_seed"],r["method"]):r
             for r in representative if r["horizon"]=="3"}
    for train,bank,seed in sorted({k[:3] for k in jlookup}):
        for base in ("D1","DH","DQ1","DQH"):
            a=jlookup.get((train,bank,seed,base+"-Adam"));s=jlookup.get((train,bank,seed,base+"-SAM"))
            if a and s and a["bank_sha256"]==s["bank_sha256"]:
                jac_pairs.append(dict(training_condition=train,bank_condition=bank,adaptation_seed=seed,
                                      method_pair=base,bank_sha256=a["bank_sha256"],
                                      sam_minus_adam_jacobian=s["sampled_jacobian_spectral_norm"]-a["sampled_jacobian_spectral_norm"]))
    render_series(f,"F18_input_jacobian","F18 · Paired SAM − Adam input Jacobian",jac_pairs,"method_pair","sam_minus_adam_jacobian","training_condition")
    bound_rep=[r for r in bd if r["bank_condition"]==r["training_condition"] and r["environment_steps"]=="10000"]
    bound_plot=[dict(r,bound="triangle",ratio=r["actual_over_triangle_bound"],series=r["method"]+" / triangle") for r in bound_rep]
    bound_plot += [dict(r,bound="sampled Jacobian",ratio=r["actual_over_sampled_bound"],series=r["method"]+" / sampled") for r in bound_rep]
    render_series(f,"F19_bound_tightness","F19 · Actual / triangle and sampled-bound ratios",bound_plot,"horizon","ratio","series")
    nominal_h=[dict(r,method_condition=r["method"]+" / "+r["training_condition"]) for r in h
               if r["bank_condition"]=="nominal" and r["environment_steps"]=="10000"]
    render_series(f,"F20_nominal_prediction_retention","F20 · Shifted-adapted model on nominal bank",nominal_h,"horizon","frozen_relative_mse_change","method_condition")
    link=[r for r in integ if r["environment_steps"]=="10000" and r["bank_condition"]==r["training_condition"]
          and r["horizon"]=="3" and r["hessian_positive_eigenvalue"] is not None and r["control_mean_return"] is not None]
    render_relationship_panels(f,link)
    render_scatter(f,"F22_mismatch_cases","F22 · Mismatch: H3 change vs return change",mismatch,"h3_mse_change","return_change","second_method")
    return len(list(f.glob("F*.svg")))


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _summarize(values):
    values=[v for v in values if v is not None]
    return f"{mean(values):.4g} (SD {sd(values):.4g}, n={len(values)})" if len(values)>1 else (f"{values[0]:.4g} (n=1)" if values else "unavailable")


def _pearson(rows, xfield, yfield):
    pairs=[(number(r.get(xfield)),number(r.get(yfield))) for r in rows]
    pairs=[(x,y) for x,y in pairs if x is not None and y is not None]
    if len(pairs)<3:return None,len(pairs)
    xs,ys=zip(*pairs);xm,ym=mean(xs),mean(ys)
    numerator=sum((x-xm)*(y-ym) for x,y in pairs)
    denominator=math.sqrt(sum((x-xm)**2 for x in xs)*sum((y-ym)**2 for y in ys))
    return (numerator/denominator if denominator else None),len(pairs)


def run(p4a,p4b,p5a,p3_roots,physical_profile,output):
    """Generate a new output directory; all input roots are read only."""
    p4a,p4b,p5a,output=map(Path,(p4a,p4b,p5a,output))
    inputs={"control":p4a/"tables/control_metrics.csv",
            "monitor":p4a/"tables/prediction_metrics.csv",
            "online_curve":p4a/"tables/online_reward_curve.csv",
            "geometry":p4b/"tables/geometry_metrics.csv",
            "propagation":p5a/"tables/propagation_steps.csv",
            "jacobian":p5a/"tables/jacobian_metrics.csv",
            "physical_profile":Path(physical_profile)}
    for name,path in inputs.items():
        if not path.is_file():raise FileNotFoundError(f"{name}: {path}")
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    raw={name:read_csv(path) for name,path in inputs.items()}
    control,frozen=aggregate_control(raw["control"])
    final,comparison,paired,factorial,radius=make_control_tables(control,frozen)
    geometry=make_geometry(raw["geometry"])
    integrated,bound,secant=make_propagation(raw["propagation"],raw["jacobian"],geometry,control)
    horizon,paired_horizon=make_horizon_tables(integrated)
    training,updates,training_coverage,training_prediction=make_training(p3_roots)
    mismatch=make_mismatch(paired,horizon,geometry)
    tables=dict(integrated_checkpoint_metrics=integrated,final_method_comparison=comparison,
                paired_contrasts=paired,factorial_contrasts=factorial,radius_comparison=radius,
                geometry_diagnostics=geometry,horizon_comparison=horizon,
                paired_horizon_contrasts=paired_horizon,secant_gain_summary=secant,
                bound_diagnostics=bound,selected_mismatch_cases=mismatch,
                final_seed=final,control_seed=control,
                training_environment_trajectory=training,training_optimizer_updates=updates,
                training_coverage=training_coverage,training_prediction_monitor=training_prediction,
                online_reward_curve=raw["online_curve"],
                prediction_monitor=raw["monitor"],physical_profile_reference=raw["physical_profile"])
    for name,rows in tables.items():write_csv(output/"tables"/(name+".csv"),rows)
    figures=render_figures(output/"figures",tables)
    e2=[r for r in final if r["experiment"]=="e2-shifted" and r["evaluation_condition"]==r["training_condition"]]
    method_group=defaultdict(list)
    for r in e2:method_group[r["method"]].append(r["frozen_relative_improvement"])
    contrast_group=defaultdict(list)
    for r in paired:
        if r["evaluation_condition"]==r["training_condition"]:
            contrast_group[r["contrast"]].append(r["second_minus_first"])
    negative_s0=sum(r["negative_s0"] for r in geometry)
    sampled_viol=sum(r["sampled_bound_violations"] for r in bound)
    triangle_viol=sum(r["triangle_violations"] for r in bound)
    mismatch_examples=[r for r in mismatch if r["curvature_lower_but_return_lower"] or r["prediction_better_but_return_lower"]]
    findings=["# P4C-1 research findings","",
              "These are descriptive comparisons of saved evaluations. Evaluation seeds/windows were averaged inside each checkpoint; adaptation seeds are the independent repeats.","",
              f"- P4-A control: {len(raw['control'])} episode records, {len(final)} final checkpoint × evaluation-condition × adaptation-seed rows; {len(e2)} shifted-condition E2 seed rows.",
              f"- P4-B geometry: {len(raw['geometry'])} radius-level records across 99 jobs; negative S0 records: {negative_s0}.",
              f"- P5-A propagation: {len(raw['propagation'])} step/window records, {len(integrated)} checkpoint/bank/horizon aggregates; triangle violations: {triangle_viol}, sampled-bound violations: {sampled_viol}.",
              f"- P3 optimizer logs: {len(training_coverage)} run identities, {len(updates)} updates, {sum(int(r['backward_count'] or 0) for r in updates)} measured backward calls.","",
              "## Frozen-relative shifted return by method","",
              "Mean of condition/seed paired differences; the individual seed values and coverage are in `tables/final_seed.csv`.",""]
    for method,values in sorted(method_group.items()):findings.append(f"- {method}: {_summarize(values)}")
    findings += ["","## Paired shifted-return contrasts","",
                 "These pooled descriptions span conditions; inspect condition-level distributions in the figure sources before making a general claim.",""]
    for name,values in sorted(contrast_group.items()):findings.append(f"- {name}: {_summarize(values)}")
    nominal_retention=[r for r in final if r["experiment"]=="e2-shifted" and r["evaluation_condition"]=="nominal"]
    findings += ["","## Nominal retention and radius","",
                 "Nominal retention below is a matched Frozen difference for shifted-adapted models, not a claim about continual forgetting.",""]
    for method in sorted({r["method"] for r in nominal_retention}):
        findings.append(f"- {method} nominal return change: {_summarize([r['frozen_relative_improvement'] for r in nominal_retention if r['method']==method])}")
    for cond in ("torso_mass-k1.5","bthigh_damping-k0.5"):
        findings.append(f"- {cond} SAM radius sweep, shifted return (per radius; three adaptation seeds):")
        for radius_value in sorted({number(r["training_radius"]) for r in radius if r["training_condition"]==cond and r["method"].startswith("D1-SAM") and r["evaluation_condition"]==cond}):
            vals=[r["mean_return"] for r in radius if r["training_condition"]==cond and r["method"].startswith("D1-SAM")
                  and r["evaluation_condition"]==cond and number(r["training_radius"])==radius_value]
            findings.append(f"  - radius {radius_value:g}: {_summarize(vals)}")
    geom_shift=[r for r in geometry if r["bank_condition"]==r["training_condition"] and r["method"]!="Frozen" and r["radius"]=="0.01"]
    findings += ["","## Geometry and error propagation","",
                 "The geometry numbers are estimates on a small bank; compare paired seed values in the source CSVs.",""]
    for optimizer in ("Adam","SAM"):
        vals=[number(r["max_positive_hessian_eigenvalue"]) for r in geom_shift if r["method"].endswith(optimizer)]
        findings.append(f"- {optimizer} positive Hessian eigenvalue estimate: {_summarize(vals)}")
    for horizon_step in (1,3,5,10,20):
        vals=[r["rollout_mse"] for r in horizon if r["environment_steps"]=="10000" and
              r["bank_condition"]==r["training_condition"] and int(r["horizon"])==horizon_step]
        findings.append(f"- H{horizon_step} shifted-bank autoregressive MSE across evaluated methods/conditions: {_summarize(vals)}")
    gain_vals=[r["gain_mean"] for r in secant if r["environment_steps"]=="10000" and
               r["bank_condition"]==r["training_condition"] and int(r["horizon"])>1]
    findings.append(f"- Empirical secant gain over H2–H20: {_summarize(gain_vals)}")
    findings.append(f"- Sampled-bound violations: {sampled_viol}/{len(raw['propagation'])} window/step records; this estimate is not a certified bound.")
    linked=[r for r in integrated if r["environment_steps"]=="10000" and r["bank_condition"]==r["training_condition"]
            and r["horizon"]=="3" and r["hessian_positive_eigenvalue"] is not None and r["control_mean_return"] is not None]
    findings += ["","## Integrated relationships","",
                 "Descriptive Pearson correlations on matched 10k checkpoints at H3; condition/method confounding remains.",""]
    for field in ("hessian_positive_eigenvalue","sampled_jacobian_spectral_norm","rollout_mse"):
        coefficient,n=_pearson(linked,field,"control_mean_return")
        findings.append(f"- {field} vs held-out return: r={coefficient:.3g}, n={n}" if coefficient is not None else f"- {field}: insufficient variation (n={n})")
    findings += ["","## Geometry, propagation and control mismatch","",
                 f"- {len(mismatch_examples)} matched SAM–Adam seed comparisons had lower estimated curvature or H3 MSE together with lower held-out return; details are in `tables/selected_mismatch_cases.csv`.",
                 "- This does not establish a causal relation. Reward-head, Q and planner contributions require P5-B/C evaluation.","",
                 "## Source figures","",f"{figures} integrated SVG figures have adjacent `-source.csv` files. MSE is plotted on a positive log scale where applicable."]
    (output/"research_findings.md").write_text("\n".join(findings)+"\n")
    limits=["# P4C-1 limitations","",
            "- P4-A final checkpoint and Frozen control are complete in these inputs. Intermediate control is partial; missing measurements were not interpolated. P4-A prediction/full-bank evaluation is also partial.",
            "- `physical-profile-v1` Frozen returns use a different evaluation protocol and are contextual only. Matched P4-A Frozen episodes are used for return improvements.",
            "- P5-A nominal-bank rows evaluate shifted-adapted checkpoints on nominal observations. They are not E3 nominal-adaptation results.",
            "- P5-A uses fixed bank trajectory/window samples. The sampled input Jacobian (10 starts, 3 iterations) is a local estimate, not a certified global Lipschitz constant. The estimated bound can be violated.",
            "- P4-B geometry uses 10 bank transitions, 3 Lanczos iterations and 4 search directions. S0 can be negative. Hessian and sharpness estimates are diagnostic.",
            "- Training SAM radius and geometry evaluation perturbation radius are separate variables. P3 monitor subset is not a full-bank generalization result. Available P3 monitor records contain H1/H3, not a separate Hn channel; P5-A supplies H1–H20 at 0/3k/10k.",
            "- Training trajectories use measured optimizer logs and 100-step/episode samples of environment logs. The full original logs remain in the inputs.",
            "- Evaluation seeds, bank windows and multiple checkpoint snapshots are not independent adaptation replicates; inferential n is the number of adaptation seeds.",
            "- P5-B reward/Q decomposition and P5-C planning ranking are needed before attributing return changes to dynamics error alone.","",
            "## Refinement requiring additional evaluation","",
            "- Complete selected intermediate held-out control and full-bank prediction jobs for trajectory comparisons.",
            "- Increase geometry bank coverage, Lanczos iterations and Jacobian sample coverage for estimator sensitivity checks."]
    (output/"limitations.md").write_text("\n".join(limits)+"\n")
    manifest=dict(schema_version=1,source_files={name:{"path":str(path.resolve()),"sha256":_sha(path)} for name,path in inputs.items()},
                  p3_roots=[str(Path(p).resolve()) for p in p3_roots],
                  output_rows={name:len(rows) for name,rows in tables.items()},figure_count=figures,
                  join_keys=["snapshot_sha256","bank_sha256","method","adaptation_seed","training_condition","environment_steps","evaluation_condition"],
                  training_source_revisions=sorted({r["source_revision"] for r in training_coverage}))
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest

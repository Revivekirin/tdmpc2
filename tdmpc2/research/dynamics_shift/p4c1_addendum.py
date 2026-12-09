"""Conditional, alignment and optimization analysis from immutable saved data."""

from __future__ import annotations

import csv
import hashlib
from html import escape
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

from .p4c1_analysis import (mean, number, read_csv,
                            render_scatter, render_series, sd, write_csv)


HORIZONS = (1, 3, 5, 10, 20)
REPRESENTATIVE = ("torso_mass-k1.5", "bthigh_damping-k0.5")


def pearson(pairs):
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return None, len(pairs)
    xs, ys = zip(*pairs)
    xm, ym = mean(xs), mean(ys)
    den = math.sqrt(sum((x-xm)**2 for x in xs) * sum((y-ym)**2 for y in ys))
    return (sum((x-xm)*(y-ym) for x, y in pairs) / den if den else None), len(pairs)


def ranks(values):
    result = [0.0]*len(values)
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    start = 0
    while start < len(ordered):
        end = start+1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        rank = (start+1+end)/2
        for pos in ordered[start:end]: result[pos] = rank
        start = end
    return result


def spearman(pairs):
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3: return None, len(pairs)
    xs, ys = zip(*pairs)
    return pearson(list(zip(ranks(xs), ranks(ys))))


def representative_rows(integrated):
    return [r for r in integrated if r["environment_steps"] == "10000"
            and r["training_condition"] in REPRESENTATIVE
            and r["bank_condition"] == r["training_condition"]
            and r["method"] != "Frozen"]


def checkpoint_metrics(integrated):
    """One row per checkpoint and bank, with horizons in distinct columns."""
    by = defaultdict(dict)
    for r in representative_rows(integrated):
        horizon = int(r["horizon"])
        if horizon not in HORIZONS: continue
        k = (r["training_condition"], r["adaptation_seed"], r["method"],
             r["snapshot_sha256"], r["bank_sha256"])
        item = by[k]
        if not item:
            item.update(training_condition=k[0], adaptation_seed=k[1], method=k[2],
                        snapshot_sha256=k[3], bank_sha256=k[4],
                        return_mean=number(r["control_mean_return"]),
                        hessian=number(r["hessian_positive_eigenvalue"]),
                        input_jacobian=number(r["sampled_jacobian_spectral_norm"]))
        item[f"h{horizon}_mse"] = number(r["rollout_mse"])
        if horizon == 3:
            item["input_jacobian"] = number(r["sampled_jacobian_spectral_norm"])
    return list(by.values())


def paired_changes(checkpoints):
    lookup = {(r["training_condition"], r["adaptation_seed"], r["method"]): r for r in checkpoints}
    rows = []
    for condition, seed in sorted({k[:2] for k in lookup}):
        for family in ("D1", "DH", "DQ1", "DQH"):
            a = lookup.get((condition, seed, family+"-Adam"))
            b = lookup.get((condition, seed, family+"-SAM"))
            if not a or not b or a["bank_sha256"] != b["bank_sha256"]: continue
            row = dict(training_condition=condition, adaptation_seed=seed, family=family,
                       adam_method=a["method"], sam_method=b["method"], bank_sha256=a["bank_sha256"],
                       adam_snapshot_sha256=a["snapshot_sha256"], sam_snapshot_sha256=b["snapshot_sha256"])
            for metric in ("return_mean", "hessian", "input_jacobian", *(f"h{h}_mse" for h in HORIZONS)):
                row[f"adam_{metric}"] = a.get(metric)
                row[f"sam_{metric}"] = b.get(metric)
                av, bv = number(a.get(metric)), number(b.get(metric))
                row[f"delta_{metric}"] = bv-av if av is not None and bv is not None else None
            rows.append(row)
    return rows


def conditional_correlations(checkpoints, pairs):
    metrics = ("hessian", "input_jacobian", *(f"h{h}_mse" for h in HORIZONS))
    rows = []
    for metric in metrics:
        for scope, subset in [("pooled", checkpoints),
                              *((f"within:{c}", [r for r in checkpoints if r["training_condition"] == c]) for c in REPRESENTATIVE),
                              ("condition_centered", checkpoints)]:
            if scope == "condition_centered":
                centers = {c: (mean([number(r[metric]) for r in checkpoints if r["training_condition"] == c]),
                               mean([number(r["return_mean"]) for r in checkpoints if r["training_condition"] == c]))
                           for c in REPRESENTATIVE}
                values = [(number(r[metric])-centers[r["training_condition"]][0],
                           number(r["return_mean"])-centers[r["training_condition"]][1]) for r in subset
                          if number(r.get(metric)) is not None and number(r.get("return_mean")) is not None]
            else:
                values = [(number(r.get(metric)), number(r.get("return_mean"))) for r in subset]
            p, n = pearson(values); s, _ = spearman(values)
            rows.append(dict(scope=scope, metric=metric, pearson=p, spearman=s, checkpoint_count=n,
                             independent_unit="checkpoint × adaptation seed; one row per horizon when applicable"))
        for scope, subset in [("matched_SAM_minus_Adam", pairs),
                              *((f"paired:{c}", [r for r in pairs if r["training_condition"] == c]) for c in REPRESENTATIVE)]:
            values = [(number(r.get("delta_"+metric)), number(r.get("delta_return_mean"))) for r in subset]
            p,n = pearson(values);s,_ = spearman(values)
            rows.append(dict(scope=scope,metric=metric,pearson=p,spearman=s,checkpoint_count=n,
                             independent_unit="matched condition × seed × method family pair"))
    return rows


def error_alignment(steps):
    rows=[]
    for r in steps:
        e,eps,d = (number(r[name]) for name in ("rollout_error_l2","teacher_forced_l2","dynamics_induced_l2"))
        if any(x is None or x < 0 for x in (e,eps,d)):
            raise ValueError(f"Invalid nonnegative L2 inputs: {r['job_id']} horizon={r['horizon']}")
        interaction=e*e-eps*eps-d*d
        denominator=2*eps*d
        cosine=interaction/denominator if denominator>1e-12 else None
        cancellation=1-e/(eps+d) if eps+d>1e-12 else None
        triangle_valid=e<=eps+d+1e-5
        cosine_valid=cosine is None or -1-1e-4<=cosine<=1+1e-4
        rows.append(dict(job_id=r["job_id"],snapshot_sha256=r["snapshot_sha256"],bank_sha256=r["bank_sha256"],
                         method=r["method"],training_condition=r["training_condition"],bank_condition=r["bank_condition"],
                         adaptation_seed=r["adaptation_seed"],environment_steps=r["environment_steps"],
                         horizon=r["horizon"],start=r["start"],rollout_error_l2=e,
                         teacher_forced_l2=eps,dynamics_induced_l2=d,
                         alignment_cosine=cosine,error_interaction=interaction,cancellation_ratio=cancellation,
                         zero_alignment_denominator=denominator<=1e-12,
                         zero_cancellation_denominator=eps+d<=1e-12,
                         cosine_numerically_valid=cosine_valid,triangle_numerically_valid=triangle_valid))
    return rows


def alignment_summary(rows):
    groups=defaultdict(list)
    for r in rows:
        key=(r["training_condition"],r["bank_condition"],r["method"],r["adaptation_seed"],
             r["environment_steps"],r["horizon"],r["snapshot_sha256"],r["bank_sha256"])
        groups[key].append(r)
    out=[]
    names=("training_condition","bank_condition","method","adaptation_seed","environment_steps","horizon","snapshot_sha256","bank_sha256")
    for key,values in sorted(groups.items()):
        out.append(dict(zip(names,key),window_count=len(values),
                        alignment_cosine_mean=mean([v["alignment_cosine"] for v in values]),
                        alignment_cosine_sd=sd([v["alignment_cosine"] for v in values]),
                        alignment_valid_count=sum(v["alignment_cosine"] is not None for v in values),
                        error_interaction_mean=mean([v["error_interaction"] for v in values]),
                        cancellation_ratio_mean=mean([v["cancellation_ratio"] for v in values]),
                        zero_alignment_denominator_count=sum(v["zero_alignment_denominator"] for v in values),
                        cosine_invalid_count=sum(not v["cosine_numerically_valid"] for v in values),
                        triangle_invalid_count=sum(not v["triangle_numerically_valid"] for v in values)))
    return out


def optimization_paths(updates):
    groups=defaultdict(list)
    for r in updates: groups[r["run_id"]].append(r)
    result=[]
    for run_id,rows in sorted(groups.items()):
        path_length=0.0
        q_path_length=0.0
        for r in sorted(rows,key=lambda x:int(x["dynamics_optimizer_steps"] or 0)):
            du=number(r["dynamics_parameter_update_norm"])
            qu=number(r["q_parameter_update_norm"])
            path_length+=du or 0.0
            q_path_length+=qu or 0.0
            displacement=number(r["dynamics_displacement_from_initial"])
            result.append(dict(run_id=run_id,experiment=r["experiment"],method=r["method"],
                               training_condition=r["training_condition"],adaptation_seed=r["adaptation_seed"],
                               source_revision=r["source_revision"],environment_steps=r["environment_steps"],
                               dynamics_optimizer_steps=r["dynamics_optimizer_steps"],q_optimizer_steps=r["q_optimizer_steps"],
                               dynamics_cumulative_path_length=path_length,dynamics_net_displacement=displacement,
                               dynamics_displacement_over_path=(displacement/path_length if displacement is not None and path_length>0 else None),
                               dynamics_raw_gradient_norm=r["dynamics_raw_gradient_norm"],
                               dynamics_postclip_gradient_norm=r["dynamics_postclip_gradient_norm"],
                               dynamics_parameter_update_norm=du,sam_gradient_cosine=r["sam_gradient_cosine"],
                               q_raw_gradient_norm=r["q_raw_gradient_norm"],q_parameter_update_norm=qu,
                               q_cumulative_path_length=q_path_length,
                               backward_count=r["backward_count"],cumulative_backward_count=r["cumulative_backward_count"],
                               optimizer_runtime_seconds=r["optimizer_runtime_seconds"],
                               q_optimizer_runtime_seconds=r["q_optimizer_runtime_seconds"],
                               cumulative_optimizer_runtime_seconds=r["cumulative_optimizer_runtime_seconds"]))
    return result


def expanded_mismatches(pairs, original):
    previous={(r["training_condition"],r["adaptation_seed"],r["second_method"]):r for r in original}
    out=[]
    for r in pairs:
        dh,dp,dr=(number(r["delta_"+name]) for name in ("hessian","h3_mse","return_mean"))
        if any(x is None for x in (dh,dp,dr)):continue
        prior=previous.get((r["training_condition"],r["adaptation_seed"],r["sam_method"]))
        if dh<0 and dp<0 and dr<0:category="both_geometry_prediction_better_return_worse"
        elif (dh<0 or dp<0) and dr<0:category="original_mismatch"
        elif dr>0 and (dh<0 or dp<0):category="aligned_improvement_control"
        elif dr>0:category="return_improved_other"
        else:category="other"
        out.append(dict(r,category=category,in_original_11=prior is not None,
                        original_curvature_mismatch=prior["curvature_lower_but_return_lower"] if prior else False,
                        original_prediction_mismatch=prior["prediction_better_but_return_lower"] if prior else False,
                        p5_bc_diagnostic_priority=category in ("both_geometry_prediction_better_return_worse","aligned_improvement_control")))
    return out


def revision_protocol_rows(p3_roots):
    """Compare only D1-Adam manifests present in both source revisions."""
    representatives={}
    counts=defaultdict(int)
    for root in p3_roots:
        for path in Path(root).glob("runs/**/manifest.json"):
            if "D1-Adam" not in path.parts:continue
            data=json.loads(path.read_text())
            revision=data.get("source_revision")
            if revision:
                counts[revision]+=1
                cfg=data.get("configuration",{})
                item=dict(revision=revision,method="D1-Adam",
                    configuration_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
                    training_protocol_sha256=data.get("training_protocol_sha256"),
                    training_protocol_code_sha256=data.get("training_protocol_code_sha256"),
                    objective=cfg.get("consistency_coef"),optimizer=cfg.get("predictor_update_strategy"),
                    learning_rate=cfg.get("lr"),batch_size=cfg.get("batch_size"),
                    update_interval=cfg.get("update_every_decisions"),gradient_clip=cfg.get("grad_clip"),
                    manifest_path=str(path.resolve()))
                if revision in representatives:
                    for name in ("configuration_sha256","training_protocol_sha256","training_protocol_code_sha256"):
                        if representatives[revision][name]!=item[name]:
                            raise ValueError(f"Inconsistent {name} within revision {revision}")
                else:
                    representatives[revision]=item
    for revision,item in representatives.items():item["run_count"]=counts[revision]
    return list(representatives.values())


def _summarize(values):
    values=[number(v) for v in values]
    values=[v for v in values if v is not None and math.isfinite(v)]
    if not values:return "unavailable"
    return f"{mean(values):.4g} (SD {sd(values):.4g}, n={len(values)})" if len(values)>1 else f"{values[0]:.4g} (n=1)"


def render_correlation_heatmap(output,rows):
    """One coefficient per cell; n is the count used to estimate it."""
    output=Path(output)
    stem="F21-R_conditional_correlation"
    write_csv(output/(stem+"-source.csv"),rows)
    metrics=("hessian","input_jacobian","h1_mse","h3_mse","h5_mse","h10_mse","h20_mse")
    scopes=("pooled","within:torso_mass-k1.5","within:bthigh_damping-k0.5",
            "condition_centered","matched_SAM_minus_Adam","paired:torso_mass-k1.5","paired:bthigh_damping-k0.5")
    lookup={(r["scope"],r["metric"]):r for r in rows}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="700" viewBox="0 0 1300 700">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<text x="35" y="35" font-size="21" font-family="sans-serif" font-weight="600">F21-R · Conditional correlation with held-out return</text>',
         '<text x="35" y="58" font-size="12" font-family="sans-serif">Pearson r shown; Spearman and matched identities in source CSV. n = checkpoints or matched method pairs.</text>']
    for j,metric in enumerate(metrics):
        x=320+j*135
        svg.append(f'<text x="{x+60}" y="145" text-anchor="start" transform="rotate(-45 {x+60} 145)" font-size="11" font-family="sans-serif">{escape(metric)}</text>')
    for i,scope in enumerate(scopes):
        y=170+i*64
        svg.append(f'<text x="310" y="{y+31}" text-anchor="end" font-size="12" font-family="sans-serif">{escape(scope)}</text>')
        for j,metric in enumerate(metrics):
            row=lookup[(scope,metric)]
            value=number(row["pearson"])
            color="#eee" if value is None else (
                f'#{255-int(155*abs(value)):02x}{255-int(150*abs(value)):02x}ff' if value<0 else
                f'#{255-int(150*abs(value)):02x}ff{255-int(150*abs(value)):02x}')
            x=320+j*135
            svg.append(f'<rect x="{x}" y="{y}" width="127" height="58" fill="{color}"/>')
            label=format(value,".3g") if value is not None else "NA"
            svg.append(f'<text x="{x+63}" y="{y+27}" text-anchor="middle" font-size="13" font-family="sans-serif">{label}</text>')
            svg.append(f'<text x="{x+63}" y="{y+46}" text-anchor="middle" font-size="10" font-family="sans-serif">n={row["checkpoint_count"]}</text>')
    svg.append('</svg>')
    (output/(stem+".svg")).write_text("\n".join(svg)+"\n")


def figures(output, correlations, pairs, alignment, alignment_summary_rows, paths, mismatches):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    render_correlation_heatmap(out,correlations)
    render_scatter(out,"F23_paired_hessian_return","F23 · Paired SAM−Adam Hessian and return change",
                   pairs,"delta_hessian","delta_return_mean","training_condition")
    render_scatter(out,"F23_paired_h3_return","F23 · Paired SAM−Adam H3 MSE and return change",
                   pairs,"delta_h3_mse","delta_return_mean","training_condition")
    subset=[r for r in alignment_summary_rows if r["environment_steps"]=="10000" and
            r["training_condition"] in REPRESENTATIVE and r["bank_condition"]==r["training_condition"]]
    render_series(out,"F24_error_alignment","F24 · Error-vector alignment cosine",subset,
                  "horizon","alignment_cosine_mean","method")
    render_series(out,"F25_error_cancellation","F25 · Error cancellation ratio",subset,
                  "horizon","cancellation_ratio_mean","method")
    focus=[r for r in paths if r["experiment"]=="e2-shifted" and r["training_condition"] in REPRESENTATIVE
           and int(r["dynamics_optimizer_steps"] or 0)%10==0]
    focus=[dict(r,series=r["method"]+" / "+r["training_condition"]) for r in focus]
    render_series(out,"F26_parameter_path","F26 · Net displacement / cumulative path",focus,
                  "dynamics_optimizer_steps","dynamics_displacement_over_path","series")
    render_scatter(out,"F27_dynamics_gradient_update","F27 · Dynamics gradient norm and update norm",focus,
                   "dynamics_raw_gradient_norm","dynamics_parameter_update_norm","method")
    q=[r for r in focus if number(r["q_raw_gradient_norm"]) is not None and number(r["q_parameter_update_norm"]) is not None]
    render_scatter(out,"F27_q_gradient_update","F27 · Q gradient norm and update norm",q,
                   "q_raw_gradient_norm","q_parameter_update_norm","method")
    sam=[r for r in focus if number(r["sam_gradient_cosine"]) is not None]
    render_series(out,"F27_sam_gradient_cosine","F27 · SAM gradient cosine trajectory",sam,
                  "dynamics_optimizer_steps","sam_gradient_cosine","method")
    return len(list(out.glob("F*.svg")))


def run(integrated_root, propagation_steps, p3_roots, output):
    root=Path(integrated_root);output=Path(output)
    if output.exists():raise FileExistsError(output)
    input_paths={name:root/"tables"/(name+".csv") for name in
                 ("integrated_checkpoint_metrics","training_optimizer_updates","selected_mismatch_cases")}
    input_paths["propagation_steps"]=Path(propagation_steps)
    for path in input_paths.values():
        if not path.is_file():raise FileNotFoundError(path)
    output.mkdir(parents=True)
    integrated=read_csv(input_paths["integrated_checkpoint_metrics"])
    checkpoints=checkpoint_metrics(integrated)
    pairs=paired_changes(checkpoints)
    correlations=conditional_correlations(checkpoints,pairs)
    alignment=error_alignment(read_csv(input_paths["propagation_steps"]))
    alignment_summaries=alignment_summary(alignment)
    paths=optimization_paths(read_csv(input_paths["training_optimizer_updates"]))
    original=read_csv(input_paths["selected_mismatch_cases"])
    mismatches=expanded_mismatches(pairs,original)
    protocols=revision_protocol_rows(p3_roots)
    tables=dict(conditional_correlations=correlations,paired_metric_changes=pairs,
                error_alignment=alignment,error_alignment_summary=alignment_summaries,
                optimization_path_metrics=paths,expanded_mismatch_cases=mismatches,
                revision_protocol_comparison=protocols)
    for name,rows in tables.items():write_csv(output/"tables"/(name+".csv"),rows)
    figure_count=figures(output/"figures",correlations,pairs,alignment,alignment_summaries,paths,mismatches)
    both=[r for r in mismatches if r["category"]=="both_geometry_prediction_better_return_worse"]
    controls=[r for r in mismatches if r["category"]=="aligned_improvement_control"]
    v9_findings=(root/"research_findings.md").read_text()
    findings=["","## P4C-1 Addendum: conditional and functional analysis","",
              f"- Matched representative 10k checkpoints: {len(checkpoints)}; SAM−Adam method-family pairs: {len(pairs)}.",
              "- Pooled, within-condition, condition-centered and matched-pair Pearson/Spearman values are in `tables/conditional_correlations.csv`. Each horizon uses each checkpoint once.",
              f"- Window-level error alignment: {len(alignment)} records; zero cosine denominator: {sum(r['zero_alignment_denominator'] for r in alignment)}, invalid cosine: {sum(not r['cosine_numerically_valid'] for r in alignment)}, triangle violations: {sum(not r['triangle_numerically_valid'] for r in alignment)}.",
              f"- Existing mismatch cases retained: {sum(r['in_original_11'] for r in mismatches)}/{len(original)}; simultaneous Hessian and H3 decrease with return decrease: {len(both)}; return-improved comparison cases: {len(controls)}.",
              f"- Optimizer update rows: {len(paths)}. Dynamics path length is the sum of observed update norms; displacement/path length is evaluated at each actual update.",
              f"- Protocol revisions: {len(protocols)}. Shared protocol SHA: {len({r['training_protocol_sha256'] for r in protocols})==1}; D1-Adam configuration SHA equal: {len({r['configuration_sha256'] for r in protocols})==1}.",
              "","### Conditional relationship examples","",]
    for metric in ("hessian","input_jacobian","h1_mse","h3_mse","h5_mse","h10_mse","h20_mse"):
        vals=[r for r in correlations if r["metric"]==metric]
        pooled=next(r for r in vals if r["scope"]=="pooled")
        centered=next(r for r in vals if r["scope"]=="condition_centered")
        paired=next(r for r in vals if r["scope"]=="matched_SAM_minus_Adam")
        findings.append(f"- {metric}: pooled r={number(pooled['pearson']):.3g}; centered r={number(centered['pearson']):.3g}; matched Δ r={number(paired['pearson']):.3g} (descriptive).")
    findings += ["","### Error alignment and optimization","",
                 "The cosine and cancellation terms were computed on each original P5-A window/transition L2 triplet before aggregation.",
                 f"- H3 alignment cosine: {_summarize(r['alignment_cosine'] for r in alignment if r['horizon']=='3' and r['environment_steps']=='10000')}.",
                 f"- H20 cancellation ratio: {_summarize(r['cancellation_ratio'] for r in alignment if r['horizon']=='20' and r['environment_steps']=='10000')}.",
                 "- Saved gradient norms describe magnitude; these data do not provide gradient variance. The return mismatch cases are P5-B/C diagnostic targets, not causal findings."]
    (output/"research_findings.md").write_text(v9_findings+"\n".join(findings)+"\n")
    v9_limits=(root/"limitations.md").read_text()
    limitations=["","## P4C-1 Addendum limitations","",
                 "- Conditional correlation is descriptive with two representative physical conditions and three adaptation seeds. Condition centering does not remove method or seed confounding.",
                 "- Matched SAM−Adam changes are observational; training objectives and checkpoint sampling remain as recorded.",
                 "- Error-vector cosine is undefined when teacher-forced or dynamics-induced error norm is zero; those rows retain a null cosine and explicit flag.",
                 "- Path length is accumulated from saved update norms, not reconstructed parameter vectors. Displacement uses the logged distance from the run initialization.",
                 "- Shared protocol/config hashes establish manifest agreement for D1-Adam across the two source revisions; they do not prove all executable code paths identical."]
    (output/"limitations.md").write_text(v9_limits+"\n".join(limitations)+"\n")
    manifest=dict(schema_version=1,integrated_root=str(root.resolve()),propagation_steps=str(Path(propagation_steps).resolve()),
                  p3_roots=[str(Path(x).resolve()) for x in p3_roots],rows={k:len(v) for k,v in tables.items()},
                  figure_count=figure_count,prior_figures_regenerated=False)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest

"""Queue the 288 E2/E3/E4 adaptation runs on independently assigned GPUs.

The user starts this launcher on the training server. It never starts training
when invoked with ``status`` or ``plan``.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/nsgym/configs"
METHODS = ("D1-Adam", "D1-SAM", "DQ1-Adam", "DQ1-SAM",
           "DH-Adam", "DH-SAM", "DQH-Adam", "DQH-SAM")
SEEDS = (42000001, 42000002, 42000003)
RADII = (0.000025, 0.0001, 0.001, 0.005)
PARAMETERS = ("bthigh_damping", "torso_mass")
SEVERITIES = (0.5, 0.75, 1.25, 1.5, 2.0)
PROTOCOL = CONFIG / "common_training_protocol_v1.json"
MONITOR = CONFIG / "eight_methods/training_prediction_monitor_v1.json"
NOMINAL = ROOT / "results/nsgym/tdmpc2-nominal-750k/checkpoint-000750000"
REFERENCE = ROOT / "results/nsgym/physical-reference-750k"
TTT_RUNS = ROOT / "results/nsgym/dynamics-only-adam/runs/fixed-decision"


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def clean_revision():
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    if dirty:
        raise RuntimeError("Commit all source/config changes before launching: " + dirty[:500])
    return revision()


def config_for(method):
    stem = method.split("-")[0].lower()
    if stem == "d1":
        return CONFIG / "eight_methods/d1_10k.json"
    return CONFIG / f"e234/{stem}_10k_clip10.json"


def tasks():
    result = []
    for parameter in PARAMETERS:
        for severity in SEVERITIES:
            for method in METHODS:
                for seed in SEEDS:
                    result.append(dict(experiment="e2-shifted", parameter=parameter,
                                       severity=severity, method=method, seed=seed,
                                       radius=0.01 if method.endswith("SAM") else 0.0))
    for method in METHODS:
        for seed in SEEDS:
            result.append(dict(experiment="e3-nominal", parameter="torso_mass",
                               severity=1.0, method=method, seed=seed,
                               radius=0.01 if method.endswith("SAM") else 0.0))
    for parameter, severity in (("torso_mass", 1.5), ("bthigh_damping", 0.5)):
        for radius in RADII:
            for seed in SEEDS:
                result.append(dict(experiment="e4-sam-radius", parameter=parameter,
                                   severity=severity, method="D1-SAM", seed=seed,
                                   radius=radius))
    assert len(result) == 288 and len({task_id(t) for t in result}) == 288
    return result


def task_id(t):
    ratio = format(t["severity"], "g").replace(".", "p")
    radius = format(t["radius"], ".8g").replace(".", "p")
    return f'{t["experiment"]}/{t["method"]}/{t["parameter"]}-k{ratio}/r{radius}-seed{t["seed"]}'


def child_name(t):
    prefix = f'{t["parameter"]}-k{t["severity"]:g}'
    if t["method"].startswith("D1-"):
        return f'{prefix}-decision-seed{t["seed"]}'
    return f'{prefix}-dynamics-q-seed{t["seed"]}'


def expected_config(t):
    c = read(config_for(t["method"]))
    c["predictor_update_strategy"] = "sam_adam" if t["method"].endswith("SAM") else "adam"
    c["sam_radius"] = t["radius"]
    if not t["method"].startswith("D1-"):
        c["environment_mode"] = "nominal" if t["experiment"] == "e3-nominal" else "fixed"
    return c


def compatible(child, t, nominal_sha, *, deep=True):
    try:
        m, done = read(child / "manifest.json"), read(child / "completion.json")
        if done.get("status") != "PASS" or m.get("checkpoint_sha256") != nominal_sha:
            return False
        identity = m["identity"]
        if (identity["parameter"], identity["severity"], identity["adaptation_seed"]) != (
                t["parameter"], t["severity"], t["seed"]):
            return False
        if identity["schedule"] != ("nominal" if t["experiment"] == "e3-nominal" else "fixed"):
            return False
        if identity["method"] != ("decision" if t["method"].startswith("D1-") else t["method"].split("-")[0].lower()):
            return False
        expected = expected_config(t)
        if any(m["configuration"].get(k) != v for k, v in expected.items()):
            return False
        if m.get("training_protocol_sha256") != sha(PROTOCOL):
            return False
        if m.get("prediction_monitor_settings") != read(MONITOR):
            return False
        sources = m.get("prediction_monitor") or []
        if {entry.get("label") for entry in sources} != {"nominal", "shifted"}:
            return False
        for entry in sources:
            bank = REFERENCE / ("bank" if entry["label"] == "nominal" else "nonstationary-fixed")
            if entry.get("index_sha256") != sha(bank / "dataset_index.json"):
                return False
        if not (child / "training_prediction.csv").is_file():
            return False
        if deep:
            for source, digest in m["source_hashes"].items():
                path = Path(source)
                if not path.is_absolute():
                    path = ROOT / path
                if not path.is_file() or sha(path) != digest:
                    return False
        final = child / "snapshot-0010000.pt"
        if not final.is_file():
            return False
        if t["method"].startswith("D1-"):
            return done["metrics"]["adaptation_transitions"] == 10000
        return done["transitions"] == 10000 and (not deep or done["snapshot_sha256"] == sha(final))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def command(t, output, gpu):
    base = [sys.executable]
    d1 = t["method"].startswith("D1-")
    base += [str(ROOT / ("experiments/nsgym/scripts/run_dynamics_only_ttt.py" if d1 else
                         "experiments/nsgym/scripts/run_dynamics_q.py")), "run",
             "--config", str(config_for(t["method"])), "--checkpoint", str(NOMINAL),
             "--output", str(output), "--parameter", t["parameter"],
             "--severity", str(t["severity"]), "--seed", str(t["seed"]),
             "--predictor-strategy", "sam_adam" if t["method"].endswith("SAM") else "adam",
             "--sam-radius", str(t["radius"]), "--training-protocol", str(PROTOCOL),
             "--prediction-monitor-config", str(MONITOR),
             "--nominal-bank-dir", str(REFERENCE / "bank"),
             "--shifted-bank-dir", str(REFERENCE / "nonstationary-fixed")]
    if d1:
        base += ["--method", "decision", "--schedule",
                 "nominal" if t["experiment"] == "e3-nominal" else "fixed"]
    else:
        base += ["--reference", str(REFERENCE), "--ttt-runs", str(TTT_RUNS),
                 "--environment-mode", "nominal" if t["experiment"] == "e3-nominal" else "fixed",
                 "--gpu", str(gpu), "--allow-shared-gpu"]
    if output.exists():
        base.append("--resume")
    return base


def gpu_free_mib(gpu):
    output = subprocess.check_output(["nvidia-smi", f"--id={gpu}",
        "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return int(output.strip())


def completion_path(root, queue, t, *, deep=True):
    local = root / "runs" / task_id(t) / child_name(t)
    if compatible(local, t, queue["nominal_sha256"], deep=deep):
        return local
    external = queue.get("reused", {}).get(task_id(t))
    if external and compatible(Path(external), t, queue["nominal_sha256"], deep=deep):
        return Path(external)
    return None


def summary(root, queue, *, deep=True):
    counts = {"complete": 0, "pending": 0, "reused": 0}
    for t in queue["tasks"]:
        path = completion_path(root, queue, t, deep=deep)
        if path:
            counts["complete"] += 1
            if task_id(t) in queue.get("reused", {}) and path == Path(queue["reused"][task_id(t)]):
                counts["reused"] += 1
        else:
            counts["pending"] += 1
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "status"))
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--gpus", default="1,2,3", help="GPU IDs; default protects GPU 0")
    p.add_argument("--workers-per-gpu", type=int, default=1)
    p.add_argument("--min-free-mib", type=int, default=40000)
    p.add_argument("--reuse-root", type=Path, action="append", default=[],
                   help="Search existing completed runs; strict manifest and snapshot checks apply")
    a = p.parse_args()
    root = a.output_root.resolve()
    queue_file = root / "queue.json"
    if a.action == "status":
        queue = read(queue_file)
        state = read(root / "state.json") if (root / "state.json").is_file() else {}
        counts = summary(root, queue, deep=False)
        by_gpu = {}
        for item in state.get("completed", {}).values():
            gpu = str(item["gpu"])
            by_gpu.setdefault(gpu, dict(runs=0, seconds=0.0))
            by_gpu[gpu]["runs"] += 1
            by_gpu[gpu]["seconds"] += item["seconds"]
        for value in by_gpu.values():
            value["runs_per_hour"] = round(3600 * value["runs"] / value["seconds"], 2)
        print(json.dumps(dict(revision=queue["revision"], targets=len(queue["tasks"]),
                              counts=counts, live=state.get("live", {}),
                              failed=state.get("failed", {}),
                              waiting=state.get("waiting", {}), by_gpu=by_gpu,
                              launcher_pid=state.get("launcher_pid"),
                              elapsed_seconds=state.get("elapsed_seconds")), indent=2))
        return
    if a.workers_per_gpu < 1:
        p.error("--workers-per-gpu must be positive")
    gpus = [int(x) for x in a.gpus.split(",")]
    if len(set(gpus)) != len(gpus):
        p.error("GPU IDs must be distinct")
    rev = clean_revision()
    for required in (NOMINAL / "model.pt", REFERENCE / "bank/dataset_index.json",
                     REFERENCE / "nonstationary-fixed/dataset_index.json", PROTOCOL, MONITOR):
        if not required.is_file():
            raise FileNotFoundError(required)
    nominal_sha = sha(NOMINAL / "model.pt")
    planned = dict(schema_version=1, revision=rev, nominal_sha256=nominal_sha,
                   tasks=tasks(), reuse_roots=[str(path.resolve()) for path in a.reuse_root])
    if queue_file.exists():
        queue = read(queue_file)
        if {k:v for k,v in queue.items() if k != "reused"} != planned:
            raise RuntimeError("Existing queue differs; use its original revision or a new output root")
    else:
        candidates = {}
        for source in a.reuse_root:
            for manifest in source.resolve().rglob("manifest.json"):
                candidates.setdefault(manifest.parent.name, []).append(manifest.parent)
        reused = {}
        for t in planned["tasks"]:
            for child in candidates.get(child_name(t), []):
                if compatible(child, t, nominal_sha):
                    reused[task_id(t)] = str(child)
                    break
        planned["reused"] = reused
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(queue_file, planned)
        queue = planned
    counts = summary(root, queue)
    print(json.dumps(dict(revision=rev, targets=288, by_experiment={
        "e2-shifted": 240, "e3-nominal": 24, "e4-sam-radius": 24}, **counts,
        gpus=gpus, workers_per_gpu=a.workers_per_gpu), flush=True))
    if a.action == "plan":
        return
    lock_file = (root / "launcher.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another launcher already owns this queue")
    old_state_file = root / "state.json"
    if old_state_file.is_file():
        for item in read(old_state_file).get("live", {}).values():
            try:
                os.kill(item["pid"], 0)
            except ProcessLookupError:
                continue
            raise RuntimeError(f'Previous run PID {item["pid"]} is still alive; refusing duplicate launch')
    lock_file.write(str(os.getpid()) + "\n")
    lock_file.flush()
    pending = [t for t in queue["tasks"] if not completion_path(root, queue, t)]
    state = dict(started_at=time.time(), launcher_pid=os.getpid(), live={}, waiting={},
                 failed={}, completed={}, elapsed_seconds=0)
    gate = threading.Lock()
    stop = threading.Event()
    children = {}

    def save():
        state["elapsed_seconds"] = round(time.time() - state["started_at"], 1)
        atomic_json(root / "state.json", state)

    def shutdown(signum, _frame):
        stop.set()
        with gate:
            for proc in children.values():
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    save()

    def worker(gpu):
        while not stop.is_set():
            with gate:
                if not pending:
                    return
                t = pending.pop(0)
            key = task_id(t)
            output = root / "runs" / key
            log = root / "logs" / (key.replace("/", "__") + ".log")
            try:
                if revision() != rev:
                    raise RuntimeError("Checkout revision changed during queue")
                while not stop.is_set():
                    free = gpu_free_mib(gpu)
                    if free >= a.min_free_mib:
                        break
                    with gate:
                        state["waiting"][key] = dict(gpu=gpu, free_mib=free,
                            minimum_free_mib=a.min_free_mib)
                        save()
                    stop.wait(30)
                if stop.is_set():
                    raise RuntimeError("Launcher stopped before run started")
                with gate:
                    state["waiting"].pop(key, None)
                    save()
                log.parent.mkdir(parents=True, exist_ok=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                cmd = command(t, output, gpu)
                started = time.monotonic()
                with log.open("a") as stream:
                    stream.write(json.dumps(dict(command=cmd, revision=rev, gpu=gpu)) + "\n")
                    stream.flush()
                    env = dict(os.environ, PYTHONPATH=str(ROOT / "tdmpc2"), PYTHONUNBUFFERED="1",
                               CUDA_VISIBLE_DEVICES=str(gpu))
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                    with gate:
                        children[key] = proc
                        state["live"][key] = dict(pid=proc.pid, gpu=gpu, log=str(log))
                        save()
                    code = proc.wait()
                if code != 0 or not compatible(output / child_name(t), t, nominal_sha):
                    raise RuntimeError(f"exit={code}; completion/manifest incompatible")
                with gate:
                    state["completed"][key] = dict(gpu=gpu, pid=proc.pid,
                        seconds=round(time.monotonic()-started, 2))
                    print(f'PASS gpu={gpu} pid={proc.pid} run={key} '
                          f'seconds={state["completed"][key]["seconds"]}', flush=True)
            except Exception as exc:
                with gate:
                    state["failed"][key] = str(exc)
                    print(f'FAIL gpu={gpu} run={key} error={exc}', flush=True)
            finally:
                with gate:
                    children.pop(key, None)
                    state["live"].pop(key, None)
                    state["waiting"].pop(key, None)
                    save()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=False)
               for gpu in gpus for _ in range(a.workers_per_gpu)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    final = summary(root, queue, deep=False)
    atomic_json(root / "queue_completion.json", dict(
        status="PASS" if final["pending"] == 0 else "PARTIAL",
        revision=rev, launcher_pid=os.getpid(), completed=final["complete"],
        reused=final["reused"], pending=final["pending"], failed=state["failed"],
        elapsed_seconds=state["elapsed_seconds"]))
    print(json.dumps(dict(**final, failed=state["failed"], elapsed_seconds=state["elapsed_seconds"])))
    if final["pending"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

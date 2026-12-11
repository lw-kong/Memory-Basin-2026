"""Four independent GPU workers. Use nohup around 'run' on Linux."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from config import DEFAULT, EXPERIMENTS
from runtime import HERE, timestamp, write_json


def eta_text(row):
    value = row.get("progress", {}).get("eta_stage_seconds")
    return "estimating" if value is None else f"{value:.1f}s"


def latest_status(directory):
    candidates = [directory / "status.json", *directory.glob("status_fallback_*.json")]
    values = []
    for path in candidates:
        try:
            values.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return max(values, key=lambda x: x.get("updated_utc", "")) if values else dict(state="not_started")


def status(directory):
    plan = json.loads((directory / "tasks.json").read_text(encoding="utf-8"))
    manager_path = directory / "manager_status.json"
    manager = json.loads(manager_path.read_text(encoding="utf-8")) if manager_path.exists() else {}
    terminal = {r["name"]: r for r in manager.get("tasks", [])} if manager.get("state") in ("completed", "failed", "stopped") else {}
    rows = []
    for task in plan["tasks"]:
        record = latest_status(directory / task["name"])
        if task["name"] in terminal:
            record = terminal[task["name"]]
        rows.append(dict(record, experiment=task["experiment"], seed=task["seed"], gpu=task["gpu"]))
    print(json.dumps(rows, indent=2, ensure_ascii=False), flush=True)
    return rows


def stop(directory):
    plan = json.loads((directory / "tasks.json").read_text(encoding="utf-8"))
    (directory / "STOP").touch()
    for task in plan["tasks"]:
        child = directory / task["name"]
        if child.is_dir():
            (child / "STOP").touch()
    print("STOP requested only for this batch; children save at the next safe boundary.", flush=True)


def run(a):
    directory = a.output_dir.resolve()
    if a.resume:
        plan = json.loads((directory / "tasks.json").read_text(encoding="utf-8"))
    else:
        if len(a.gpus) != len(a.experiments) or len(set(a.gpus)) != len(a.gpus) or len(set(a.experiments)) != len(a.experiments):
            raise ValueError("Need one unique GPU per unique experiment")
        if any(g < 0 for g in a.gpus) or a.threads < 1 or a.log_seconds <= 0:
            raise ValueError("Invalid GPU/threads/heartbeat")
        directory.mkdir(parents=True, exist_ok=False)
        plan = dict(version="v7-BetterLT", cpu_check=a.cpu_check, smoke=a.smoke, no_plots=a.no_plots,
            threads=a.threads, log_seconds=a.log_seconds, tasks=[dict(seed=a.seed, gpu=g, name=e, experiment=e, **EXPERIMENTS[e]) for g, e in zip(a.gpus, a.experiments)])
        write_json(directory / "tasks.json", plan)
    # Atomic exclusive lock prevents two launchers from resuming the same files.
    lock = directory / "manager.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    write_json(directory / "manager_pid.json", dict(pid=os.getpid(), started_utc=timestamp()))
    children, logs, stopping = {}, [], [False]
    prior = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        prior[sig] = signal.getsignal(sig)
        signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
    started, last, stop_sent = time.monotonic(), 0., False
    try:
        if a.resume and (directory / "STOP").exists():
            (directory / "STOP").rename(directory / f"STOP_acknowledged_{timestamp()}")
        for task in plan["tasks"]:
            child = directory / task["name"]
            if a.resume and latest_status(child).get("state") == "completed":
                continue
            args = [sys.executable, "-u", str(HERE / "run_train.py"), "--output-dir", str(child),
                    "--device", "cpu" if plan["cpu_check"] else "cuda"]
            if a.resume and (child / "checkpoint_last.pt").is_file():
                args += ["--resume"]
            else:
                if child.exists():
                    # Failed initialization is preserved; do not overwrite it.
                    child.rename(directory / f"{task['name']}_before_restart_{timestamp()}")
                args += ["--experiment", task["experiment"], "--seed", str(task["seed"]), "--threads", str(plan["threads"]),
                         "--log-seconds", str(plan["log_seconds"])]
                if plan["smoke"]:
                    args += ["--smoke"]
                if plan["no_plots"]:
                    args += ["--no-plots"]
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS=str(plan["threads"]), MKL_NUM_THREADS=str(plan["threads"]), PYTHONUNBUFFERED="1")
            if not plan["cpu_check"]:
                env["CUDA_VISIBLE_DEVICES"] = str(task["gpu"])
            logfile = (directory / f"{task['name']}.stdout.log").open("a", encoding="utf-8")
            logs.append(logfile)
            process = subprocess.Popen(args, cwd=HERE, env=env, stdin=subprocess.DEVNULL,
                                       stdout=logfile, stderr=subprocess.STDOUT)
            children[task["name"]] = process
            print(f"started seed={task['seed']} physical_gpu={task['gpu']} pid={process.pid}", flush=True)
        while True:
            if not stop_sent and (stopping[0] or (directory / "STOP").exists()):
                stop(directory)
                stopping[0] = False
                stop_sent = True
            if stop_sent:
                for task in plan["tasks"]:
                    child = directory / task["name"]
                    if child.exists():
                        (child / "STOP").touch()
            states = []
            for task in plan["tasks"]:
                row = latest_status(directory / task["name"])
                process = children.get(task["name"])
                code = None if process is None else process.poll()
                if code is not None and (code != 0 or row.get("state") not in ("completed", "stopped")):
                    row = dict(row, state="failed", returncode=code)
                states.append(dict(name=task["name"], seed=task["seed"], gpu=task["gpu"], **row))
                try:
                    live = json.loads((directory / task["name"] / "progress.json").read_text(encoding="utf-8"))
                    states[-1]["progress"] = live
                except (OSError, ValueError):
                    pass
            alive = any(p.poll() is None for p in children.values())
            now = time.monotonic()
            if now - last >= plan["log_seconds"] or not alive:
                completed = sum(s["state"] == "completed" for s in states)
                failures = sum(s["state"] == "failed" for s in states)
                print(f"[{timestamp()}] batch progress={completed}/{len(states)} elapsed={now-started:.1f}s failures={failures} "
                      + " ".join(f"{s['name']}:{s['state']}({s.get('completed_updates',0)}/{s.get('total_updates','?')})"
                          f" stage={s.get('progress',{}).get('stage','initializing')}"
                          f" eta_stage~{eta_text(s)}" for s in states), flush=True)
                write_json(directory / "manager_status.json", dict(state="running" if alive else
                    ("completed" if completed == len(states) else "failed" if failures else "stopped"),
                    elapsed_seconds=now-started, completed=completed, failures=failures, tasks=states))
                last = now
            if not alive:
                return 0 if all(s["state"] in ("completed", "stopped") for s in states) else 1
            time.sleep(.5)
    finally:
        # On manager errors, request graceful stop and reap our children.
        for name, process in children.items():
            if process.poll() is None:
                child = directory / name
                if child.exists():
                    (child / "STOP").touch()
                process.terminate()
        for process in children.values():
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        for stream in logs:
            stream.close()
        lock.unlink(missing_ok=True)
        for sig, handler in prior.items():
            signal.signal(sig, handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("run", "status", "stop"):
        q = sub.add_parser(command)
        q.add_argument("--output-dir", type=Path, required=True)
        if command == "run":
            q.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
            q.add_argument("--experiments", choices=list(EXPERIMENTS), nargs="+", default=list(EXPERIMENTS))
            q.add_argument("--seed", type=int, default=DEFAULT["seed"])
            q.add_argument("--threads", type=int, default=2)
            q.add_argument("--log-seconds", type=float, default=10.)
            q.add_argument("--resume", action="store_true")
            q.add_argument("--smoke", action="store_true")
            q.add_argument("--cpu-check", action="store_true", help="CPU subprocess smoke checks only")
            q.add_argument("--no-plots", action="store_true")
    a = p.parse_args()
    if a.command == "run":
        if a.cpu_check and not a.smoke:
            p.error("--cpu-check requires --smoke")
        sys.exit(run(a))
    elif a.command == "status":
        status(a.output_dir.resolve())
    else:
        stop(a.output_dir.resolve())


if __name__ == "__main__":
    main()

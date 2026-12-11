"""Train one seed; full-state feedback, clean validation, resumable checkpoints."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import traceback
import numpy as np
import torch
from config import DEFAULT, EXPERIMENTS, smoke_config
from data import P6aData
from model import make_model
from protocol import training_losses, evaluate
from runtime import HERE, Progress, atomic_replace, setup, resolve_device, environment, snapshot, timestamp, write_json


def save_checkpoint(path, model, optimizer, config, step, sample_rng, noise_rng, best_score, best_step, data, source, elapsed):
    payload = dict(format_version=7, dataset="P6a", architecture=config["architecture"], config=config, step=step,
        model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        sample_rng_state=sample_rng.bit_generator.state, noise_rng_state=noise_rng.bit_generator.state,
        torch_rng_state=torch.get_rng_state(), best_validation_score=best_score, best_step=best_step,
        data_cycles=data.cycles, data_source_ids=data.source_ids, data_source=source,
        accumulated_elapsed_seconds=elapsed,
        cuda_rng_state_all=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    atomic_replace(temporary, path)


def train(config, directory, device, *, resume=False, stop_after=None):
    """An exclusive sibling lock also covers resume before files are changed."""
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock = directory.with_name(directory.name + ".training.lock")
    with lock.open("x", encoding="utf-8") as stream:
        import os
        stream.write(str(os.getpid()))
    try:
        return _train(config, directory, device, resume=resume, stop_after=stop_after)
    finally:
        lock.unlink(missing_ok=True)


def _train(config, directory, device, *, resume=False, stop_after=None):
    directory = Path(directory).resolve()
    device = resolve_device(device)
    payload = None
    if resume:
        from run_test import load_checkpoint
        payload = load_checkpoint(directory / "checkpoint_last.pt")
        config = dict(payload["config"])
        if (directory / "summary.json").exists() and (directory / "status.json").exists():
            status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
            if status["state"] == "completed":
                print(f"Already completed: {directory}", flush=True)
                return directory
        # Resume must use exactly the frozen implementation, not silently newer code.
        hashes = json.loads((directory / "source_sha256.json").read_text(encoding="utf-8"))
        for name, expected in hashes.items():
            if name.endswith((".py", ".npz", ".json")) and name != "delivery_manifest.json":
                if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Resume source differs: {name}; restore the saved source_snapshot first")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        config = dict(config)
        config["output_dir"] = str(directory)
        write_json(directory / "config.json", config)
        snapshot(directory)
    setup(config["seed"], device, config["threads"])
    write_json(directory / f"environment_{timestamp()}.json", environment(device))
    data, source = P6aData.load()
    write_json(directory / "data_source.json", source)
    model = make_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    sample_seed, noise_seed = np.random.SeedSequence(config["seed"]).spawn(2)
    sample_rng, noise_rng = np.random.default_rng(sample_seed), np.random.default_rng(noise_seed)
    completed, best_step, best_score, previous_elapsed = 0, None, float("inf"), 0.
    if payload:
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        sample_rng.bit_generator.state = payload["sample_rng_state"]
        noise_rng.bit_generator.state = payload["noise_rng_state"]
        torch.set_rng_state(payload["torch_rng_state"])
        if device == "cuda" and payload["cuda_rng_state_all"] is not None:
            torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])
        completed, best_step, best_score = payload["step"], payload["best_step"], payload["best_validation_score"]
        previous_elapsed = payload["accumulated_elapsed_seconds"]
        if (directory / "STOP").exists():
            (directory / "STOP").rename(directory / f"STOP_acknowledged_{timestamp()}")
    progress = Progress(directory, config["log_seconds"])
    progress.elapsed_offset = previous_elapsed
    stop_requested = [False]
    prior_signals = {}
    for name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, name)
        prior_signals[sig] = signal.getsignal(sig)
        signal.signal(sig, lambda *_: stop_requested.__setitem__(0, True))
    def save_last():
        save_checkpoint(directory / "checkpoint_last.pt", model, optimizer, config, completed,
            sample_rng, noise_rng, best_score, best_step, data, source, progress.elapsed)
    def should_stop():
        return (stop_requested[0] or (directory / "STOP").exists() or
                ((directory.parent / "tasks.json").exists() and (directory.parent / "STOP").exists()))
    fields = ["step", "tf_mse", "cl_mse", "cl_weight", "loss", "lr", "grad_norm", "val_score", "elapsed_seconds"]
    metrics = directory / "metrics.csv"
    if resume and metrics.exists():
        shutil.copy2(metrics, directory / f"metrics_before_resume_{timestamp()}.csv")
        with metrics.open(newline="", encoding="utf-8") as stream:
            retained = [r for r in csv.DictReader(stream) if int(r["step"]) <= completed]
        with metrics.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(retained)
    try:
        progress.phase("training", config["steps"], completed)
        progress.log(f"seed={config['seed']} device={device} parameters={sum(p.numel() for p in model.parameters())} "
                     f"window_state={config['context_length']*config['input_dim']} resume={resume}", True)
        with metrics.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if metrics.stat().st_size == 0:
                writer.writeheader()
            for step in range(completed + 1, config["steps"] + 1):
                if should_stop():
                    save_last()
                    progress.status("stopped", stage="training", completed_updates=completed, total_updates=config["steps"])
                    return directory
                model.train()
                fraction = (step - 1) / max(1, config["steps"] - 1)
                lr = config["min_lr"] + .5 * (config["lr"] - config["min_lr"]) * (1 + math.cos(math.pi * fraction))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                weight = config["rollout_weight"] * min(1., max(0., (step - config["tf_only_steps"]) / max(1, config["ramp_steps"])))
                length = config["context_length"] + max(config["tf_windows"], config["rollout_steps"], config["noise_draw_steps"])
                progress.training_phase(step, config)
                clean = data.train_batch(config["memories"], config["batch_size"], length, sample_rng, device)
                optimizer.zero_grad(set_to_none=True)
                tf, cl = training_losses(model, clean, config, weight, noise_rng)
                loss = tf + weight * cl
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at update {step}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                completed = step
                detail = f"loss={float(loss):.6g} tf={float(tf):.6g} cl={float(cl):.6g} failures=0"
                progress.advance(step, detail)
                val_score = None
                if step == 1 or step % config["eval_every"] == 0 or step == config["steps"]:
                    progress.status("running", stage="validation", completed_updates=step, total_updates=config["steps"])
                    summary, _, _ = evaluate(model, config, data, split="validation", steps=config["val_steps"],
                        phase_count=config["val_phases"], device=device, progress=progress)
                    val_score = summary["score_worst_memory_mean_nrmse"]
                    if val_score is not None and val_score < best_score:
                        best_score, best_step = val_score, step
                        save_checkpoint(directory / "checkpoint_best.pt", model, optimizer, config, step,
                            sample_rng, noise_rng, best_score, best_step, data, source, progress.elapsed)
                        write_json(directory / "validation_best.json", summary)
                    write_json(directory / "validation_last.json", summary)
                    progress.training_phase(step, config, done=step, detail=detail)
                    progress.log(f"validation={val_score} best_step={best_step}", True)
                writer.writerow(dict(step=step, tf_mse=float(tf), cl_mse=float(cl) if weight else None,
                    cl_weight=weight, loss=float(loss), lr=lr, grad_norm=float(norm), val_score=val_score,
                    elapsed_seconds=progress.elapsed))
                stream.flush()
                if step == 1 or step % config["eval_every"] == 0 or step == config["steps"]:
                    save_last()
                progress.status("running", stage="training", completed_updates=step, total_updates=config["steps"],
                    best_step=best_step, best_validation_score=best_score, failures=0)
                if stop_after is not None and completed >= stop_after:
                    stop_requested[0] = True
            if should_stop():
                save_last()
                progress.status("stopped", stage="training", completed_updates=completed, total_updates=config["steps"])
                return directory
        if best_step is None:
            raise FloatingPointError("No finite validation candidate; last retained")
        from run_test import test_checkpoint
        tests = {}
        for label in ("best", "last"):
            for kind, steps in (("short", config["test_steps"]), ("long", config["long_test_steps"])):
                if steps == 0:
                    continue
                if should_stop():
                    progress.status("stopped", stage="testing", completed_updates=completed, total_updates=config["steps"])
                    return directory
                dest = directory / f"test_{label}_{kind}"
                # Preserve incomplete earlier test output and reproduce in a new directory.
                if dest.exists():
                    dest.rename(directory / f"test_{label}_{kind}_before_resume_{timestamp()}")
                progress.status("running", stage=f"test_{label}_{kind}", completed_updates=completed, total_updates=config["steps"])
                tests[f"{label}_{kind}"] = test_checkpoint(directory / f"checkpoint_{label}.pt", dest,
                    device=device, steps=steps, phase_count=config["test_phases"], plots=config["plots"] and kind == "short", progress=progress, long_diagnostic=kind == "long")
        if config["centers"]:
            from centers import check_centers
            for label in ("best", "last"):
                if should_stop():
                    progress.status("stopped", stage="centers", completed_updates=completed, total_updates=config["steps"])
                    return directory
                dest = directory / f"centers_{label}"
                if dest.exists():
                    dest.rename(directory / f"centers_{label}_before_resume_{timestamp()}")
                tests[f"centers_{label}"] = check_centers(directory / f"checkpoint_{label}.pt", dest, device, progress)
        if config["plots"]:
            from plot_results import plot_training
            progress.phase("training_plot", 1)
            plot_training(directory)
        qualification = {}
        for label in ("best", "last"):
            short = tests[label + "_short"]["per_memory"]
            long = tests.get(label + "_long", {})
            center = tests.get("centers_" + label, {})
            short_ok = all(r["below_threshold"] == r["trials"] and r["below_tail_threshold"] == r["trials"] for r in short)
            long_ok = bool(long and all(r["below_threshold"] == r["trials"] and r["below_tail_threshold"] == r["trials"] for r in long["per_memory"])
                and all(r["all_aligned_pass"] for r in long["long_diagnostic"]["per_memory"]))
            qualification[label] = dict(short_all_pass=short_ok, long_all_pass=long_ok,
                qualified_centers=center.get("qualified"), finite_time_all_six_pass=bool(short_ok and long_ok and center.get("qualified") == 6),
                interpretation="Finite-time screen; not a proof of attractors or riddled basins; not used to reselect best.")
        write_json(directory / "summary.json", dict(best_step=best_step, best_validation_score=best_score,
            parameters=sum(p.numel() for p in model.parameters()), window_state_dimension=config["context_length"]*3, tests=tests,
            qualification=qualification,
            elapsed_seconds=progress.elapsed))
        progress.phase("completed", config["steps"], config["steps"])
        progress.status("completed", completed_updates=completed, total_updates=config["steps"], failures=0)
        progress.log("training and all requested best/last tests completed", True)
    except BaseException as error:
        progress.status("failed", stage=progress.stage, completed_updates=completed, total_updates=config["steps"], error=repr(error), failures=1)
        (directory / f"failure_{timestamp()}.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        progress.close()
        for sig, handler in prior_signals.items():
            signal.signal(sig, handler)
    return directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--experiment", choices=list(EXPERIMENTS), default=None)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--stop-after", type=int, help="Checkpoint and stop after this update; does not change total budget")
    for key in ("seed", "steps", "batch_size", "rollout_steps", "eval_every", "val_steps", "test_steps", "long_test_steps", "threads"):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    p.add_argument("--input-noise", type=float)
    p.add_argument("--rollout-weight", type=float)
    p.add_argument("--log-seconds", type=float)
    a = p.parse_args()
    c = dict(DEFAULT)
    c["experiment"] = a.experiment or "custom"
    if a.experiment:
        c.update(EXPERIMENTS[a.experiment])
    if a.smoke:
        smoke_config(c)
    for key in DEFAULT:
        value = getattr(a, key, None)
        if value is not None:
            c[key] = value
    if a.no_plots:
        c["plots"] = False
    if c["batch_size"] % 6 or min(c[k] for k in ("steps", "batch_size", "context_length", "rollout_steps", "eval_every", "val_steps", "test_steps", "threads")) < 1:
        p.error("Positive sizes required; batch size must be divisible by six")
    if not 0 <= c["seed"] < 2**32 or c["long_test_steps"] < 0 or not math.isfinite(c["input_noise"]) or c["input_noise"] < 0 or not math.isfinite(c["log_seconds"]) or c["log_seconds"] <= 0:
        p.error("Invalid seed, noise, long-test steps or heartbeat")
    if not math.isfinite(c["rollout_weight"]) or c["rollout_weight"] < 0:
        p.error("Invalid rollout weight")
    if a.resume and (a.experiment or a.smoke or a.no_plots or any(getattr(a, k, None) is not None for k in DEFAULT)):
        p.error("Resume uses saved configuration; do not pass scientific/config overrides")
    train(c, a.output_dir, a.device, resume=a.resume, stop_after=a.stop_after)


if __name__ == "__main__":
    main()

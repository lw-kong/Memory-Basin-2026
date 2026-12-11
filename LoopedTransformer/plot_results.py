"""Plots saved P6a trajectories only; no model evaluation or training."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_training(directory):
    directory = Path(directory)
    with (directory / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(10.5, 4.3))
    axes = {"loss": fig.add_axes([.08,.18,.38,.65]), "validation": fig.add_axes([.59,.18,.36,.65])}
    for key, label in (("tf_mse", "TF"), ("cl_mse", "CL (unweighted)")):
        valid = [r for r in rows if r[key]]
        if valid:
            axes["loss"].semilogy([int(r["step"]) for r in valid], [float(r[key]) for r in valid], label=label)
    valid = [r for r in rows if r["val_score"]]
    if valid:
        axes["validation"].semilogy([int(r["step"]) for r in valid], [float(r["val_score"]) for r in valid], "o-", ms=3)
    axes["loss"].legend(frameon=False)
    axes["loss"].set(ylabel="MSE", title="A  Training loss")
    axes["validation"].set(ylabel="Worst memory mean NRMSE", title="B  Autonomous validation")
    for ax in axes.values():
        ax.set_xlabel("Optimizer update")
        ax.grid(alpha=.15)
    fig.suptitle(f"P6a v7-BetterLT — {directory.name}", y=.97)
    save(fig, directory / "figures", "LoopedTrans_v7_BetterLT_training")


def plot_test(directory, progress=None):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with np.load(directory / "rollouts.npz", allow_pickle=False) as a:
        prediction, target, ids, source_ids, offsets, scale = [a[k] for k in
            ("prediction", "target", "memory_ids", "source_ids", "cue_start_offsets", "scale")]
    for done, memory in enumerate(summary["per_memory"], 1):
        selected = np.flatnonzero(ids == memory["memory"] - 1)
        error = np.sqrt(np.mean(((prediction[selected].astype(float) - target[selected])/scale[selected,None,:])**2, axis=(1,2)))
        worst = selected[np.argmax(np.where(np.isfinite(error),error,np.inf))]
        time = np.arange(1, prediction.shape[1]+1)
        fig = plt.figure(figsize=(11.8, 8))
        time_axes = [fig.add_axes([.075,bottom,.49,.16]) for bottom in (.70,.45,.20)]
        spatial = fig.add_axes([.65,.50,.30,.35], projection="3d")
        errors = fig.add_axes([.66,.20,.29,.22])
        for coordinate, ax in enumerate(time_axes):
            ax.plot(time, target[worst,:,coordinate], color=".3", ls="--", lw=1.2, label="Target")
            ax.plot(time, prediction[worst,:,coordinate], color="#0072B2", lw=1, label="Prediction")
            ax.set(ylabel=f"x{coordinate+1}", xlabel="Autonomous step h")
            ax.set_xlim(1, max(2,len(time)))
            ax.set_title(f"{'ABC'[coordinate]}  Coordinate {coordinate+1}", loc="left")
            ax.grid(alpha=.15)
        time_axes[0].legend(frameon=False, ncol=2, fontsize=9, loc="lower right", bbox_to_anchor=(1,1.03))
        spatial.plot(*target[worst].T,color=".35",ls="--",lw=1.2)
        spatial.plot(*prediction[worst].T,color="#0072B2",lw=1)
        spatial.set(xlabel="x1",ylabel="x2",zlabel="x3",title="D  Three-dimensional trajectory")
        squared = np.mean(((prediction[selected].astype(float)-target[selected])/scale[selected,None,:])**2,axis=2)
        cumulative = np.sqrt(np.cumsum(squared,axis=1)/np.arange(1,len(time)+1))
        for trace in cumulative:
            errors.plot(time,trace,color="#0072B2",alpha=.35,lw=.9)
        errors.axhline(summary["short_error_threshold"],color=".3",ls="--",lw=.9)
        errors.set(xlabel="Autonomous horizon h",ylabel="Prefix NRMSE",title="E  All cue offsets",yscale="log")
        errors.grid(alpha=.15)
        fig.suptitle(f"P6a M{memory['memory']} (data_all row {source_ids[worst]}) — worst saved cue offset {offsets[worst]}",y=.965,fontsize=14)
        fig.text(.5,.055,f"{len(selected)} cue offsets; {summary['steps']} autonomous steps; full-window count < {summary['short_error_threshold']}: "
                 f"{memory['below_threshold']}/{len(selected)}. Tail count ({summary['tail_steps']} steps): "
                 f"{memory['below_tail_threshold']}/{len(selected)}. No phase alignment.",ha="center",fontsize=9)
        save(fig,directory/"figures",f"LoopedTrans_v7_BetterLT_short_M{memory['memory']:02d}")
        if progress:
            progress.advance(done,force=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--test-dir",type=Path)
    args=parser.parse_args()
    if args.run_dir: plot_training(args.run_dir)
    if args.test_dir: plot_test(args.test_dir)
    if not (args.run_dir or args.test_dir): parser.error("Choose --run-dir or --test-dir")

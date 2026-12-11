"""Lightweight numerical/input check. Optional real full-size GPU update."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from config import DEFAULT, EXPERIMENTS
from data import P6aData
from model import make_model
from protocol import training_losses, noisy_sequence, teacher_forced_predictions, autonomous_rollout, evaluate
from classification import classify
from centers import array_hash, evolve, grid_xy, initial_block, load_directions, qualify_trace, qualified_grid_batches
from runtime import environment, resolve_device, setup, timestamp, write_json


def checks(directory, device, full_update=False):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    setup(18473, device, 2)
    data, source = P6aData.load()
    c = dict(DEFAULT)
    sample, noise = [np.random.default_rng(s) for s in np.random.SeedSequence(c["seed"]).spawn(2)]
    model = make_model(c).to(device)
    assert sum(p.numel() for p in model.parameters()) == 5691
    assert list(EXPERIMENTS.values()) == [dict(rollout_steps=128, rollout_weight=.25),
        dict(rollout_steps=256, rollout_weight=.25), dict(rollout_steps=128, rollout_weight=.1),
        dict(rollout_steps=256, rollout_weight=.1)]
    clean = data.train_batch(c["memories"], 6, 64+256, sample, device)
    unchanged = clean.clone()
    noise_state = copy.deepcopy(noise.bit_generator.state)
    noisy = noisy_sequence(clean, .002, noise)
    noise.bit_generator.state = noise_state
    assert torch.equal(noisy, noisy_sequence(clean, .002, noise))
    assert torch.equal(unchanged, clean) and noisy.data_ptr() != clean.data_ptr()
    c.update(rollout_steps=3, tf_windows=4, input_noise=0.)
    tf, cl = training_losses(model, clean, c, .25, noise)
    expected_tf = torch.stack([model(clean[:, j:j+64]) for j in range(4)], dim=1)
    # TF batching can alter floating roundoff; original batched path is checked too.
    assert torch.allclose(tf, (expected_tf-clean[:,64:68]).square().mean(), atol=1e-7, rtol=1e-6)
    direct_tf = teacher_forced_predictions(model, clean, 4)
    assert torch.equal(tf, (direct_tf-clean[:,64:68]).square().mean())
    direct_cl = autonomous_rollout(model, clean[:,:64], 3)[0]
    assert torch.equal(cl, (direct_cl-clean[:,64:67]).square().mean())

    class Recorder(torch.nn.Module):
        context_length, input_dim = 64, 3
        def __init__(self):
            super().__init__(); self.windows = []; self.factor = torch.nn.Parameter(torch.tensor(1.01, device=device))
        def forward(self, w):
            self.windows.append(w.detach().clone())
            return self.factor * w[:, -1]
    recorder = Recorder()
    c["input_noise"] = .002
    tf, cl = training_losses(recorder, clean, c, .25, noise)
    tf_windows = recorder.windows[0].reshape(6, 4, 64, 3)
    assert torch.equal(tf_windows[:,0,1:], tf_windows[:,1,:-1])
    assert torch.equal(tf_windows[:,0], recorder.windows[1])
    assert torch.equal(recorder.windows[2][:,-1], recorder.windows[1][:,-1]*recorder.factor.detach())
    # CL gradient through all 3 feedback multiplications, compared with analytic powers.
    cl.backward()
    factor = recorder.factor.detach().clone().requires_grad_()
    independent_prediction = torch.stack([tf_windows[:,0,-1] * factor**k for k in (1,2,3)], 1)
    independent_loss = (independent_prediction - clean[:,64:67]).square().mean()
    independent_loss.backward()
    assert torch.allclose(recorder.factor.grad, factor.grad, atol=1e-5, rtol=1e-5)

    # Evaluation must not consume any training RNG or add input noise.
    states = (copy.deepcopy(sample.bit_generator.state), copy.deepcopy(noise.bit_generator.state), torch.get_rng_state().clone())
    evaluate(model, c, data, split="validation", steps=3, phase_count=1, device=device)
    assert states[0] == sample.bit_generator.state and states[1] == noise.bit_generator.state
    assert torch.equal(states[2], torch.get_rng_state())
    before = unchanged[:2,:64].cpu().numpy()
    digest = array_hash(before)
    with torch.no_grad(): first = model(torch.as_tensor(before, device=device)).cpu().numpy()
    evolved, finite, _ = evolve(model, before, 3, device)
    assert np.array_equal(evolved[:,0], first) and array_hash(before) == digest and finite.all()

    # Independent direct residual phase search, including more than one cycle.
    refs = data.cycles
    y = np.stack([refs[0, (np.arange(400)+17)%200], refs[3, (np.arange(400)+83)%200]]) + .001
    result = classify(y, refs)
    for i in range(2):
        for m in range(6):
            errors = [np.sqrt(np.mean(((y[i]-refs[m,(np.arange(400)+q)%200])/data.scale[m])**2)) for q in range(200)]
            q = int(np.argmin(errors))
            assert result["phases"][i,m] == q
            assert abs(result["scores"][i,m]-errors[q]) < 1e-9
    tied = refs.copy(); tied[1] = tied[0]
    assert classify(refs[0:1], tied)["reason"][0] == 3
    bad = y.copy(); bad[0,0,0] = np.nan
    assert classify(bad, refs)["labels"][0] == -2
    assert classify(refs[0:1], refs, threshold=0.)["labels"][0] == -1

    qc = dict(DEFAULT, basin_steps=400, basin_skip=200)
    perfect = refs[0, np.arange(400)%200].astype(np.float32)
    record = qualify_trace(perfect, perfect, True, refs, 1, qc)
    assert record["qualified"]
    early_departure = perfect.copy(); early_departure[:200] += 1
    assert not qualify_trace(perfect, early_departure, True, refs, 1, qc)["qualified"]
    assert not qualify_trace(perfect, perfect, True, refs, 2, qc)["qualified"]
    center = refs[0, :64].astype(np.float32)
    record["center_sha256"] = array_hash(center)
    directions = load_directions()
    blocks = list(qualified_grid_batches(center, directions, qc, record))
    xy = grid_xy(qc); zero = len(xy)//2
    ids, block = blocks[zero//32]
    assert ids[zero%32] == zero and np.array_equal(block[zero%32], center)
    assert np.array_equal(block, initial_block(center, directions, xy[ids]))
    for changed in (dict(record, qualified=False), dict(record, center_sha256="changed")):
        try: next(qualified_grid_batches(center, directions, qc, changed))
        except ValueError: pass
        else: raise AssertionError("Unqualified center reached grid")

    # One actual optimizer update, including the longest formal unroll when requested.
    del tf, cl, expected_tf, direct_tf, direct_cl
    c = dict(DEFAULT, rollout_steps=256 if full_update else 3, batch_size=48 if full_update else 6)
    model = make_model(c).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    clean = data.train_batch(c["memories"], c["batch_size"], 320, sample, device)
    if device == "cuda": torch.cuda.reset_peak_memory_stats()
    tf, cl = training_losses(model, clean, c, c["rollout_weight"], noise)
    (tf+c["rollout_weight"]*cl).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    memory = torch.cuda.max_memory_allocated() if device == "cuda" else None
    report = dict(passed=True, environment=environment(device), data_sha256=source["prepared_sha256"],
        checks=["5691 parameters and 2x2 configuration", "noise independence and reproducibility", "sigma0 original losses",
            "overlapping TF noise", "CL cue-only noise and full feedback gradient", "evaluation RNG isolation",
            "first output timing and center immutability", "independent direct phase residuals", "tie/nonfinite/strict threshold",
            "center waiting-period failure and grid gate", "frozen block layout and zero row", "real optimizer update"],
        update_batch=c["batch_size"], update_cl=c["rollout_steps"], grad_norm=float(norm), peak_cuda_bytes=memory,
        elapsed_seconds=time.monotonic()-start)
    write_json(directory / "checks.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output-dir", type=Path, default=Path("checks") / timestamp())
    p.add_argument("--full-update", action="store_true", help="Actual batch48/CL256 optimizer update; use CUDA")
    a = p.parse_args()
    checks(a.output_dir, resolve_device(a.device), a.full_update)

"""v7 frozen training defaults and a matched 2 x 2 hyperparameter screen."""
DEFAULT = dict(version="v7-BetterLT", architecture="fixed_window_shared_block", input_dim=3,
    context_length=64, width=24, heads=2, ff_width=48, loops=2,
    memories=[1, 2, 3, 4, 5, 6], steps=8000, batch_size=48, tf_windows=4,
    rollout_steps=128, input_noise=.002, noise_draw_steps=256, rollout_weight=.25,
    tf_only_steps=100, ramp_steps=100, lr=.001, min_lr=.0001, grad_clip=1.,
    eval_every=100, val_steps=400, val_phases=4, test_steps=1000, test_phases=8,
    long_test_steps=5000, short_threshold=.2, threads=2, log_seconds=10.,
    seed=18473, plots=True, centers=True, center_generate_steps=1000,
    basin_steps=2000, basin_skip=1000, basin_grid=81, basin_span=40., basin_batch_size=32,
    noise_protocol="one noisy underlying sequence; overlapping TF inputs share noise; CL cue only; clean targets",
    rng_protocol="torch init=seed; NumPy SeedSequence(seed).spawn(2): sampler, noise; fixed noise draw length")

EXPERIMENTS = {
    "A_cl128_w025": dict(rollout_steps=128, rollout_weight=.25),
    "B_cl256_w025": dict(rollout_steps=256, rollout_weight=.25),
    "C_cl128_w010": dict(rollout_steps=128, rollout_weight=.10),
    "D_cl256_w010": dict(rollout_steps=256, rollout_weight=.10),
}


def smoke_config(config):
    # Retain the actual 64x3 state/model; reduce work, never use for science.
    config.update(steps=2, batch_size=6, tf_windows=2, rollout_steps=3,
        tf_only_steps=0, ramp_steps=1, eval_every=1, val_steps=4, val_phases=1,
        test_steps=6, test_phases=1, long_test_steps=8, centers=False,
        log_seconds=1., plots=False)
    return config

# launch as the following
# $ python train.py config/train_smollm_nc_sine_p20000_a02_gpt2_init.py

import math


out_dir = "out/llama_nc_elr_sine_p20000_a02_gpt2_scaled"

model_name = "llama"
model_config_path = "data/fineweb_edu_llama/smollm2_135m_config.json"
dataset = "fineweb_edu_llama"
optimizer_name = "norm_control_adam"
init_method = "gpt2_scaled"

batch_size = 4
block_size = 1024
gradient_accumulation_steps = 16

weight_decay = 0.0
eval_interval = 1000
eval_iters = 100
max_iters = 42_000

peak_lr = 3e-4
floor_lr = 3e-5
warmup_steps = 1000
control_start_iter = 5000
decay_steps = max_iters // 10
stable_steps = max_iters - warmup_steps - decay_steps
sine_period_steps = 20_000
sine_center = 1.0
sine_amplitude = 0.2


def base_wsd_lr(it):
    if it < warmup_steps:
        return peak_lr * (it + 1) / warmup_steps
    if it < warmup_steps + stable_steps:
        return peak_lr
    progress = min(1.0, (it - warmup_steps - stable_steps) / max(1, decay_steps))
    return floor_lr + (1.0 - progress) * (peak_lr - floor_lr)


def norm_ratio(it):
    if it < control_start_iter:
        return 1.0
    # The reference is the parameter state after iter 4999. Iter 5000 is the
    # first controlled update, so it should already move one schedule step.
    phase = 2.0 * math.pi * (it - control_start_iter + 1) / sine_period_steps
    return sine_center + sine_amplitude * math.sin(phase)


def learning_rate_schedule(it):
    if it == "meta":
        return {
            "name": "ELR-matched WSD with sine norm",
            "base_lr_schedule": "WSD",
            "peak": peak_lr,
            "floor": floor_lr,
            "warmup_steps": warmup_steps,
            "pre_control_stable_steps": control_start_iter - warmup_steps,
            "control_start_iter": control_start_iter,
            "rule_after_control": "lr = base_wsd_lr * norm_ratio",
        }
    return base_wsd_lr(it) * norm_ratio(it)


def norm_control_schedule(it):
    if it == "meta":
        return {
            "enabled": True,
            "name": "sine",
            "control_start_iter": control_start_iter,
            "reference_iter": control_start_iter - 1,
            "center": sine_center,
            "amplitude": sine_amplitude,
            "min_ratio": sine_center - sine_amplitude,
            "max_ratio": sine_center + sine_amplitude,
            "period_steps": sine_period_steps,
            "first_controlled_iter_already_moves": True,
        }
    if it < control_start_iter:
        return None
    return norm_ratio(it)

# launch as the following
# $ python train.py config/train_smollm_nc_wsd_norm1_gpt2_init.py

out_dir = "out/llama_nc_wsd_norm1_gpt2_scaled"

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


def base_wsd_lr(it):
    if it < warmup_steps:
        return peak_lr * (it + 1) / warmup_steps
    if it < warmup_steps + stable_steps:
        return peak_lr
    progress = min(1.0, (it - warmup_steps - stable_steps) / max(1, decay_steps))
    return floor_lr + (1.0 - progress) * (peak_lr - floor_lr)


def learning_rate_schedule(it):
    if it == "meta":
        return {
            "name": "WSD",
            "peak": peak_lr,
            "floor": floor_lr,
            "warmup_steps": warmup_steps,
            "stable_steps": stable_steps,
            "decay_steps": decay_steps,
            "decay_type": "linear",
        }
    return base_wsd_lr(it)


def norm_control_schedule(it):
    if it == "meta":
        return {
            "enabled": True,
            "name": "constant_after_reference",
            "control_start_iter": control_start_iter,
            "reference_iter": control_start_iter - 1,
            "target_ratio": 1.0,
        }
    if it < control_start_iter:
        return None
    return 1.0

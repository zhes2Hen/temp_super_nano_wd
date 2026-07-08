# launch as the following
# $ python train.py config/qwen3_style/train_qwen3_style_nc_cosine_lr_elr_wsd_start5000.py

# Qwen3-style norm-control collapse experiment. The first 5000 iterations are
# plain Adam updates. Iter 5000 is the first norm-controlled update, using the
# parameter state after iter 4999 as the per-tensor Frobenius norm reference.
#
# Matrix LR uses a cosine decay from iter 5000 to the final iteration, ending at
# peak_lr / 10. The norm ratio is set to cosine_matrix_lr / base_wsd_lr, so
# matrix ELR = lr / norm matches the start5000 constant-norm WSD baseline.
# Learnable normalization parameters always use the base WSD LR.

import math


out_dir = "out/qwen3_style/qwen3_style_nc_cosine_lr_elr_wsd_start5000"

model_name = "qwen3"
dataset = "dclm_new_llama"
optimizer_name = "norm_control_adam"
init_method = "standard"

batch_size = 4
block_size = 1024
gradient_accumulation_steps = 16

weight_decay = 0.0
beta1 = 0.9
beta2 = 0.95
eval_interval = 1000
eval_iters = 1000

max_iters = 40000
peak_lr = 6e-4
floor_lr = 6e-5
warmup_steps = 1000
control_start_iter = 5000
decay_steps = max_iters // 10
stable_steps = max_iters - warmup_steps - decay_steps
cosine_decay_steps = max_iters - control_start_iter

# Use the standard Qwen-style initialization scale because this run first
# performs 5000 natural Adam updates before norm control starts.
initializer_range = 0.02

model_config = {
    "vocab_size": 49152,
    "hidden_size": 640,
    "intermediate_size": 1920,
    "num_hidden_layers": 16,
    "num_attention_heads": 10,
    "num_key_value_heads": 5,
    "head_dim": 128,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "rope_scaling": None,
    "attention_dropout": 0.0,
    "attention_bias": False,
    "hidden_act": "silu",
    "initializer_range": initializer_range,
    "tie_word_embeddings": True,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "pad_token_id": None,
    "model_type": "qwen3",
    "use_cache": True,
    "use_sliding_window": False,
    "sliding_window": None,
    "max_window_layers": 16,
}


def base_wsd_lr(it):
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
    if it < warmup_steps:
        return peak_lr * (it + 1) / warmup_steps
    if it < warmup_steps + stable_steps:
        return peak_lr
    progress = min(1.0, (it - warmup_steps - stable_steps) / max(1, decay_steps))
    return floor_lr + (1.0 - progress) * (peak_lr - floor_lr)


def cosine_matrix_lr(it):
    if it == "meta":
        return {
            "name": "cosine_after_adam_warmup",
            "peak": peak_lr,
            "floor": floor_lr,
            "warmup_steps": warmup_steps,
            "pre_cosine_stable_steps": control_start_iter - warmup_steps,
            "cosine_start_iter": control_start_iter,
            "cosine_decay_steps": cosine_decay_steps,
        }
    if it < warmup_steps:
        return peak_lr * (it + 1) / warmup_steps
    if it < control_start_iter:
        return peak_lr
    # Iter 5000 is the first controlled update, so it already moves one cosine
    # schedule step.
    progress = min(1.0, (it - control_start_iter + 1) / max(1, cosine_decay_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor_lr + coeff * (peak_lr - floor_lr)


def norm_ratio(it):
    if it < control_start_iter:
        return 1.0
    return cosine_matrix_lr(it) / base_wsd_lr(it)


def learning_rate_schedule(it):
    if it == "meta":
        meta = dict(cosine_matrix_lr("meta"))
        meta.update({
            "name": "cosine matrix LR with WSD-matched ELR",
            "baseline_elr": "base_wsd_lr",
            "rule": "norm_ratio = cosine_matrix_lr / base_wsd_lr",
            "gamma_lr": "base_wsd_lr",
        })
        return meta
    return cosine_matrix_lr(it)


def gamma_learning_rate_schedule(it):
    if it == "meta":
        meta = dict(base_wsd_lr("meta"))
        meta.update({
            "name": "base WSD for learnable norm parameters",
            "reason": "do not use cosine matrix LR for 1D normalization parameters",
        })
        return meta
    return base_wsd_lr(it)


def norm_control_schedule(it):
    if it == "meta":
        return {
            "enabled": True,
            "name": "cosine_lr_elr_wsd_after_adam_warmup",
            "control_start_iter": control_start_iter,
            "reference_iter": control_start_iter - 1,
            "pre_control_optimizer": "Adam without norm projection",
            "rule": "norm_ratio = cosine_matrix_lr / base_wsd_lr",
            "first_controlled_iter_already_moves": True,
        }
    if it < control_start_iter:
        return None
    return norm_ratio(it)

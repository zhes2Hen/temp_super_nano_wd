# launch as the following
# $ python train.py config/qwen3_style/train_qwen3_style_nc_wsd_norm1.py

# Qwen3-style norm-control baseline on local DCLM-Baseline LLaMA-tokenized bins.
# The 2D parameter sum-Frobenius norm is initialized to match the wd=0.1 WSD
# run at iter 10000, then every 2D tensor is projected back to its own initial
# Frobenius norm after each optimizer step.

out_dir = "out/qwen3_style/qwen3_style_nc_wsd_norm1"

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
decay_steps = max_iters // 10
stable_steps = max_iters - warmup_steps - decay_steps

# Rounded manual std. The value computed from qwen3_style_wd0.1_wsd iter 10000
# was 0.04415624346464272.
initializer_range = 0.044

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


def learning_rate_schedule(it):
    return base_wsd_lr(it)


def norm_control_schedule(it):
    if it == "meta":
        return {
            "enabled": True,
            "name": "constant_from_init",
            "control_start_iter": 0,
            "reference_iter": "init",
            "target_ratio": 1.0,
        }
    return 1.0

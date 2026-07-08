import inspect

import torch


def _split_trainable_parameters(model):
    named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    matrix_params = [(name, p) for name, p in named_params if p.dim() >= 2]
    vector_params = [(name, p) for name, p in named_params if p.dim() < 2]
    return matrix_params, vector_params


def _fused_kwargs(optimizer_cls, device_type):
    fused_available = "fused" in inspect.signature(optimizer_cls).parameters
    return {"fused": True} if fused_available and device_type == "cuda" else {}


def _count_params(named_params):
    return sum(p.numel() for _, p in named_params)


class NormControlMixin:
    """Shared per-tensor Frobenius norm projection for norm-control optimizers."""

    def _init_norm_control(self, named_matrix_params, norm_schedule):
        self.named_matrix_params = list(named_matrix_params)
        self.norm_schedule = norm_schedule
        self.reference_norms = None
        self.reference_iter = None
        self.current_iter = None
        self._pending_target_ratio = None
        self._pending_active = False
        self.last_norm_control = {"active": False}

    def _schedule_value(self, iter_num):
        value = self.norm_schedule(iter_num)
        if value is None:
            return None
        if isinstance(value, dict):
            if not value.get("active", True):
                return None
            value = value["target_ratio"]
        value = float(value)
        if value < 0.0:
            raise ValueError(f"norm control target ratio must be non-negative, got {value}")
        return value

    @torch.no_grad()
    def _capture_reference_norms(self):
        self.reference_norms = {}
        for name, param in self.named_matrix_params:
            norm = torch.linalg.vector_norm(param.detach().float()).item()
            self.reference_norms[name] = norm
        # current_iter is the first controlled update, so the reference is the
        # parameter state after the previous completed training iteration.
        self.reference_iter = None if self.current_iter is None else self.current_iter - 1

    def prepare_step(self, iter_num):
        self.current_iter = int(iter_num)
        target_ratio = self._schedule_value(self.current_iter)
        if target_ratio is None:
            self._pending_active = False
            self._pending_target_ratio = None
            self.last_norm_control = {"active": False, "iter": self.current_iter}
            return

        if self.reference_norms is None:
            self._capture_reference_norms()

        self._pending_active = True
        self._pending_target_ratio = target_ratio

    @torch.no_grad()
    def _project_matrix_parameters(self):
        projected = 0
        skipped_zero = 0
        for name, param in self.named_matrix_params:
            reference_norm = self.reference_norms[name]
            target_norm = self._pending_target_ratio * reference_norm
            current_norm = torch.linalg.vector_norm(param.detach().float()).item()
            if current_norm == 0.0:
                skipped_zero += 1
                continue
            param.mul_(target_norm / current_norm)
            projected += 1

        self.last_norm_control = {
            "active": True,
            "iter": self.current_iter,
            "reference_iter": self.reference_iter,
            "target_ratio": float(self._pending_target_ratio),
            "projected_tensors": projected,
            "skipped_zero_tensors": skipped_zero,
        }


class SignSGD(torch.optim.Optimizer):
    """
    SignSGD with decoupled weight decay.

    The update is:
        p <- (1 - lr * wd) * p - lr * sign(grad)

    This keeps weight decay semantics aligned with AdamW.
    """

    def __init__(self, params, lr, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"invalid weight_decay: {weight_decay}")
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("SignSGD does not support sparse gradients")
                if weight_decay != 0.0:
                    param.mul_(1.0 - lr * weight_decay)
                param.add_(param.grad.sign(), alpha=-lr)

        return loss


class NormControlAdam(NormControlMixin, torch.optim.Adam):
    """
    Adam followed by a per-tensor Frobenius norm projection.

    Only matrix-like parameters are projected. The Adam moments are intentionally
    left unchanged, matching the old train_compose.py implementation style.
    """

    def __init__(self, param_groups, named_matrix_params, norm_schedule, *args, **kwargs):
        super().__init__(param_groups, *args, **kwargs)
        self._init_norm_control(named_matrix_params, norm_schedule)

    def step(self, closure=None):
        loss = super().step(closure)
        if self._pending_active:
            self._project_matrix_parameters()
        return loss


class NormControlSignSGD(NormControlMixin, SignSGD):
    """
    SignSGD followed by per-tensor Frobenius norm projection for 2D parameters.

    The projection is applied after the sign update. Optimizer state is empty,
    so norm changes cannot feed into future momentum terms.
    """

    def __init__(self, param_groups, named_matrix_params, norm_schedule, *args, **kwargs):
        super().__init__(param_groups, *args, **kwargs)
        self._init_norm_control(named_matrix_params, norm_schedule)

    def step(self, closure=None):
        loss = super().step(closure)
        if self._pending_active:
            self._project_matrix_parameters()
        return loss


class AdamH(torch.optim.Optimizer):
    """
    AdamH for matrix parameters and Adam for the remaining parameters.

    For each matrix parameter W, the Adam-preconditioned direction U is scaled
    to length lr * ||W||_F and then projected back to the current Frobenius
    sphere. Non-matrix parameters use the same Adam moments and a standard Adam
    step with their own parameter-group learning rate.
    """

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, hyperball_eps=1e-10):
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"invalid epsilon value: {eps}")
        if hyperball_eps <= 0.0:
            raise ValueError(f"invalid hyperball_eps: {hyperball_eps}")
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"invalid beta1: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"invalid beta2: {beta2}")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "hyperball_eps": hyperball_eps,
            "weight_decay": 0.0,
            "hyperball": False,
        }
        super().__init__(params, defaults)
        self.current_iter = None
        self.last_optimizer_control = {"active": False}

    @staticmethod
    def _adam_direction(param, grad, state, beta1, beta2, eps):
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
            state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        state["step"] += 1
        step = state["step"]

        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

        bias_correction1 = 1.0 - beta1**step
        bias_correction2 = 1.0 - beta2**step
        return (exp_avg / bias_correction1) / ((exp_avg_sq / bias_correction2).sqrt() + eps)

    def prepare_step(self, iter_num):
        self.current_iter = int(iter_num)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        hyperball_tensors = 0
        adam_tensors = 0
        skipped_zero_tensors = 0
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            hyperball_eps = group["hyperball_eps"]
            use_hyperball = group.get("hyperball", False)
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("AdamH does not support sparse gradients")

                direction = self._adam_direction(param, param.grad, self.state[param], beta1, beta2, eps)
                if use_hyperball:
                    param_norm = torch.linalg.vector_norm(param.detach().float())
                    direction_norm = torch.linalg.vector_norm(direction.detach().float())
                    if param_norm.item() == 0.0 or direction_norm.item() <= hyperball_eps:
                        skipped_zero_tensors += 1
                        continue

                    step_scale = param_norm / direction_norm.clamp_min(hyperball_eps)
                    candidate = param - lr * direction * step_scale.to(dtype=direction.dtype)
                    candidate_norm = torch.linalg.vector_norm(candidate.detach().float())
                    if candidate_norm.item() == 0.0:
                        skipped_zero_tensors += 1
                        continue

                    param.copy_(candidate * (param_norm / candidate_norm).to(dtype=candidate.dtype))
                    hyperball_tensors += 1
                else:
                    param.add_(direction, alpha=-lr)
                    adam_tensors += 1

        self.last_optimizer_control = {
            "active": True,
            "iter": self.current_iter,
            "type": "adamh",
            "projected_tensors": hyperball_tensors,
            "hyperball_tensors": hyperball_tensors,
            "adam_tensors": adam_tensors,
            "skipped_zero_tensors": skipped_zero_tensors,
        }
        return loss


def build_optimizer(
    model,
    optimizer_name,
    weight_decay,
    lr,
    betas,
    device_type,
    adam_eps=1e-8,
    norm_control_schedule=None,
):
    matrix_params, vector_params = _split_trainable_parameters(model)
    optimizer_name = optimizer_name.lower()

    if optimizer_name == "adamw":
        optim_groups = [
            {
                "params": [p for _, p in matrix_params],
                "weight_decay": weight_decay,
                "optimizer_name": "adamw",
                "parameter_kind": "matrix",
            },
            {
                "params": [p for _, p in vector_params],
                "weight_decay": 0.0,
                "optimizer_name": "adamw",
                "parameter_kind": "vector",
            },
        ]
        print(f"num decayed parameter tensors: {len(matrix_params)}, with {_count_params(matrix_params):,} parameters")
        print(f"num non-decayed parameter tensors: {len(vector_params)}, with {_count_params(vector_params):,} parameters")
        return torch.optim.AdamW(
            optim_groups,
            lr=lr,
            betas=betas,
            eps=adam_eps,
            **_fused_kwargs(torch.optim.AdamW, device_type),
        )

    if optimizer_name == "signsgd":
        optim_groups = [
            {
                "params": [p for _, p in matrix_params],
                "weight_decay": weight_decay,
                "optimizer_name": "signsgd",
                "parameter_kind": "matrix",
            },
            {
                "params": [p for _, p in vector_params],
                "weight_decay": 0.0,
                "optimizer_name": "signsgd",
                "parameter_kind": "vector",
            },
        ]
        print(f"num decayed parameter tensors: {len(matrix_params)}, with {_count_params(matrix_params):,} parameters")
        print(f"num non-decayed parameter tensors: {len(vector_params)}, with {_count_params(vector_params):,} parameters")
        return SignSGD(optim_groups, lr=lr)

    if optimizer_name == "norm_control_adam":
        if norm_control_schedule is None:
            raise ValueError("optimizer_name='norm_control_adam' requires norm_control_schedule")
        if weight_decay != 0.0:
            raise ValueError("norm_control_adam replaces weight decay; set weight_decay=0.0")
        optim_groups = [
            {
                "params": [p for _, p in matrix_params],
                "weight_decay": 0.0,
                "optimizer_name": "norm_control_adam",
                "parameter_kind": "matrix",
            },
            {
                "params": [p for _, p in vector_params],
                "weight_decay": 0.0,
                "optimizer_name": "adam",
                "parameter_kind": "vector",
            },
        ]
        print(f"num norm-controlled matrix tensors: {len(matrix_params)}, with {_count_params(matrix_params):,} parameters")
        print(f"num Adam vector tensors: {len(vector_params)}, with {_count_params(vector_params):,} parameters")
        return NormControlAdam(
            optim_groups,
            matrix_params,
            norm_control_schedule,
            lr=lr,
            betas=betas,
            eps=adam_eps,
            weight_decay=0.0,
            **_fused_kwargs(torch.optim.Adam, device_type),
        )

    if optimizer_name == "norm_control_signsgd":
        if norm_control_schedule is None:
            raise ValueError("optimizer_name='norm_control_signsgd' requires norm_control_schedule")
        if weight_decay != 0.0:
            raise ValueError("norm_control_signsgd replaces weight decay; set weight_decay=0.0")
        optim_groups = [
            {
                "params": [p for _, p in matrix_params],
                "weight_decay": 0.0,
                "optimizer_name": "norm_control_signsgd",
                "parameter_kind": "matrix",
            },
            {
                "params": [p for _, p in vector_params],
                "weight_decay": 0.0,
                "optimizer_name": "signsgd",
                "parameter_kind": "vector",
            },
        ]
        print(f"num norm-controlled matrix tensors: {len(matrix_params)}, with {_count_params(matrix_params):,} parameters")
        print(f"num SignSGD vector tensors: {len(vector_params)}, with {_count_params(vector_params):,} parameters")
        return NormControlSignSGD(
            optim_groups,
            matrix_params,
            norm_control_schedule,
            lr=lr,
            weight_decay=0.0,
        )

    if optimizer_name == "adamh":
        if weight_decay != 0.0:
            raise ValueError("adamh keeps matrix norms fixed and uses no decoupled weight decay; set weight_decay=0.0")
        adamh_params = [(name, p) for name, p in matrix_params if p.dim() == 2]
        adam_params = vector_params + [(name, p) for name, p in matrix_params if p.dim() != 2]
        optim_groups = [
            {
                "params": [p for _, p in adamh_params],
                "weight_decay": 0.0,
                "optimizer_name": "adamh",
                "parameter_kind": "matrix",
                "hyperball": True,
            },
            {
                "params": [p for _, p in adam_params],
                "weight_decay": 0.0,
                "optimizer_name": "adam",
                "parameter_kind": "vector",
                "hyperball": False,
            },
        ]
        print(f"num AdamH 2D tensors: {len(adamh_params)}, with {_count_params(adamh_params):,} parameters")
        print(f"num Adam non-2D tensors: {len(adam_params)}, with {_count_params(adam_params):,} parameters")
        return AdamH(
            optim_groups,
            lr=lr,
            betas=betas,
            eps=adam_eps,
        )

    raise ValueError(f"unknown optimizer_name: {optimizer_name}")


def prepare_optimizer_step(optimizer, iter_num):
    if hasattr(optimizer, "prepare_step"):
        optimizer.prepare_step(iter_num)


def optimizer_control_state(optimizer):
    if hasattr(optimizer, "last_optimizer_control"):
        return optimizer.last_optimizer_control
    if hasattr(optimizer, "last_norm_control"):
        return optimizer.last_norm_control
    return {"active": False}


def optimizer_state_step(state):
    step = state.get("step", 0)
    if torch.is_tensor(step):
        return int(step.item())
    return int(step)


def optimizer_update_without_lr(param, group, optimizer, default_optimizer_name):
    """
    Return the optimizer update direction before multiplying by lr.

    Decoupled weight decay and final norm projections are intentionally not
    included here. For AdamH this returns the raw Hyperball proposal direction
    R * U / ||U||, matching norm-control Adam's pre-projection convention.
    """

    grad = param.grad
    if grad is None:
        return None
    grad = grad.detach().float()

    optimizer_kind = group.get("optimizer_name", default_optimizer_name)
    if optimizer_kind in {"signsgd", "norm_control_signsgd"}:
        return grad.sign()

    beta1, beta2 = group["betas"]
    eps = group["eps"]
    state = optimizer.state.get(param, {})
    next_step = optimizer_state_step(state) + 1

    if "exp_avg" in state:
        exp_avg = state["exp_avg"].detach().float()
        exp_avg_sq = state["exp_avg_sq"].detach().float()
        next_exp_avg = exp_avg.mul(beta1).add(grad, alpha=1.0 - beta1)
        next_exp_avg_sq = exp_avg_sq.mul(beta2).addcmul(grad, grad, value=1.0 - beta2)
    else:
        next_exp_avg = grad.mul(1.0 - beta1)
        next_exp_avg_sq = grad.square().mul(1.0 - beta2)

    m_hat = next_exp_avg / (1.0 - beta1**next_step)
    v_hat = next_exp_avg_sq / (1.0 - beta2**next_step)
    adam_direction = m_hat / (v_hat.sqrt() + eps)

    if optimizer_kind == "adamh":
        param_norm = torch.linalg.vector_norm(param.detach().float())
        direction_norm = torch.linalg.vector_norm(adam_direction.detach().float())
        hyperball_eps = group.get("hyperball_eps", 1e-10)
        if param_norm.item() == 0.0 or direction_norm.item() <= hyperball_eps:
            return torch.zeros_like(adam_direction)
        return adam_direction * (param_norm / direction_norm.clamp_min(hyperball_eps)).to(dtype=adam_direction.dtype)

    return adam_direction


def projection_stats(direction, param):
    if direction is None:
        return None
    u = direction.detach().float().reshape(-1)
    w = param.detach().float().reshape(-1)
    direction_fro = torch.linalg.vector_norm(u).item()
    param_fro = torch.linalg.vector_norm(w).item()
    inner = torch.dot(u, w).item()
    if param_fro == 0.0:
        coeff = 0.0
        parallel_fro = 0.0
        orthogonal_fro = direction_fro
    else:
        coeff = inner / (param_fro * param_fro)
        parallel_fro = abs(inner) / param_fro
        orthogonal_fro = max(direction_fro * direction_fro - parallel_fro * parallel_fro, 0.0) ** 0.5
    return {
        "inner_product": inner,
        "coefficient": coeff,
        "parallel_fro": parallel_fro,
        "orthogonal_fro": orthogonal_fro,
    }


@torch.no_grad()
def collect_pre_step_parameter_stats(
    parameter_infos,
    optimizer,
    optimizer_group_by_param_id,
    tensor_norm_stats,
    default_optimizer_name,
):
    """
    Collect gradient and raw optimizer-update statistics before optimizer.step().

    Gradient spectral norm is intentionally skipped. SignSGD update spectral norm
    is also skipped because sign updates are dense +/-1 matrices whose spectral
    norm is not the optimizer geometry we want to track here.
    """

    records = []
    for info in parameter_infos:
        param = info["parameter"]
        param_id = id(param)
        group = optimizer_group_by_param_id[param_id]
        optimizer_kind = group.get("optimizer_name", default_optimizer_name)
        update = optimizer_update_without_lr(param, group, optimizer, default_optimizer_name)
        update_include_spectral = optimizer_kind not in {"signsgd", "norm_control_signsgd"}
        records.append({
            "name": info["name"],
            "shape": tuple(param.shape),
            "ndim": param.ndim,
            "numel": param.numel(),
            "optimizer": optimizer_kind,
            "parameter_kind": group.get("parameter_kind", "unknown"),
            "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
            # The parameter norm is filled after optimizer.step(), so it reflects
            # the optimizer update plus any norm-control projection.
            "parameter": None,
            "gradient": tensor_norm_stats(param.grad, include_spectral=False),
            "gradient_proj": projection_stats(param.grad, param),
            "update": tensor_norm_stats(
                update,
                include_matrix_shape_stats=True,
                include_spectral=update_include_spectral,
            ),
            "update_proj": projection_stats(update, param),
        })
        del update
    return records


@torch.no_grad()
def attach_post_step_parameter_stats(records, parameter_infos, tensor_norm_stats):
    for record, info in zip(records, parameter_infos):
        record["parameter"] = tensor_norm_stats(
            info["parameter"],
            include_matrix_shape_stats=True,
            include_spectral=True,
        )

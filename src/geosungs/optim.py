"""Device-appropriate Adam with checkpoint-compatible state restoration."""

import os

import torch


def make_adam(parameters, *, lr):
    parameters = list(parameters)
    # SH0 configurations retain an empty shN parameter for gsplat's parameter contract.
    use_fused = all(p.is_cuda and p.numel() > 0 for p in parameters)
    return torch.optim.Adam(parameters, lr=lr, eps=1e-15, fused=use_fused)


class GaussianAdam:
    """Batch dispatch without replacing the optimizers owned by gsplat strategies.

    Parameter and state references are gathered anew each step: duplicate/split/
    prune may replace any of them. Unsupported optimizer options use Adam.step.
    Appearance keeps its own optimizer/scheduler and is not part of this batch.
    """

    def __init__(self):
        self.backend = os.environ.get("GEOSUNGS_ADAM_BACKEND", "batched")
        if self.backend not in ("batched", "torch"):
            raise ValueError("GEOSUNGS_ADAM_BACKEND must be batched or torch")
        self.coefficients = {}

    @staticmethod
    def _supported(optimizer):
        if type(optimizer) is not torch.optim.Adam:
            return False
        if optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks:
            return False
        if hasattr(optimizer, "grad_scale") or hasattr(optimizer, "found_inf"):
            return False
        for group in optimizer.param_groups:
            if (
                any(
                    group.get(k, False)
                    for k in (
                        "amsgrad",
                        "maximize",
                        "capturable",
                        "differentiable",
                        "decoupled_weight_decay",
                    )
                )
                or group["weight_decay"] != 0
                or not group["fused"]
            ):
                return False
            if not isinstance(group["lr"], float) or not all(
                isinstance(b, float) for b in group["betas"]
            ):
                return False
            for param in group["params"]:
                if param.grad is None or not param.numel():
                    continue
                if not (
                    param.is_cuda
                    and param.dtype == torch.float32
                    and param.is_contiguous()
                    and not param.grad.is_sparse
                    and param.grad.dtype == torch.float32
                    and param.grad.is_contiguous()
                ):
                    return False
                state = optimizer.state.get(param, {})
                if state and not (
                    state["step"].device == param.device
                    and state["step"].dtype == torch.float32
                    and all(
                        state[k].shape == param.shape
                        and state[k].dtype == param.dtype
                        and state[k].device == param.device
                        and state[k].is_contiguous()
                        for k in ("exp_avg", "exp_avg_sq")
                    )
                ):
                    return False
        return True

    @torch.no_grad()
    def step(self, optimizers):
        batches = {}
        for optimizer in optimizers:
            if self.backend == "torch" or not self._supported(optimizer):
                optimizer.step()
                continue
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if param.grad is None or not param.numel():
                        continue
                    state = optimizer.state[param]
                    if not state:
                        state["step"] = torch.zeros((), device=param.device, dtype=torch.float32)
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)
                    key = (param.device, tuple(group["betas"]), group["eps"])
                    batches.setdefault(key, []).append(
                        (
                            param,
                            param.grad,
                            state["exp_avg"],
                            state["exp_avg_sq"],
                            state["step"],
                            group["lr"],
                        )
                    )
        if not batches:
            return
        from ._adam import update

        for (device, betas, eps), entries in batches.items():
            with torch.cuda.device(device):
                key = (device, torch.cuda.current_stream(device).cuda_stream, betas, eps)
                coefficients = self.coefficients.get(key)
                if coefficients is None or coefficients.shape[0] != len(entries):
                    coefficients = torch.empty(
                        (len(entries), 2), device=device, dtype=torch.float32
                    )
                    self.coefficients[key] = coefficients
                update(entries, coefficients, betas, eps)
                # Triton writes are invisible to autograd's mutation tracking.
                torch.autograd.graph.increment_version(
                    [
                        value
                        for entry in entries
                        for value in (entry[0], entry[2], entry[3], entry[4])
                    ]
                )


def restore_adam(optimizer, saved):
    """Use the current backend, rather than silently restoring the saved backend flag.

    torch's load_state_dict uses the destination group flags when placing the step
    tensor: fused Adam needs it on the parameter device, ordinary Adam uses CPU.
    Keep saved moment estimates, counters, learning rates and parameter mappings.
    """
    groups = []
    for current, previous in zip(optimizer.param_groups, saved["param_groups"], strict=True):
        groups.append({**previous, "fused": current["fused"], "foreach": None})
    optimizer.load_state_dict({**saved, "param_groups": groups})
    # Fused -> ordinary migration also needs to move an already-tensor step to CPU.
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param, {})
            if "step" in state:
                device = param.device if group["fused"] or group.get("capturable") else "cpu"
                state["step"] = state["step"].to(device=device, dtype=torch.float32)

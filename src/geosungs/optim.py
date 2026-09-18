"""Device-appropriate Adam with checkpoint-compatible state restoration."""

import torch


def make_adam(parameters, *, lr):
    parameters = list(parameters)
    # SH0 configurations retain an empty shN parameter for gsplat's parameter contract.
    use_fused = all(p.is_cuda and p.numel() > 0 for p in parameters)
    return torch.optim.Adam(parameters, lr=lr, eps=1e-15, fused=use_fused)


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

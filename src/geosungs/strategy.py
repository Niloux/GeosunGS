"""Adaptive density control driven by the 3D position gradient.

Ported from 3dgrut's ``GSStrategy`` (``threedgrut/strategy/gs.py``, Apache-2.0) so that
densify/prune works on the 3DGUT(Eval3D) path. gsplat's ``DefaultStrategy`` cannot run
there: it grows Gaussians from ``info["means2d"].grad``, and the eval3d rasterizer
evaluates responses in world space without ever consuming the projected 2D mean, so that
gradient does not exist. This strategy only reads the 3D position gradient, per-view
visibility and the Gaussian parameters, all of which are projection-independent.

Beyond upstream 3dgrut it also carries gsplat's screen-size branch (optional, off by
default) and a hard Gaussian cap, because the fisheye footprint is better described by the
UT-projected radii than by the 3D scale alone, and ADC has no natural bound.

Differences from upstream 3dgrut, all deliberate:

- Visibility comes from ``info["radii"] > 0`` (the UT projection reports it on the eval3d
  path as well), falling back to 3dgrut's ``grad != 0`` proxy when radii are unavailable.
- Grow and prune share ``train.refine_every``; 3dgrut schedules them separately (300 vs 100).
- 3dgrut's ``split.n_gaussians`` is fixed at 2 (the 3DGS value) because gsplat's split
  operator hardcodes it.
- 3dgrut's camera-normal scale pruning and weight pruning are not ported; both are disabled
  by default upstream and the latter reads a buffer nothing writes in current 3dgrut main.
- Screen-size split/prune and the cap are this project's additions, on top of gsplat's
  formulations; unlike gsplat, a Gaussian selected for the screen-size split is not also
  duplicated in the same pass.
"""

import torch
from gsplat.strategy.ops import duplicate, remove, reset_opa, split

from .progress import logger


class GSStrategy:
    """Clone/split by 3D gradient and screen size, prune, reset opacity, cap the count."""

    def __init__(self, cfg, scene_scale: float):
        self.scene_scale = float(scene_scale)
        self.refine_start = cfg.refine_start
        self.refine_stop = cfg.refine_stop
        self.refine_every = cfg.refine_every
        self.clone_grad_threshold = cfg.clone_grad_threshold
        self.split_grad_threshold = cfg.split_grad_threshold
        self.relative_size_threshold = cfg.relative_size_threshold
        self.prune_opacity = cfg.prune_opacity
        self.reset_every = cfg.reset_every
        self.reset_opacity = cfg.reset_opacity
        self.distance_weighted_grad = cfg.distance_weighted_grad
        self.grow_scale2d = cfg.grow_scale2d
        self.prune_scale2d = cfg.prune_scale2d
        self.refine_scale2d_stop_iter = cfg.refine_scale2d_stop_iter
        self.track_scale2d = cfg.refine_scale2d_stop_iter > 0
        self.max_gaussians = cfg.max_gaussians

    def initialize_state(self) -> dict:
        # Sized on first use so the buffers follow Gaussian count changes and stay
        # compatible with checkpoints written before this strategy existed.
        return {"grad_norm_accum": None, "grad_norm_denom": None, "radii": None}

    def check_sanity(self, params, optimizers) -> None:
        for key in ("means", "scales", "quats", "opacities"):
            assert key in params, f"{key} is required in params but missing."
            assert key in optimizers, f"{key} is required in optimizers but missing."

    def step_pre_backward(self, params, optimizers, state, step, info) -> None:
        """Nothing to retain: the signal is a leaf parameter gradient, not a render buffer."""

    @torch.no_grad()
    def step_post_backward(
        self, params, optimizers, state, step, info, sensor_position=None
    ) -> None:
        """Accumulate this step's gradient, then grow, prune and reset opacities."""
        if step < self.refine_stop:
            self._accumulate(params, state, info, sensor_position)
        if self._due(step, self.refine_every) and state.get("grad_norm_accum") is not None:
            self._grow_and_prune(params, optimizers, state, step)
            state["grad_norm_accum"].zero_()
            state["grad_norm_denom"].zero_()
            if state.get("radii") is not None:
                state["radii"].zero_()
        # Opacity reset runs last, as in 3dgrut, so the grown/pruned set is what gets clamped.
        if step > 0 and step < self.refine_stop and step % self.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state=state, value=self.reset_opacity)

    def _due(self, step: int, every: int) -> bool:
        return self.refine_start < step < self.refine_stop and step % every == 0

    def _scale2d_active(self, step: int) -> bool:
        return self.track_scale2d and step < self.refine_scale2d_stop_iter

    @torch.no_grad()
    def _accumulate(self, params, state, info, sensor_position) -> None:
        grads = params["means"].grad
        if grads is None:
            return
        count = params["means"].shape[0]
        if (
            state.get("grad_norm_accum") is None
            or state["grad_norm_accum"].shape[0] != count
            or state.get("radii") is None
        ):
            device = grads.device
            state["grad_norm_accum"] = torch.zeros(count, device=device, dtype=torch.float32)
            state["grad_norm_denom"] = torch.zeros(count, device=device, dtype=torch.float32)
            state["radii"] = torch.zeros(count, device=device, dtype=torch.float32)
        visible, screen = self._view_stats(grads, info, count)
        if self.track_scale2d and screen is not None:
            state["radii"] = torch.maximum(state["radii"], screen)
        norms = grads.detach().norm(dim=-1) / 2
        if self.distance_weighted_grad and sensor_position is not None:
            sensor = torch.as_tensor(
                sensor_position, device=grads.device, dtype=grads.dtype
            ).reshape(-1, 3)[0]
            norms = norms * (params["means"].detach() - sensor).norm(dim=-1)
        # Keep the shape fixed: boolean indexing compacts on CUDA and synchronizes
        # with the host. where also excludes nonfinite invisible gradients.
        state["grad_norm_accum"].add_(torch.where(visible, norms, 0))
        state["grad_norm_denom"].add_(visible)

    def _view_stats(self, grads, info, count: int):
        """Return per-Gaussian visibility and the largest normalized screen radius."""
        radii = info.get("radii") if isinstance(info, dict) else None
        width = info.get("width") if isinstance(info, dict) else None
        height = info.get("height") if isinstance(info, dict) else None
        if radii is None or width is None or height is None:
            return (grads.detach() != 0).any(dim=-1), None
        # [..., C, N, 2] per-view ellipses; a Gaussian counts once per view it projects into.
        views = radii.reshape(-1, count, radii.shape[-1])
        visible_views = (views > 0).all(dim=-1)
        if not self.track_scale2d:
            return visible_views.any(dim=0), None
        screen = views.max(dim=-1).values.masked_fill(~visible_views, 0).max(dim=0).values
        return visible_views.any(dim=0), screen / float(max(width, height))

    @torch.no_grad()
    def _grow_and_prune(self, params, optimizers, state, step: int) -> None:
        count = params["means"].shape[0]
        denom = state["grad_norm_denom"].clamp_min(1)
        grad_norm = state["grad_norm_accum"] / denom
        grad_norm[grad_norm.isnan()] = 0.0
        is_small = (
            params["scales"].exp().max(dim=-1).values
            <= self.relative_size_threshold * self.scene_scale
        )
        is_dupli = (grad_norm >= self.clone_grad_threshold) & is_small
        is_split = (grad_norm >= self.split_grad_threshold) & ~is_small
        # Screen-size signal: a footprint larger than grow_scale2d splits even when the 3D
        # scale looks small, which is what fisheye edges need. Splitting wins over cloning.
        radii = state.get("radii")
        if self._scale2d_active(step) and radii is not None:
            is_split = is_split | (radii > self.grow_scale2d)
            is_dupli = is_dupli & ~is_split
        candidates = is_dupli | is_split
        n_candidates = int(candidates.sum())
        room = self.max_gaussians - count
        capped = n_candidates > room
        if capped:
            is_dupli, is_split = self._rank_by_gradient(
                is_dupli, is_split, candidates, grad_norm, room
            )
        n_dupli = int(is_dupli.sum())
        if n_dupli:
            duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)
        # Gaussians created by duplication are never split in the same pass.
        is_split = torch.cat(
            [is_split, torch.zeros(n_dupli, dtype=torch.bool, device=is_split.device)]
        )
        n_split = int(is_split.sum())
        if n_split:
            split(params=params, optimizers=optimizers, state=state, mask=is_split)
        is_prune = params["opacities"].sigmoid().flatten() < self.prune_opacity
        # radii are re-read after growing: the operators keep the buffers in sync with the
        # new parameter order, so the mask length and the index order are both valid.
        radii = state.get("radii")
        if self._scale2d_active(step) and radii is not None:
            is_prune = is_prune | (radii > self.prune_scale2d)
        n_prune = int(is_prune.sum())
        if n_prune:
            remove(params=params, optimizers=optimizers, state=state, mask=is_prune)
        # Log the completed-update count (step + 1) so it matches the training/evaluation logs.
        logger.info(
            "ADC | step=%s | 复制=%s | 分裂=%s | 剪枝=%s | Gaussian=%s（原 %s）",
            step + 1,
            n_dupli,
            n_split,
            n_prune,
            f"{len(params['means']):,}",
            f"{count:,}",
        )
        if capped:
            logger.info(
                "ADC 数量上限 | step=%s | 候选=%s | 上限=%s | 实际复制=%s | 实际分裂=%s",
                step + 1,
                n_candidates,
                f"{self.max_gaussians:,}",
                n_dupli,
                n_split,
            )

    def _rank_by_gradient(self, is_dupli, is_split, candidates, grad_norm, room: int):
        """Keep only the highest-gradient candidates so the cap is never exceeded."""
        keep = torch.zeros_like(candidates)
        if room > 0:
            selected = torch.where(candidates)[0]
            best = torch.topk(grad_norm[selected], room, largest=True).indices
            keep[selected[best]] = True
        return is_dupli & keep, is_split & keep

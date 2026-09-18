"""Keep backend-specific rendering choices at one boundary."""

import torch


def render(params, sample, degree: int, eval3d: bool, render_mode="RGB"):
    from gsplat import rasterization

    cam = sample["camera"]
    device = params["means"].device
    kwargs = {}
    for name, value in (("radial_coeffs", cam.radial), ("tangential_coeffs", cam.tangential)):
        if value is not None:
            kwargs[name] = torch.tensor(value, device=device)[None]
    return rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=params["scales"].exp(),
        opacities=params["opacities"].sigmoid(),
        colors=torch.cat((params["sh0"], params["shN"]), dim=1),
        viewmats=sample["viewmat"],
        Ks=sample["K"],
        width=cam.width,
        height=cam.height,
        sh_degree=degree,
        packed=False,
        camera_model=cam.model,
        with_ut=eval3d or bool(kwargs) or cam.model == "fisheye",
        with_eval3d=eval3d,
        rasterize_mode="classic",
        render_mode=render_mode,
        **kwargs,
    )


def render_scene(params, sample, degree, eval3d, sky=None):
    colors, alpha, info = render(params, sample, degree, eval3d)
    if sky is not None:
        sky_colors, _, _ = render(sky, sample, degree, eval3d)
        colors = colors + (1 - alpha) * sky_colors
    return colors, alpha, info

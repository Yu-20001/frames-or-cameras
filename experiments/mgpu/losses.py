"""Image and temporal regularization losses after frame zero."""

import torch
import torch.nn.functional as F

from experiments.g0 import g0
from external import build_rotation, calc_ssim
from helpers import l1_loss_v1, quat_mult

COMPILE_MODE = "max-autotune-no-cudagraphs"


def row_bounds(rows, rank, ranks):
    """Return the half-open interval owned by rank in an ordered set of rows."""
    return rows * rank // ranks, rows * (rank + 1) // ranks


def gaussian_indices(params):
    """Build fixed foreground and background indices in Gaussian order."""
    is_fg = params["seg_colors"][:, 0].detach() > 0.5
    return is_fg.nonzero(as_tuple=True)[0], (~is_fg).nonzero(as_tuple=True)[0]


def image_loss(params, view, variables):
    """Render the RGB image and segmentation, updating rasterizer bookkeeping."""
    rv = g0.params2rendervar(params)
    rv["means2D"].retain_grad()
    renderer = g0.Renderer(raster_settings=view["cam"])
    im, radius, _ = renderer(**rv)
    cid = view["id"]
    im = torch.exp(params["cam_m"][cid])[:, None, None] * im + params["cam_c"][cid][:, None, None]
    l_im = 0.8 * l1_loss_v1(im, view["im"]) + 0.2 * (1.0 - calc_ssim(im, view["im"]))

    seg_rv = g0.params2rendervar(params)
    seg_rv["colors_precomp"] = params["seg_colors"]
    seg, _, _ = renderer(**seg_rv)
    l_seg = 0.8 * l1_loss_v1(seg, view["seg"]) + 0.2 * (1.0 - calc_ssim(seg, view["seg"]))

    with torch.no_grad():
        seen = radius > 0
        variables["max_2D_radius"][seen] = torch.maximum(radius[seen], variables["max_2D_radius"][seen])
    variables["seen"] = seen
    variables["means2D"] = rv["means2D"]
    return l_im + 3.0 * l_seg


def regularizer(params, variables, fg, bg):
    """Return the full weighted regularizer."""
    return regularizer_shard(params, variables, fg, bg, 0, 1)


@torch.compiler.disable
def _normalize_background(unnorm_rot, bg_idx):
    # Keep the upstream rounding before L1. Fused normalization can shift
    # nearly unchanged quaternions across zero and flip the L1 subgradient.
    return F.normalize(unnorm_rot[bg_idx])


def regularizer_shard(params, variables, fg, bg, rank, ranks):
    """Return one rank's contribution to the weighted regularizer."""
    means = params["means3D"]
    unnorm_rot = params["unnorm_rotations"]
    rgb = params["rgb_colors"]
    fg_rows = slice(*row_bounds(fg.numel(), rank, ranks))
    bg_rows = slice(*row_bounds(bg.numel(), rank, ranks))
    all_rows = slice(*row_bounds(means.shape[0], rank, ranks))
    bg_idx = bg[bg_rows]
    bg_normalized = _normalize_background(unnorm_rot, bg_idx)

    fg_pts = means[fg]
    fg_rot = F.normalize(unnorm_rot[fg])
    rel_rot = quat_mult(fg_rot, variables["prev_inv_rot_fg"])
    nbr_idx = variables["neighbor_indices"][fg_rows]
    nbr_w = variables["neighbor_weight"][fg_rows]
    # Each shard still reads its neighbors' current positions and rotations.
    curr_offset = fg_pts[nbr_idx] - fg_pts[fg_rows, None]
    rot = build_rotation(rel_rot[fg_rows])
    in_prev = (rot.transpose(2, 1)[:, None] @ curr_offset[:, :, :, None]).squeeze(-1)
    mag = torch.sqrt(curr_offset.square().sum(-1) + 1e-20)

    # Match the upstream means, dividing every shard by the full element count.
    neighbor_count = variables["neighbor_indices"].numel()
    rigid_sq = (in_prev - variables["prev_offset"][fg_rows]).square().sum(-1)
    rot_sq = (rel_rot[nbr_idx] - rel_rot[fg_rows, None]).square().sum(-1)
    iso_sq = (mag - variables["neighbor_dist"][fg_rows]).square()
    l_rigid = torch.sqrt(rigid_sq * nbr_w + 1e-20).sum() / neighbor_count
    l_rot = torch.sqrt(rot_sq * nbr_w + 1e-20).sum() / neighbor_count
    l_iso = torch.sqrt(iso_sq * nbr_w + 1e-20).sum() / neighbor_count
    l_floor = fg_pts[fg_rows, 1].clamp(min=0).sum() / fg.numel()

    bg_pts = (means[bg_idx] - variables["init_bg_pts"][bg_rows]).abs().sum(-1)
    bg_rot = (bg_normalized - variables["init_bg_rot"][bg_rows]).abs().sum(-1)
    l_bg = bg_pts.sum() / bg.numel() + bg_rot.sum() / bg.numel()
    l_col = (rgb[all_rows] - variables["prev_col"][all_rows]).abs().sum(-1).sum() / means.shape[0]
    return 4.0 * l_rigid + 4.0 * l_rot + 2.0 * l_iso + 2.0 * l_floor + 20.0 * l_bg + 0.01 * l_col

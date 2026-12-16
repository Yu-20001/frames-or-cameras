"""Installation check: one forward pass of tiny-cuda-nn and of the rasterizer on the GPU.
Uses the authors' frame 0, initial 3DGS and warmed-up NTC, and checks that the warm-up parameters are still a near-identity transform with this tinycudann version."""
import common
from common import load_config, SUITE, torch
import tinycudann, diff_gaussian_rasterization
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.image_utils import psnr

dataset, opt, pipe, args = load_config()
import os, shutil
work = f"{common.HERE}/../../scratch/gstream_smoke"
# work on a copy: loading a scene writes points3D.ply next to sparse/0
shutil.copytree(f"{SUITE}/frame000000", f"{work}/frame000000", dirs_exist_ok=True)
dataset.source_path = f"{work}/frame000000"
dataset.images = "images"
dataset.output_path = work
gaussians = GaussianModel(dataset.sh_degree, opt.rotate_sh)
dataset.resolution = 2                               # the supplied frame 0 is full resolution; training uses half
scene = Scene(dataset, gaussians, load_iteration=args.first_load_iteration, shuffle=False)
gaussians.training_one_frame_setup(opt)
bg = torch.zeros(3, device="cuda")
cam = scene.getTestCameras()[0]
with torch.no_grad():
    im0 = render(cam, gaussians, pipe, bg)["render"].clamp(0, 1)
    p0 = psnr(im0, cam.original_image).mean().item()
    print(f"rasterizer forward: image {tuple(im0.shape)}, gaussians {gaussians.get_xyz.shape[0]}, "
          f"{cam.image_name} PSNR {p0:.2f} dB")
    gaussians.query_ntc()
    d = gaussians._d_xyz.abs(); r = gaussians._d_rot
    print(f"tinycudann {tinycudann.__file__}\nNTC forward: params {sum(p.numel() for p in gaussians.ntc.parameters())}, "
          f"|d_xyz| mean {d.mean():.3e} max {d.max():.3e}, d_rot mean {[round(x, 4) for x in r.mean(0).tolist()]}")
    im1 = render(cam, gaussians, pipe, bg)["render"].clamp(0, 1)
    print(f"render after NTC: PSNR {psnr(im1, cam.original_image).mean().item():.2f} dB, "
          f"PSNR(before, after) {psnr(im1, im0).mean().item():.2f} dB")
print("SMOKE_OK")

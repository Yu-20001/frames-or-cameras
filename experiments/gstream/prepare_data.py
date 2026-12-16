"""Preprocess N3DV flame_steak as in the 3DGStream README, with pycolmap in place of colmap image_undistorter.
usage: prepare_data.py --frames 50
Input: data/raw/flame_steak/camXX.mp4. Output: data/flame_steak/frameNNNNNN/{images_2,sparse/0}, from frame000000.
Cameras come from the authors' test/flame_steak_suite/frame000000 (copied, never modified).
Frame 0 is compared (PSNR) with the authors' undistorted images to check extraction, color and undistortion."""
import argparse, glob, json, math, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pycolmap
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = f"{HERE}/third_party/3DGStream/test/flame_steak_suite/frame000000"
ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=50)
a = ap.parse_args()
raw, out, tmp = f"{HERE}/data/raw/flame_steak", f"{HERE}/data/flame_steak", f"{HERE}/data/tmp"
videos = sorted(glob.glob(f"{raw}/cam*.mp4"))
assert len(videos) == 21, videos


def extract(v):
    cam = os.path.basename(v)[:-4]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", v, "-frames:v", str(a.frames), "-start_number", "0",
                    f"{tmp}/{cam}_%06d.png"], check=True)


os.makedirs(tmp, exist_ok=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(extract, videos))
check = {}
for t in range(a.frames):
    d = f"{out}/frame{t:06d}"
    work = f"{tmp}/w"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f"{work}/in")
    for v in videos:
        cam = os.path.basename(v)[:-4]
        os.rename(f"{tmp}/{cam}_{t:06d}.png", f"{work}/in/{cam}.png")
    pycolmap.undistort_images(f"{work}/out", f"{SRC}/distorted/sparse/0", f"{work}/in")
    if t == 0:
        for p in sorted(glob.glob(f"{SRC}/images/*.png")):
            x = np.asarray(Image.open(p).convert("RGB"), np.float64)
            y = np.asarray(Image.open(f"{work}/out/images/{os.path.basename(p)}").convert("RGB"), np.float64)
            assert x.shape == y.shape, (x.shape, y.shape)
            mse = ((x - y) ** 2).mean()
            check[os.path.basename(p)] = 99.0 if mse == 0 else 10 * math.log10(255 ** 2 / mse)
        print("frame 0 vs authors' undistorted images, PSNR min/mean:",
              round(min(check.values()), 2), round(sum(check.values()) / len(check), 2), flush=True)
        os.makedirs(f"{HERE}/results", exist_ok=True)
        json.dump(check, open(f"{HERE}/results/preprocess_check.json", "w"), indent=1)
        assert min(check.values()) > 35, "extracted or undistorted frames do not match the authors' images"
    os.makedirs(f"{d}/images_2", exist_ok=True)
    # cameras: every frame uses the authors' sparse/0, as scripts/copy_cams.py does
    shutil.rmtree(f"{d}/sparse", ignore_errors=True)
    shutil.copytree(f"{SRC}/sparse", f"{d}/sparse")
    imgs = sorted(glob.glob(f"{work}/out/images/*.png"))
    assert len(imgs) == 21
    for p in imgs:
        shutil.copy(p, f"{d}/images_2/")
    with ThreadPoolExecutor(8) as ex:                 # one magick per image, in parallel (same result as one batch)
        list(ex.map(lambda p: subprocess.run(["magick", "mogrify", "-resize", "50%", p], check=True,
                                             env=dict(os.environ, MAGICK_THREAD_LIMIT="2")),
                    sorted(glob.glob(f"{d}/images_2/*.png"))))
    print(f"frame {t:06d} done", flush=True)
shutil.rmtree(tmp)
print("PREPARE_DONE", Image.open(f"{out}/frame000000/images_2/cam00.png").size)

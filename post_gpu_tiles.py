import argparse
import json
import os
import sys

import numpy as np
import time
from PIL import Image, ImageCms


def ensure_cmyk_profile(path):
    if os.path.exists(path):
        return path
    if path and path.lower().endswith(".icc"):
        raise FileNotFoundError(f"CMYK ICC not found: {path}")

    # ECI ISO Coated v2 (ECI) profile package
    url = "https://www.eci.org/_media/downloads/icc_profiles_from_eci/eci_offset_2009.zip"
    import zipfile
    import io
    import requests

    r = requests.get(url, timeout=60)
    r.raise_for_status()

    if not r.content.startswith(b"PK"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        bad_path = os.path.join(os.path.dirname(path), "eci_offset_2009.download")
        with open(bad_path, "wb") as f:
            f.write(r.content)
        raise RuntimeError(f"Downloaded file is not a zip. Saved to {bad_path}")

    z = zipfile.ZipFile(io.BytesIO(r.content))
    # Try common filename variants
    candidates = [
        "ISOcoated_v2_300_eci.icc",
        "ISOcoated_v2_eci.icc",
        "ISOcoated_v2_300_eci.icc",
        "ISOcoated_v2_eci.icc",
    ]
    names = set(z.namelist())
    pick = None
    for c in candidates:
        for n in names:
            if n.endswith(c):
                pick = n
                break
        if pick:
            break
    if not pick:
        raise RuntimeError("CMYK ICC not found in ECI zip")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with z.open(pick) as src, open(path, "wb") as dst:
        dst.write(src.read())

    return path


def gpu_unsharp(img_np, amount=0.3):
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import gaussian_filter
    except Exception as e:
        raise RuntimeError("CuPy/cupyx.scipy required for GPU post") from e

    x = cp.asarray(img_np, dtype=cp.float32) / 255.0
    blur = gaussian_filter(x, sigma=1.0)
    y = x + amount * (x - blur)
    y = cp.clip(y, 0.0, 1.0)
    out = (y * 255.0).astype(cp.uint8)
    return cp.asnumpy(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default="tiles_cmyk")
    ap.add_argument("--out", default="png_tiles")
    ap.add_argument("--cmyk-icc", default=os.path.join("profiles", "ISOcoated_v2_eci.icc"))
    ap.add_argument("--sharpen", type=float, default=0.3)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--log-every", type=int, default=1)
    args = ap.parse_args()

    meta_path = os.path.join(args.tiles, "meta.json")
    if not os.path.exists(meta_path):
        print("meta.json not found. Run render_tiles.py first.")
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    cmyk_profile = ensure_cmyk_profile(args.cmyk_icc)
    srgb_profile = ImageCms.createProfile("sRGB")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    rows = meta["rows"]
    cols = meta["cols"]

    transform = ImageCms.buildTransformFromOpenProfiles(
        ImageCms.ImageCmsProfile(cmyk_profile),
        srgb_profile,
        "CMYK",
        "RGB",
        renderingIntent=0,
        flags=0,
    )

    total = rows * cols
    t_start = time.perf_counter()
    done = 0
    for r in range(rows):
        for c in range(cols):
            t0 = time.perf_counter()
            name = f"tile_r{r:03d}_c{c:03d}.pam"
            src = os.path.join(args.tiles, name)
            if not os.path.exists(src):
                print("missing", src)
                continue

            img = Image.open(src)
            rgb = ImageCms.applyTransform(img, transform)

            if args.gpu:
                arr = np.asarray(rgb)
                arr = gpu_unsharp(arr, amount=args.sharpen)
                rgb = Image.fromarray(arr, mode="RGB")

            out_name = f"tile_r{r:03d}_c{c:03d}.png"
            out_path = os.path.join(args.out, out_name)
            rgb.save(out_path, format="PNG")
            done += 1
            if args.log_every > 0 and (done % args.log_every == 0 or done == total):
                dt = time.perf_counter() - t0
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{done}/{total}] {ts} tile r{r:03d} c{c:03d} -> {out_name} ({dt:.2f}s)")
    total_dt = time.perf_counter() - t_start
    ts_done = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Done {done}/{total} tiles in {total_dt:.2f}s at {ts_done}")


if __name__ == "__main__":
    main()

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import fitz  # pymupdf


def _render_tile(args):
    pdf_path, page_index, dpi, colorspace_name, tile_px, r, c, out_dir = args
    t0 = time.perf_counter()
    doc = fitz.open(pdf_path)
    page = doc[page_index]

    if colorspace_name == "CMYK":
        colorspace = fitz.csCMYK
    elif colorspace_name == "RGB":
        colorspace = fitz.csRGB
    else:
        colorspace = fitz.csGRAY

    tile_w_pt = tile_px / dpi * 72.0
    tile_h_pt = tile_w_pt

    x0 = c * tile_w_pt
    y0 = r * tile_h_pt
    x1 = min(x0 + tile_w_pt, page.rect.width)
    y1 = min(y0 + tile_h_pt, page.rect.height)

    clip = fitz.Rect(x0, y0, x1, y1)
    pix = page.get_pixmap(dpi=dpi, colorspace=colorspace, alpha=False, clip=clip)

    out_name = f"tile_r{r:03d}_c{c:03d}.pam"
    out_path = os.path.join(out_dir, out_name)
    pix.save(out_path)

    doc.close()
    dt = time.perf_counter() - t0
    return (r, c, out_name, os.getpid(), dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="ok1.pdf")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=1200)
    ap.add_argument("--tile", type=int, default=8192)
    ap.add_argument("--out", default="tiles_cmyk")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--start-index", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    doc = fitz.open(args.pdf)
    page = doc[args.page]
    page_w_pt = page.rect.width
    page_h_pt = page.rect.height
    doc.close()

    tile_w_pt = args.tile / args.dpi * 72.0
    tile_h_pt = tile_w_pt

    cols = math.ceil(page_w_pt / tile_w_pt)
    rows = math.ceil(page_h_pt / tile_h_pt)

    meta = {
        "pdf": os.path.abspath(args.pdf),
        "page": args.page,
        "dpi": args.dpi,
        "tile_px": args.tile,
        "page_size_pt": [page_w_pt, page_h_pt],
        "rows": rows,
        "cols": cols,
        "out_dir": os.path.abspath(args.out),
    }

    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    tasks = []
    for r in range(rows):
        for c in range(cols):
            tasks.append((args.pdf, args.page, args.dpi, "CMYK", args.tile, r, c, args.out))

    if args.start_index > 0:
        tasks = tasks[args.start_index :]

    total = len(tasks)
    t_start = time.perf_counter()
    if args.jobs <= 1:
        done = 0
        for t in tasks:
            r, c, out_name, pid, dt = _render_tile(t)
            done += 1
            if args.log_every > 0 and (done % args.log_every == 0 or done == total):
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                print(
                    f"[{done}/{total}] {ts} pid={pid} tile r{r:03d} c{c:03d} -> {out_name} ({dt:.2f}s)",
                    flush=True,
                )
    else:
        done = 0
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = [ex.submit(_render_tile, t) for t in tasks]
            for fut in as_completed(futures):
                r, c, out_name, pid, dt = fut.result()
                done += 1
                if args.log_every > 0 and (done % args.log_every == 0 or done == total):
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    print(
                        f"[{done}/{total}] {ts} pid={pid} tile r{r:03d} c{c:03d} -> {out_name} ({dt:.2f}s)",
                        flush=True,
                    )
    total_dt = time.perf_counter() - t_start
    ts_done = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Done {total}/{total} tiles in {total_dt:.2f}s at {ts_done}", flush=True)


if __name__ == "__main__":
    main()

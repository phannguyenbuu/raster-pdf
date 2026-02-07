import fitz, math

dpi = 1200
tile_px = 8192

doc = fitz.open("ok1.pdf")
page = doc[0]

tile_w_pt = tile_px / dpi * 72.0
cols = math.ceil(page.rect.width / tile_w_pt)
rows = math.ceil(page.rect.height / tile_w_pt)

# bottom-right tile, forced to full tile size (8192x8192)
x1 = page.rect.width
y1 = page.rect.height
x0 = x1 - tile_w_pt
y0 = y1 - tile_w_pt

clip = fitz.Rect(x0, y0, x1, y1)
pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False, clip=clip)
pix.save("tile_preview_br.png")

print("saved tile_preview_br.png", "rows", rows, "cols", cols, "tile_size_px", tile_px)

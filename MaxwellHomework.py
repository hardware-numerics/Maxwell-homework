"""My Maxwell Homework | A Christmas tree in a 2D Yee–ADE solver."""

import argparse
from io import BytesIO
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

# %% Try changing one parameter at a time.
loss = 0.003  # Drude damping divided by the carrier angular frequency
delays = (3.0, 5.0, 7.0)  # Gaussian pulse centres, bottom to top
steps_per_frame = 7
fps = 30
# %% Grid and geometry (c = eps0 = mu0 = lambda0 = 1)
h = 0.04
# Keep a full wavelength above the visible frame for the top absorber.
visible_rows = 300
Nx, Ny = 280, visible_rows + 25
Lx, Ly = Nx * h, Ny * h
x, y = (np.arange(Nx) + 0.5) * h, (np.arange(Ny) + 0.5) * h
X, Y = np.meshgrid(x, y, indexing="ij")
cx = Lx / 2
w = 2 * np.pi
gamma = loss * w
dt = 0.65 * h / np.sqrt(2)
# Three independent open dielectric guides embedded in different materials.
# No PEC: leakage, refraction and interface modes remain possible.
# Region IDs: 0 air, 1 DPS, 2 DNG, 3 DNZ, 4 bauble, 5 snowflake.
region = np.zeros_like(X, dtype=int)
for lo, hi, width, tip, mat in [
    (2.4, 4.9, 4.1, 7.0, 2),
    (4.9, 7.0, 3.0, 9.0, 3),
    (7.0, 10.4, 2.0, 10.4, 1),
]:
    inside = (Y >= lo) & (Y < hi) & (np.abs(X - cx) < width * (tip - Y) / (tip - lo))
    region[inside] = mat
tree = region > 0
channel = np.zeros_like(tree)
sources = []
for j, (half, yend, sag, side, tilt) in enumerate(
    [
        (2.65, 3.65, 0.65, -1, 0.26),
        (1.65, 5.95, 0.48, 1, -0.19),
        (0.95, 7.85, 0.30, -1, 0.13),
    ]
):
    delay = delays[j]
    u = np.linspace(-1, 1, 100)
    yy = yend - sag * (1 - u * u) + tilt * u
    pts = np.column_stack((cx + half * u, yy))
    for px, py in pts:
        channel |= ((X - px) ** 2 + (Y - py) ** 2 < 0.22**2) & tree
    # Localized directional Gaussian excitation at alternating arc ends.
    px = cx + side * half
    py = yend + tilt * side
    vx = -side
    vy = -2 * sag / half - side * tilt / half
    norm = np.hypot(vx, vy)
    vx /= norm
    vy /= norm
    xx = X - px
    dy0 = Y - py
    src = np.exp(
        -(((xx * vx + dy0 * vy) / 0.20) ** 2) - ((-xx * vy + dy0 * vx) / 0.20) ** 2
    ) * np.exp(1j * w * 1.7 * (xx * vx + dy0 * vy))
    sources.append((src, delay))
# High-index cores, embedded in DPS, DNG and DNZ claddings.
# The core index is positive; negative phase is not assumed in the core.
S = (w * w + gamma * gamma) * ((region == 3) + 2.0 * (region == 2)) * (~channel)
eps = np.where(channel, 4.0, np.where(region == 1, 2.25, 1.0))
# Add physical ornaments without changing the original guide masks.

flakes = np.zeros_like(tree)
Txx = np.zeros_like(X)
Tyy = Txx.copy()
Txy = Txx.copy()
# Baubles (x, y, radius), gifts (x, width, height, material ID),
# snowflakes (x, y, size, rotation in radians).
bulbs = [
    (cx - 0.52, 8.27, 0.155),
    (cx - 0.90, 6.30, 0.215),
    (cx + 1.42, 6.32, 0.15),
    (cx - 1.96, 4.15, 0.165),
    (cx + 1.17, 4.03, 0.22),
    (cx + 2.10, 4.27, 0.13),
]
gifts = [(cx - 1.31, 1.08, 0.67, 1), (cx, 1.15, 0.82, 3), (cx + 1.31, 1.08, 0.67, 2)]
snow = [
    (2.42, 8.62, 0.65, 0.2),
    (8.52, 9.46, 0.53, 0.45),
    (9.39, 6.32, 0.43, 0.1),
    (1.75, 5.65, 0.36, 0.5),
    (cx, 10.64, 0.74, np.pi / 6),
]
for px, py, r in bulbs:
    mask = ((X - px) ** 2 + (Y - py) ** 2 < r * r) & tree & ~channel
    region[mask] = 4
    eps[mask] = 4.0
    S[mask] = 0
for px, ww, hh, code in gifts:
    mask = (np.abs(X - px) < ww / 2) & (np.abs(Y - 1.76) < hh / 2)
    region[mask] = code
    eps[mask] = 2.25 if code == 1 else 1.0
    S[mask] = (w * w + gamma * gamma) * (1 if code == 3 else 2 if code == 2 else 0)


def branch(start, end, theta, r=0.055):
    """Orient the electric Drude response across this snowflake branch."""
    ux, uy = end - start
    q = np.clip(((X - start[0]) * ux + (Y - start[1]) * uy) / (ux * ux + uy * uy), 0, 1)
    mask = (X - start[0] - q * ux) ** 2 + (Y - start[1] - q * uy) ** 2 < r * r
    region[mask] = 5
    flakes[mask] = True
    eps[mask] = 1
    S[mask] = 0
    px, py = -np.sin(theta), np.cos(theta)
    Txx[mask] = 2 * (w * w + gamma * gamma) * px * px
    Tyy[mask] = 2 * (w * w + gamma * gamma) * py * py
    Txy[mask] = 2 * (w * w + gamma * gamma) * px * py


for fx, fy, size, rotation in snow:
    center = np.array([fx, fy])
    for j in range(6):
        th = j * np.pi / 3 + rotation
        d = np.array([np.cos(th), np.sin(th)])
        branch(center, center + size * d, th)
        for rr in (0.48, 0.74):
            for sign in (-1, 1):
                t = th + sign * np.pi / 3
                start = center + rr * size * d
                branch(start, start + 0.30 * size * np.array([np.cos(t), np.sin(t)]), t)
# Average cell parameters onto the staggered electric field grid.
epsx = 0.5 * (eps[:, 1:] + eps[:, :-1])
epsy = 0.5 * (eps[1:, :] + eps[:-1, :])
Sx = 0.5 * (S[:, 1:] + S[:, :-1])
Sy = 0.5 * (S[1:, :] + S[:-1, :])
# Gradual damping near the boundary reduces reflections.
edge = np.minimum(np.minimum(X, Lx - X), np.minimum(Y, Ly - Y))
sigma = 12 * np.clip(1 - edge / 1.1, 0, 1) ** 3
DH = np.exp(-dt * sigma)
DX = np.sqrt(DH[:, 1:] * DH[:, :-1])
DY = np.sqrt(DH[1:, :] * DH[:-1, :])
a = (1 - gamma * dt / 2) / (1 + gamma * dt / 2)
b = dt / (1 + gamma * dt / 2)
# %% Yee–ADE solver
H = np.zeros_like(X, dtype=np.complex64)
Ex = np.zeros((Nx, Ny + 1), np.complex64)
Ey = np.zeros((Nx + 1, Ny), np.complex64)
ex = Ex[:, 1:-1]
ey = Ey[1:-1, :]
Jx = np.zeros_like(ex)
Jy = np.zeros_like(ey)
K = np.zeros_like(H)
n = 0


def step():
    """Advance Hz, Ex, Ey and the Drude currents by one time step."""
    global n
    t = n * dt
    K[:] = a * K + b * S * H
    H[:] += dt * ((Ex[:, 1:] - Ex[:, :-1] - Ey[1:, :] + Ey[:-1, :]) / h - K)
    for src, delay in sources:
        H[:] += dt * src * np.exp(-0.5 * ((t - delay) / 1.6) ** 2) * np.exp(-1j * w * t)
    H[:] *= DH
    K[:] *= DH
    # Interpolate E to cell centres for the anisotropic response.
    u = 0.5 * (Ex[:, 1:] + Ex[:, :-1])
    v = 0.5 * (Ey[1:, :] + Ey[:-1, :])
    tx = Txx * u + Txy * v
    ty = Txy * u + Tyy * v
    Jx[:] = (a * Jx + b * (Sx * ex + 0.5 * (tx[:, 1:] + tx[:, :-1]))) * DX
    Jy[:] = (a * Jy + b * (Sy * ey + 0.5 * (ty[1:, :] + ty[:-1, :]))) * DY
    ex[:] = (ex + dt * ((H[:, 1:] - H[:, :-1]) / h - Jx) / epsx) * DX
    ey[:] = (ey + dt * (-(H[1:, :] - H[:-1, :]) / h - Jy) / epsy) * DY
    n += 1


# %% Artwork and field rendering
FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
FONTS = {
    "title": "PlayfairDisplay_400Regular.ttf",
    "signature": "Caveat_700Bold.ttf",
    "label": "DejaVuSans.ttf",
}


def font(role, size):
    """Use the preview fonts even when the OS has different defaults."""
    path = FONT_DIR / FONTS[role]
    try:
        return ImageFont.truetype(BytesIO(path.read_bytes()), size)
    except OSError as exc:
        raise SystemExit(
            f"Cannot load {path}. Extract the full repository including assets/fonts."
        ) from exc


def overlay():
    layer = Image.new("RGBA", (2160, 2700))
    draw = ImageDraw.Draw(layer)

    def line(coords, col, width=1):
        draw.line(
            [(round(2 * i), round(2 * j)) for i, j in coords],
            fill=col,
            width=round(2 * width),
            joint="curve",
        )

    def label(x, y, string, col, size, name="label", shadow=False):
        draw.text(
            (2 * x, 2 * y),
            string,
            font=font(name, 2 * size),
            anchor="mm",
            fill=col,
            stroke_width=3 if shadow else 0,
            stroke_fill="#05232aa0",
        )

    gold = "#ffda91"
    label(540, 45, "C H R I S T M A S    E D I T I O N", gold, 19)
    for k in (1, -1):
        line([(540 + k * 207, 45), (540 + k * 305, 45)], "#ecc488aa")
    label(540, 106, "My Maxwell Homework", "#fff2d6", 69, "title")
    label(540, 1275, "Submitted by the lecturer.", gold, 53, "signature")

    def xy(x, y):
        return (540 + (x - cx) * 100, 1320 - y * 100)

    for d in (-1, 1):
        coords = [
            (0, 10.4),
            (2, 7),
            (1.463, 7),
            (3, 4.9),
            (1.872, 4.9),
            (4.1, 2.4),
            (0, 2.4),
        ]
        line([xy(cx + d * i, j) for i, j in coords], "#b4e9cb9a", 1.6)
    for bx, by, r in bulbs:
        i, j = xy(bx, by)
        R = r * 100
        draw.ellipse(
            tuple(round(z * 2) for z in (i - R, j - R, i + R, j + R)),
            outline="#ffe0a6",
            width=3,
        )
        line([(i - 4, j - R - 2), (i + 4, j - R - 2)], gold, 5)
        draw.arc(
            tuple(
                round(z * 2)
                for z in (i - R * 0.71, j - R * 0.71, i + R * 0.71, j + R * 0.71)
            ),
            190,
            242,
            fill="#fff5cb",
            width=4,
        )
    for (px, ww, hh, code), name, col in zip(
        gifts, ["DPS", "DNZ", "DNG"], ["#ff9b96", "#72ffdf", "#8ddcff"]
    ):
        i, j = xy(px, 1.76)
        W = ww * 50
        R = hh * 50
        draw.rounded_rectangle(
            ((i - W) * 2, (j - R) * 2, (i + W) * 2, (j + R) * 2),
            radius=8,
            outline=col,
            width=3,
        )
        line([(i - W, j - R + 12), (i + W, j - R + 12)], gold, 2)
        line([(i - W + 16, j - R), (i - W + 16, j + R)], gold, 3)
        for k in [-1, 1]:
            line(
                [
                    (
                        i - W + 16 + k * 19 * np.sin(q),
                        j - R - 16 * np.sin(q) ** 2 - 5 * np.sin(2 * q),
                    )
                    for q in np.linspace(0, np.pi, 50)
                ],
                gold,
                2,
            )
        label(i + 8, j + 5, name, "#fff9e6", 23, shadow=True)
    for py, name in [(8.8, "n = 1.5"), (6.52, "n ≈ 0"), (4.44, "n ≈ −1")]:
        label(*xy(cx, py), name, "#fff9e6", 27, shadow=True)
    return layer.resize((1080, 1350), Image.Resampling.LANCZOS)


art = overlay()
bg = (6, 17, 29)
base = np.array(
    [bg, (10, 62, 47), (5, 47, 57), (4, 76, 64), (153, 80, 14), (55, 94, 114)], float
)[region]
base[channel] = (9, 28, 37)
color = np.array(
    [
        (31, 60, 86),
        (172, 44, 50),
        (20, 119, 164),
        (6, 151, 101),
        (169, 144, 62),
        (157, 185, 173),
    ],
    float,
)[region]
color[channel] = np.array([bg, (255, 45, 46), (37, 173, 255), (11, 255, 177)])[
    region[channel]
]
top = flakes & (Y > 9.8) & (abs(X - cx) < 1)
base[top] = (198, 141, 56)
color[top] = (155, 148, 121)
scale = np.where(channel, 0.022, np.where(tree, 0.019, 0.016))


def render():
    """Colour the total Hz envelope with a small carrier-relative phase tint."""
    z = H * np.exp(1j * w * (n - 0.5) * dt)
    amp = abs(z)
    v = 1 - np.exp(-amp / scale)
    phase = z.real / (amp + 1e-8)
    light = v * (0.79 + 0.21 * phase)
    light[channel] = v[channel] * (0.74 + 0.26 * phase[channel])
    rgb = base + color * light[..., None]
    bright = light**3 * (channel | flakes | (region == 4))
    rgb += bright[..., None] * np.array([100, 84, 64])
    rgb += gaussian_filter((color + 60) * bright[..., None], (3.2, 3.2, 0)) * 0.75
    # Crop only the artwork. All rows participate in the field update.
    visible = rgb[:, :visible_rows]
    # Fade the empty margin into the title background above the snowflake.
    fade = np.linspace(1.0, 0.0, 12)[None, :, None]
    visible[:, -12:] = bg + (visible[:, -12:] - bg) * fade
    field = Image.fromarray(np.uint8(visible.clip(0, 255).transpose(1, 0, 2)[::-1])).resize(
        (1120, 1200), Image.Resampling.BICUBIC
    )
    frame = Image.new("RGB", (1080, 1350), bg)
    frame.paste(field, (-20, 120))
    frame.paste(art, mask=art)
    return frame


# %% Export
def movie():
    """Stream frames to FFmpeg without storing a stack of images."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("Install FFmpeg for MP4 export or use --still 20.59.")
    command = (
        f"ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1080x1350 -r {fps} "
        "-i - -c:v libx264 -threads 4 -preset veryfast -crf 16 -pix_fmt yuv420p "
        "-movflags +faststart MaxwellHomework.mp4"
    )
    with subprocess.Popen(command.split(), stdin=subprocess.PIPE) as encoder:
        for i in range(12 * fps):
            if i % fps == 0:
                print(f"Rendering second {1+i//fps} of 12", flush=True)
            encoder.stdin.write(render().tobytes())
            for _ in range(steps_per_frame):
                step()
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("FFmpeg failed. Check that it supports libx264.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--still",
        type=float,
        metavar="T",
        help="Save a PNG at simulation time T in carrier periods instead of an MP4.",
    )
    args = parser.parse_args()
    if args.still is None:
        movie()
    else:
        if not np.isfinite(args.still) or args.still < 0:
            parser.error("T must be finite and non-negative")
        for _ in range(round(args.still / dt)):
            step()
        render().save("MaxwellHomework.png")


if __name__ == "__main__":
    main()

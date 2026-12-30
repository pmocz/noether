"""Animate the original and the optimized solver side by side.

    python examples/fused_euler/_animate.py

Each lane carries the running simulation from wall to wall. One crossing is one whole run of 3200
steps, and the times in ``kelvin_helmholtz.json`` set how long it takes: both are sped up by the
same factor, which has the original cross once in the ``LENGTH`` of the video. Draws
``figures/race.mp4`` and a smaller ``race.gif``. Needs ffmpeg.
"""

import json
import pathlib
import subprocess

import _benchmark as bench  # first: it sets the number of XLA host devices
import jax
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).parent
TITLE = "Speed up your code", "in a provably correct way"
FOOT = "github.com/pmocz/noether"
LENGTH = 7  # seconds
WIDTH, HEIGHT, FPS, EVERY = 1080, 1080, 60, 10  # EVERY: steps between snapshots
PAPER, WEAVE, FRAME, LANE = "#fbf8dc", "#f3eebf", "#4a4210", "#f1ebb4"
BOX, TILE, LABEL = (40, 196, 1040, 980), 280, 290  # the frame, a simulation, a label's width
RAMPS = ("#3b1503", "#f47230", "#ffe9dc"), ("#0a2450", "#257de0", "#e3f0ff")  # dark to light
TIMES = "#ff9a63", "#8cc4ff"


def font(size):
    folder = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return ImageFont.truetype(folder / "DejaVuSansMono-Bold.ttf", size)


def snapshots(make, n, steps):
    """The density every ``EVERY`` steps, from the start to the end."""
    run, state = make(EVERY), bench.initial(n)
    out = [np.asarray(state[0])]
    for _ in range(steps // EVERY):
        state = run(state)
        out.append(np.asarray(jax.device_get(state[0])))
    return np.stack(out).transpose(0, 2, 1)[:, ::-1]


def tiles(density, ramp):
    """Pictures of the density, framed."""
    gas = matplotlib.colors.LinearSegmentedColormap.from_list("gas", ramp)
    pixels = gas((density - 0.9) / 1.35, bytes=True)[..., :3]
    out = []
    for p in pixels:
        tile = Image.new("RGB", (TILE, TILE), FRAME)
        inner = Image.fromarray(np.ascontiguousarray(p)).resize((TILE - 8, TILE - 8), Image.LANCZOS)
        tile.paste(inner, (4, 4))
        out.append(np.asarray(tile, np.float32))
    return out


def background(lanes, height):
    page = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(page)
    for k in range(-HEIGHT, WIDTH, 12):
        draw.line([(k, 0), (k + HEIGHT, HEIGHT)], fill=WEAVE, width=3)
    for y, line in zip((62, 134), TITLE):
        draw.text((WIDTH / 2, y), line, font=font(60), fill="#14120a", anchor="mm")
    draw.text((WIDTH / 2, 1030), FOOT, font=font(38), fill="#14120a", anchor="mm")
    left, top, right, bottom = BOX
    draw.rectangle(BOX, fill=LANE, outline=FRAME, width=8)
    for i, (name, seconds) in enumerate(lanes):
        y = top + 8 + i * height
        draw.rectangle([left + 8, y + 3, left + LABEL, y + height - 4], fill=FRAME)
        middle = left + 4 + LABEL / 2, y + height / 2
        draw.text((middle[0], middle[1] - 28), name, font=font(38), fill="#fffbe0", anchor="mm")
        draw.text((middle[0], middle[1] + 32), f"{seconds:.1f} s", font=font(46),
                  fill=TIMES[i], anchor="mm")
    return page


def place(picture, tile, x, y):
    """Put ``tile`` at a position ``x`` between pixels, so that a slow lane glides."""
    whole, part = int(x), x - int(x)
    spot = picture[y : y + TILE, whole : whole + TILE + 1]
    cover = np.zeros((1, TILE + 1, 1), np.float32)
    cover[:, :-1] += 1 - part
    cover[:, 1:] += part
    moved = np.zeros_like(spot, np.float32)
    moved[:, :-1] += (1 - part) * tile
    moved[:, 1:] += part * tile
    spot[:] = np.round(moved + (1 - cover) * spot)


def main():
    measured = json.loads((HERE / "kelvin_helmholtz.json").read_text())
    n, steps = measured["cells"], measured["steps"]
    slow, fast = (measured["runs"][i]["seconds"] for i in (0, 1))
    lanes = [("original", slow), ("optimized", fast)]

    solvers = bench.Solvers(None, None, n)
    densities = (snapshots(make, n, steps) for make in (solvers.transcribed, solvers.fused))
    pictures = [tiles(density, ramp) for density, ramp in zip(densities, RAMPS)]

    left, top, right, bottom = BOX
    height = (bottom - top - 16) // len(lanes)
    page = np.asarray(background(lanes, height))
    start, travel = left + LABEL + 8, right - 16 - TILE - (left + LABEL + 8)
    (HERE / "figures").mkdir(exist_ok=True)
    video = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(HERE / "figures" / "race.mp4")],
        stdin=subprocess.PIPE,
    )
    for frame in range(LENGTH * FPS):
        t = slow * frame / (LENGTH * FPS - 1)  # on the solvers' clock
        picture = page.copy()
        for i, (_, seconds) in enumerate(lanes):
            crossings, part = divmod(t / seconds, 1.0) if t < slow or i else (0, 1.0)
            x = start + travel * (part if crossings % 2 == 0 else 1 - part)
            y = top + 8 + i * height + (height - TILE) // 2
            place(picture, pictures[i][round(part * (len(pictures[i]) - 1))], x, y)
        video.stdin.write(picture.tobytes())
    video.stdin.close()
    if video.wait():
        raise SystemExit("ffmpeg failed")
    # A GIF's frames last whole hundredths of a second: 4 of them is 25 frames a second.
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(HERE / "figures" / "race.mp4"), "-vf",
         "fps=25,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];"
         "[b][p]paletteuse=dither=none:diff_mode=rectangle", str(HERE / "figures" / "race.gif")],
        check=True,
    )


if __name__ == "__main__":
    main()

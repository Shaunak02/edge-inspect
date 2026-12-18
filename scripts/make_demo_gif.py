"""Render the README's demo GIF: a terminal running the real edge_inspect program.

    python scripts/make_demo_gif.py --exe build/release/bin/edge_inspect \
        --out docs/images/demo.gif data/neu_det/images/test/crazing_101.jpg ...

The commands really run; the GIF shows their actual output (stdout), typed and printed like in a
terminal. It contains text only: NEU-DET images must not be published (unclear licence), so the
demo cannot show the photos with boxes. Needs Pillow and a monospace font (Consolas on Windows,
DejaVu Sans Mono on Linux).
"""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 900, 600
MARGIN, LINE_HEIGHT, FONT_SIZE = 18, 21, 15
BACKGROUND, TEXT, PROMPT, DIM = (24, 26, 33), (220, 223, 228), (110, 200, 120), (140, 146, 158)
FONTS = ("consola.ttf", "DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
Line = tuple[str, tuple[int, int, int]]


def load_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in FONTS:
        try:
            return ImageFont.truetype(name, FONT_SIZE)
        except OSError:
            continue
    return ImageFont.load_default(FONT_SIZE)


def render(
    lines: Sequence[Line], font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    visible = lines[-((HEIGHT - 2 * MARGIN) // LINE_HEIGHT) :]  # scroll like a terminal
    for row, (text, colour) in enumerate(visible):
        y = MARGIN + row * LINE_HEIGHT
        if text.startswith("$ "):
            draw.text((MARGIN, y), "$", font=font, fill=PROMPT)
            draw.text((MARGIN + font.getlength("$ "), y), text[2:], font=font, fill=colour)
        else:
            draw.text((MARGIN, y), text, font=font, fill=colour)
    return image


def wrap(command: str, width: int = 84) -> list[str]:
    """Shell-style line continuation for long commands."""
    lines, current = [], "$"
    for word in command.split():
        if len(current) + 1 + len(word) > width - 2:
            lines.append(current + " \\")
            current = "   "
        current += " " + word
    return [*lines, current]


def run(command: Sequence[str]) -> list[str]:
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return result.stdout.rstrip("\n").splitlines()


def build_frames(
    sessions: Sequence[tuple[str, list[str]]],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[list[Image.Image], list[int]]:
    frames: list[Image.Image] = []
    durations: list[int] = []
    shown: list[Line] = []
    for shown_command, output in sessions:
        for typed_line in wrap(shown_command):
            for end in range(2, len(typed_line) + 1, 4):  # typing, four characters per frame
                frames.append(render([*shown, (typed_line[:end], TEXT)], font))
                durations.append(35)
            shown.append((typed_line, TEXT))
        frames.append(render(shown, font))
        durations.append(400)  # "running"
        for out_line in output:
            colour = TEXT if out_line and not out_line.startswith(" ") else DIM
            shown.append((out_line, colour))
            frames.append(render(shown, font))
            durations.append(90)
        shown.append(("", TEXT))
        durations[-1] = 1500
    durations[-1] = 4000  # hold the end before the loop restarts
    return frames, durations


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render the README demo GIF from real program runs.")
    p.add_argument("--exe", type=Path, required=True, help="the built edge_inspect program")
    p.add_argument("--model", default="models/yolo11n.onnx")
    p.add_argument("--backend", default="openvino")
    p.add_argument("--out", type=Path, default=Path("docs/images/demo.gif"))
    p.add_argument("images", nargs="+", help="images to inspect (paths as they should appear)")
    args = p.parse_args(argv)

    exe = str(args.exe)
    detect = ["--no-save", "--backend", args.backend, "--model", args.model, *args.images]
    try:
        sessions = [
            ("edge_inspect --version", run([exe, "--version"])),
            (" ".join(["edge_inspect", *detect]), run([exe, *detect])),
        ]
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    frames, durations = build_frames(sessions, load_font())
    # A small palette keeps the file small; the text uses only a few colours.
    palette = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=16) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    palette[0].save(
        args.out,
        save_all=True,
        append_images=palette[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"{args.out}: {len(frames)} frames, {args.out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

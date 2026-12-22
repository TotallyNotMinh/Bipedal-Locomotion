"""Render slides.html to slides.pdf (one 1920x1080 page per slide) with headless Firefox.

    python docs/presentation/render_pdf.py
Videos appear as their poster frame.
"""
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
n = len(json.loads((HERE / "source" / "deck.json").read_text())["order"])
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "profile").mkdir()
    pages = []
    for i in range(1, n + 1):
        png = tmp / f"{i:02d}.png"
        subprocess.run(["firefox", "--headless", "--no-remote", "--profile", str(tmp / "profile"),
                        "--window-size=1920,1080", "--screenshot", str(png),
                        f"file://{HERE / 'slides.html'}#print{i}"],
                       check=True, timeout=120, capture_output=True)
        pages.append(Image.open(png).convert("RGB").crop((0, 0, 1920, 1080)))
        print("slide", i)
    pages[0].save(HERE / "slides.pdf", save_all=True, append_images=pages[1:], resolution=144)
    (HERE / "png").mkdir(exist_ok=True)
    for i, im in enumerate(pages, 1):
        im.save(HERE / "png" / f"slide{i:02d}.png")
print("wrote", HERE / "slides.pdf")

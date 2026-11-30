"""Crops the left sidebar off the screenshots used in the report (keeps the page content larger) and moves the unused ones to screens/extra."""
from pathlib import Path
from PIL import Image
S = Path(__file__).resolve().parents[1] / "screens"
(S / "extra").mkdir(exist_ok=True)
for n in ("home", "evaluate", "predict", "deploy"):
    p = S / f"{n}.png"
    if p.exists() and not (S / "extra" / f"{n}_full.png").exists():
        im = Image.open(p); im.save(S / "extra" / f"{n}_full.png")
        im.crop((250, 56, im.width, im.height)).save(p)
for n in ("dataset", "explore", "splitcv", "classification"):
    p = S / f"{n}.png"
    if p.exists(): p.replace(S / "extra" / p.name)
print(sorted(x.name for x in S.iterdir()))

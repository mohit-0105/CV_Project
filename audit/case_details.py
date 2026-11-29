"""Render manually selected viewing regions for two keyed SmolVLM-256M gallery cases."""
import argparse
import csv
import json
from pathlib import Path

from .data import CACHE, PROTOCOL_PATH, download_images, make_probes


# Coordinates are fractions of the upright photograph, for human inspection only.
CASES = [
    ("adversarial:1350", (0.00, 0.48, 1.00, 0.98), "Produce display below the shop window"),
    ("random:595", (0.78, 0.18, 1.00, 0.62), "Orange backpack at the right edge"),
]


def main():
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("submission/results/failure_details.png"))
    parser.add_argument("--download", action="store_true", help="Cache the two original COCO photos if needed")
    args = parser.parse_args()
    probes, _, _ = make_probes(json.loads(PROTOCOL_PATH.read_text()), False)
    images = {probe["probe_id"]: probe["image"] for probe in probes}
    if args.download:
        selected = {key for key, _, _ in CASES}
        download_images([probe for probe in probes if probe["probe_id"] in selected])
    with Path("results/gallery_cases.csv").open(newline="", encoding="utf-8") as stream:
        cases = {r["probe_id"]: r for r in csv.DictReader(stream) if r["model"] == "smol256"}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), layout="constrained")
    for axes_row, (key, region, description) in zip(axes, CASES, strict=True):
        case = cases[key]
        with Image.open(CACHE / "images" / images[key]) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        box = tuple(round(value * size) for value, size in zip(region, photo.size * 2, strict=True))
        x0, y0, x1, y1 = box
        scene, detail = axes_row
        scene.imshow(photo)
        scene.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor="#00e7ed", linewidth=2))
        scene.set_title(f"{key} · {case['target']} · label {case['label']}", fontsize=10)
        detail.imshow(photo.crop(box))
        detail.set_title(description, fontsize=10)
        detail.set_xlabel("   ".join(f"{arm} {case[arm]}" for arm in ("W0", "W1", "W2")), fontsize=10)
        for ax in axes_row:
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

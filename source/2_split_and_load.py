# Step 2: decide which photos are for learning and which are for testing.
#
# Every species has 50 photos in train_mini and 10 in val. I make three parts:
#   train       40 per species  the model learns from these
#   validation  10 per species  used during the work: picking the best pass,
#                               comparing versions, choosing the "not sure" cut-off
#   test        10 per species  the official val photos. Used once, at the end,
#                               for the number I report.
#   recent      up to 10 per species  photos taken in 2022 or later
#                               (0_download_recent.py). A second test: does the
#                               model still work on newer photos?
# Why three and not two: every choice I make by looking at the validation
# score leaks a little of those photos into the model. The test photos stay
# clean because no choice is ever made with them.
#
# Run:  python source\2_split_and_load.py
# Saves data\split.csv (file, label, part) and docs\results\split\batch.png

import csv
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import DATA, RESULTS, Photos, loader, read_species, varied

OUT = RESULTS / "split"
OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":  # Windows needs this line before helper processes start
    random.seed(0)  # same split every time the script runs
    rows = []
    for species in read_species():
        folder = species["folder"]

        photos = sorted(file.name for file in (DATA / "train_mini" / folder).glob("*.jpg"))
        random.shuffle(photos)
        for i, name in enumerate(photos):
            part = "validation" if i < 10 else "train"
            rows.append([f"train_mini/{folder}/{name}", species["label"], part])

        for source, part in [("val", "test"), ("recent", "recent")]:
            for file in sorted((DATA / source / folder).glob("*.jpg")):
                rows.append([f"{source}/{folder}/{file.name}", species["label"], part])

    with open(DATA / "split.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "part"])
        writer.writerows(rows)

    # Check: no photo may sit in two parts.
    files = [row[0] for row in rows]
    assert len(files) == len(set(files)), "a photo is in two parts"

    lines = [f"{part}: {len(Photos(part))} photos" for part in ["train", "validation", "test", "recent"]]

    # Load one batch the way the model will get it, and look at it.
    images, labels = next(iter(loader("train", varied, shuffle=True)))
    lines.append(f"one batch: {tuple(images.shape)} = photos, colour channels, height, width")

    names = [s["common_name"] for s in read_species()]
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    for axis, image, label in zip(axes.flat, images, labels):
        # undo the colour shift so the picture looks normal again
        picture = image.permute(1, 2, 0) * 0.226 + 0.449
        axis.imshow(picture.clamp(0, 1))
        axis.set_title(names[label], fontsize=9)
        axis.axis("off")
    plt.suptitle("Training photos after the random crop, flip and colour shift")
    plt.tight_layout()
    plt.savefig(OUT / "batch.png", dpi=110)

    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

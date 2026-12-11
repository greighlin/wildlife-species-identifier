# Step 1: look at the data before training anything.
#
# Three questions:
#   1. How many photos does each species have? (uneven counts would bias the model)
#   2. Is any file broken? (one bad file can stop hours of training)
#   3. What do the photos actually look like?
#
# Run:  python source\1_look_at_data.py
# Saves to docs\results\data: summary.txt, orders.png, samples.png

import random
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
from PIL import Image

from common import DATA, RESULTS, read_species

OUT = RESULTS / "data"
OUT.mkdir(parents=True, exist_ok=True)
species = read_species()
lines = []

# 1 and 2: count the photos and open every one of them.
broken, widths, heights = [], [], []
for folder in ["train_mini", "val", "recent"]:
    counts = Counter()
    for row in species:
        for file in (DATA / folder / row["folder"]).glob("*.jpg"):
            try:
                with Image.open(file) as photo:
                    photo.load()  # really decode it, not just read the header
                    widths.append(photo.width)
                    heights.append(photo.height)
                counts[row["folder"]] += 1
            except Exception as error:
                broken.append(f"{file}: {error}")
    lines.append(f"{folder}: {sum(counts.values())} photos, {len(counts)} species, "
                 f"{min(counts.values())} to {max(counts.values())} photos per species")

lines.append(f"broken files: {len(broken)}")
lines += broken
lines.append(f"photo width: {min(widths)} to {max(widths)} px, height: {min(heights)} to {max(heights)} px")
lines.append(f"pure guessing would be right 1 time in {len(species)} = {1 / len(species):.2%}")

# Which groups of mammals are in the set?
orders = Counter(row["order"] for row in species)
lines.append("species per order: " + ", ".join(f"{name} {n}" for name, n in orders.most_common()))

plt.figure(figsize=(8, 5))
names, numbers = zip(*orders.most_common())
plt.barh(names[::-1], numbers[::-1], color="#134e4a")
plt.xlabel("number of species")
plt.title("Mammal species in the data set, by order")
plt.tight_layout()
plt.savefig(OUT / "orders.png", dpi=150)

# 3: one random training photo from each of 24 random species.
random.seed(0)
figure, axes = plt.subplots(4, 6, figsize=(15, 10))
for axis, row in zip(axes.flat, random.sample(species, 24)):
    file = random.choice(list((DATA / "train_mini" / row["folder"]).glob("*.jpg")))
    axis.imshow(Image.open(file))
    axis.set_title(row["common_name"], fontsize=9)
    axis.axis("off")
plt.tight_layout()
plt.savefig(OUT / "samples.png", dpi=110)

(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

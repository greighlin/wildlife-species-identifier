# Step 7: measure the final model and study its mistakes.
#
# This is the only script that reports a score on the test photos. No
# decision was ever made with them, so the number is honest.
#   top-1: the first guess is right
#   top-5: the right answer is among the five best guesses
# One average can hide a species the model always gets wrong, so I also
# score every species and list the pairs it mixes up most.
#
# Run:  python source\7_measure.py
# Saves to docs\results\measure: summary.txt, per_species.csv,
# confused_pairs.csv, wrong_guesses.png

import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from common import DATA, FINAL_MODEL, RESULTS, Photos, build_model, predict, read_species


def top1_and_top5(chances, labels):
    """How often the first guess is right, and how often the answer is in the best five."""
    five_guesses = chances.topk(5).indices
    top1 = (chances.argmax(1) == labels).float().mean().item()
    top5 = (five_guesses == labels[:, None]).any(1).float().mean().item()
    return top1, top5


if __name__ == "__main__":
    OUT = RESULTS / "measure"
    OUT.mkdir(parents=True, exist_ok=True)
    species = read_species()
    names = [s["common_name"] for s in species]

    model = build_model(len(species), f"{FINAL_MODEL}.pt")
    chances, labels = predict(model, "test")

    first_guess = chances.argmax(1)
    top1, top5 = top1_and_top5(chances, labels)

    # Second test: photos taken in 2022 or later (0_download_recent.py).
    # If the score drops here, the world has drifted away from the training photos.
    recent_chances, recent_labels = predict(model, "recent")
    recent_top1, recent_top5 = top1_and_top5(recent_chances, recent_labels)

    lines = [f"model: {FINAL_MODEL}, test photos: {len(labels)}, species: {len(species)}",
             f"top-1 accuracy: {top1:.1%}",
             f"top-5 accuracy: {top5:.1%}",
             f"pure guessing: {1 / len(species):.2%}",
             f"recent photos ({len(recent_labels)}, taken 2022 or later): "
             f"top-1 {recent_top1:.1%}, top-5 {recent_top5:.1%}"]

    # Score per species (each has 10 test photos).
    right = Counter(labels[first_guess == labels].tolist())
    per_species = sorted(((right[i] / 10, names[i], species[i]["latin_name"]) for i in range(len(species))))
    with open(OUT / "per_species.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["accuracy", "common_name", "latin_name"])
        writer.writerows(per_species)
    lines.append("worst 5 species: " + ", ".join(f"{name} {score:.0%}" for score, name, _ in per_species[:5]))
    lines.append(f"species with every test photo right: {sum(score == 1 for score, _, _ in per_species)}")
    lines.append(f"species with no test photo right: {sum(score == 0 for score, _, _ in per_species)}")

    # Which species gets mistaken for which?
    pairs = Counter((names[t], names[g]) for t, g in zip(labels.tolist(), first_guess.tolist()) if t != g)
    with open(OUT / "confused_pairs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["real_species", "model_said", "times"])
        writer.writerows((real, said, n) for (real, said), n in pairs.most_common(50))
    lines.append("most confused: " + "; ".join(f"{real} called {said} x{n}" for (real, said), n in pairs.most_common(5)))

    # The 12 mistakes the model was most sure about.
    wrong = (first_guess != labels).nonzero().flatten()
    confidence = chances.max(1).values
    surest = wrong[confidence[wrong].argsort(descending=True)][:12]
    rows = Photos("test").rows
    figure, axes = plt.subplots(3, 4, figsize=(14, 11))
    for axis, i in zip(axes.flat, surest.tolist()):
        axis.imshow(Image.open(DATA / rows[i]["file"]))
        axis.set_title(f"said {names[first_guess[i]]} ({confidence[i]:.0%})\nreally {names[labels[i]]}", fontsize=9)
        axis.axis("off")
    plt.suptitle("Wrong answers the model was most sure about")
    plt.tight_layout()
    plt.savefig(OUT / "wrong_guesses.png", dpi=110)

    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

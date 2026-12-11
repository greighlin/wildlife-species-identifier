# Step 8: let the model say "not sure".
#
# The model's confidence is the chance it gives its first guess. If that is
# below a cut-off, the demo says "not sure" instead of naming a species.
# A higher cut-off means fewer answers, but the answers given are right more
# often. I pick the cut-off on the validation photos: the lowest one where
# the answers it still gives are right at least 80% of the time. Then I check
# on the test photos that the same cut-off holds up.
#
# Run:  python source\8_not_sure.py
# Saves models\cutoff.txt and docs\results\unsure: tradeoff.png, summary.txt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FINAL_MODEL, MODELS, RESULTS, build_model, predict, read_species

TARGET = 0.80  # when the model does answer, how often it should be right


def answered_and_accuracy(chances, labels, cutoff):
    """Share of photos the model answers at this cut-off, and how often those answers are right."""
    confidence, guess = chances.max(1)
    answers = confidence >= cutoff
    if answers.sum() == 0:
        return 0.0, 1.0
    return answers.float().mean().item(), (guess[answers] == labels[answers]).float().mean().item()


if __name__ == "__main__":
    OUT = RESULTS / "unsure"
    OUT.mkdir(parents=True, exist_ok=True)
    model = build_model(len(read_species()), f"{FINAL_MODEL}.pt")

    chances, labels = predict(model, "validation")
    cutoffs = [i / 100 for i in range(100)]
    results = [answered_and_accuracy(chances, labels, c) for c in cutoffs]

    # The lowest cut-off that reaches the target.
    cutoff = next(c for c, (_, accuracy) in zip(cutoffs, results) if accuracy >= TARGET)
    (MODELS / "cutoff.txt").write_text(str(cutoff))

    lines = []
    for part in ["validation", "test"]:
        if part == "test":
            chances, labels = predict(model, "test")
        answered, accuracy = answered_and_accuracy(chances, labels, cutoff)
        _, plain_accuracy = answered_and_accuracy(chances, labels, 0)
        lines.append(f"{part}: cut-off {cutoff:.2f} -> answers {answered:.1%} of photos, "
                     f"right {accuracy:.1%} of the time when it answers "
                     f"(without a cut-off: {plain_accuracy:.1%})")

    plt.figure(figsize=(7, 4.5))
    plt.plot(cutoffs, [a for a, _ in results], label="share of photos it answers", color="#9aa0a6")
    plt.plot(cutoffs, [acc for _, acc in results], label="accuracy when it answers", color="#134e4a")
    plt.axvline(cutoff, linestyle=":", color="black")
    plt.xlabel("confidence cut-off")
    plt.title(f"Chosen cut-off {cutoff:.2f} (validation photos)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "tradeoff.png", dpi=130)

    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

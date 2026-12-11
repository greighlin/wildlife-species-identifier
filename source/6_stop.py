# Step 6: stop at the right time.
#
# train() in common.py tests the model on the validation photos after every
# pass and only saves the weights when that score improves. This script
# trains nothing. It reads the tables that steps 3, 4 and 5 wrote and draws
# the curves, so I can see:
#   - which pass was kept for each version
#   - memorising: the training score keeps climbing while the validation
#     score stops (the gap between the two lines)
#
# Run:  python source\6_stop.py
# Saves docs\results\stop\curves.png and summary.txt

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS

OUT = RESULTS / "stop"
OUT.mkdir(parents=True, exist_ok=True)

versions = {"baseline": "3. Last layer only", "finetune": "4. Fine-tuned", "augment": "5. Fine-tuned, varied photos"}
lines = []
figure, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)

for axis, (name, title) in zip(axes, versions.items()):
    with open(RESULTS / name / "history.csv") as f:
        history = list(csv.DictReader(f))
    passes = [int(row["pass"]) for row in history]
    train = [float(row["train_accuracy"]) for row in history]
    validation = [float(row["validation_accuracy"]) for row in history]
    best = max(range(len(history)), key=lambda i: validation[i])  # the pass that was kept

    axis.plot(passes, train, label="training photos", color="#9aa0a6")
    axis.plot(passes, validation, label="validation photos", color="#134e4a")
    axis.axvline(passes[best], linestyle=":", color="black")
    axis.set_title(f"{title}\nkept pass {passes[best]}: {validation[best]:.1%}")
    axis.set_xlabel("pass through the training photos")
    axis.legend(loc="lower right")

    lines.append(f"{name}: kept pass {passes[best]} of {len(passes)}, "
                 f"validation {validation[best]:.1%}, training at that pass {train[best]:.1%}, "
                 f"gap {train[best] - validation[best]:.1%}, last pass validation {validation[-1]:.1%}")

axes[0].set_ylabel("accuracy")
plt.tight_layout()
plt.savefig(OUT / "curves.png", dpi=130)

(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

# Step 3: the first model (the baseline).
#
# Take the pretrained model, freeze everything it already knows, and train
# only the new last layer. This is quick, it proves the whole pipeline works,
# and it gives the score that every later version has to beat.
#
# Run:  python source\3_first_model.py
# Saves models\baseline.pt and docs\results\baseline\history.csv

from common import build_model, read_species, train

if __name__ == "__main__":
    model = build_model(len(read_species()))

    # Freeze every weight, then unfreeze the new last layer ("fc").
    for weight in model.parameters():
        weight.requires_grad = False
    for weight in model.fc.parameters():
        weight.requires_grad = True

    train(model, "baseline", passes=10, learning_rate=0.001)

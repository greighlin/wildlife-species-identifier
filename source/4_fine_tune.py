# Step 4: fine-tune the whole model.
#
# Start from the baseline and unlock every layer. The early layers know
# general things (edges, fur, eyes); now they can adjust to mammal details.
# The learning rate is 10 times smaller than in step 3, so the model changes
# what it already knows gently and does not wreck it.
#
# Run:  python source\4_fine_tune.py
# Saves models\finetune.pt and docs\results\finetune\history.csv

from common import build_model, read_species, train

if __name__ == "__main__":
    model = build_model(len(read_species()), "baseline.pt")
    # Nothing is frozen here: a freshly built model trains every layer.
    train(model, "finetune", passes=20, learning_rate=0.0001)

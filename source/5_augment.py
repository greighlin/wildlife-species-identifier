# Step 5: vary the training photos.
#
# Exactly the same as step 4 with one change: each training photo gets a new
# random crop, flip and colour shift every time it is shown. With only 40
# photos per species the model in step 4 can memorise them. Here it never
# sees the same picture twice, so it has to learn what the animal looks like.
# One change at a time, so any difference in score is caused by this change.
#
# Run:  python source\5_augment.py
# Saves models\augment.pt and docs\results\augment\history.csv

from common import build_model, read_species, train, varied

if __name__ == "__main__":
    model = build_model(len(read_species()), "baseline.pt")
    train(model, "augment", passes=20, learning_rate=0.0001, train_transform=varied)

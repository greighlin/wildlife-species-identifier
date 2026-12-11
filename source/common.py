# The pieces that more than one step needs: where things live, how a photo is
# prepared, how the model is built, and the training loop.
#
# The training loop started life as train_model() in the official PyTorch
# transfer learning tutorial
# (https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html,
# BSD licence, copy in docs\pytorch-tutorial-licence.txt). I changed it to train on my mammal photos, to write a results
# table after every pass, and to keep the best weights in the models folder.

import csv
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "docs" / "results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 64            # photos the model looks at before each correction
FINAL_MODEL = "augment"  # the version that steps 7, 8 and 9 use


# ---------------------------------------------------------------- species

def read_species():
    """One row per mammal, in label order. Row 0 is the species with label 0."""
    with open(DATA / "species.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------- photos

# The pretrained model was trained on photos whose colours were shifted and
# scaled with these exact numbers, so my photos must be treated the same way.
normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Plain: every photo is always cut the same way. Used for all testing.
plain = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    normalize,
])

# Varied: a different random crop, flip and colour shift every time the model
# sees the photo. Used for training in step 5.
varied = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    normalize,
])


class Photos(Dataset):
    """The photos of one part of the split: "train", "validation" or "test"."""

    def __init__(self, part, transform=plain):
        with open(DATA / "split.csv", encoding="utf-8") as f:
            self.rows = [row for row in csv.DictReader(f) if row["part"] == part]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        photo = Image.open(DATA / row["file"]).convert("RGB")
        return self.transform(photo), int(row["label"])


def loader(part, transform=plain, shuffle=False):
    """Hands the photos to the model in batches, read by 8 helper processes."""
    return DataLoader(Photos(part, transform), batch_size=BATCH, shuffle=shuffle,
                      num_workers=8, persistent_workers=True, pin_memory=True)


# ------------------------------------------------------------------ model

def build_model(number_of_species, weights_file=None):
    """ResNet-50 that already knows everyday pictures, with a new last layer.

    The old last layer names 1,000 everyday objects. The new one has one
    output per mammal species. If weights_file is given, my own trained
    weights are loaded on top.
    """
    model = models.resnet50(weights="IMAGENET1K_V2")
    model.fc = nn.Linear(model.fc.in_features, number_of_species)
    if weights_file:
        model.load_state_dict(torch.load(MODELS / weights_file, weights_only=True))
    return model.to(DEVICE)


# --------------------------------------------------------------- training

def one_pass(model, photos, optimizer=None):
    """Show every photo to the model once. Returns (average loss, accuracy).

    With an optimizer the model learns from its mistakes (training).
    Without one it is only being tested.
    """
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0

    for images, labels in photos:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        with torch.set_grad_enabled(training):
            scores = model(images)                 # one score per species
            loss = loss_function(scores, labels)   # how wrong the scores are
        if training:
            optimizer.zero_grad()
            loss.backward()                        # work out who is to blame
            optimizer.step()                       # nudge the weights
        total_loss += loss.item() * len(labels)
        correct += (scores.argmax(1) == labels).sum().item()
        seen += len(labels)

    return total_loss / seen, correct / seen


def train(model, name, passes, learning_rate, train_transform=plain):
    """Train the model, test it on the validation photos after every pass,
    and keep the weights from the pass that scored best on them.

    Saves models\\<name>.pt and docs\\results\\<name>\\history.csv.
    """
    train_photos = loader("train", train_transform, shuffle=True)
    validation_photos = loader("validation")

    # Only the weights that are not frozen get trained.
    unfrozen = [w for w in model.parameters() if w.requires_grad]
    optimizer = torch.optim.AdamW(unfrozen, lr=learning_rate)
    # The step size shrinks smoothly to zero by the last pass.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, passes)

    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    best_accuracy = 0.0

    with open(folder / "history.csv", "w", newline="") as f:
        history = csv.writer(f)
        history.writerow(["pass", "train_loss", "train_accuracy",
                          "validation_loss", "validation_accuracy", "kept"])
        for n in range(1, passes + 1):
            train_loss, train_accuracy = one_pass(model, train_photos, optimizer)
            validation_loss, validation_accuracy = one_pass(model, validation_photos)
            schedule.step()

            kept = validation_accuracy > best_accuracy
            if kept:
                best_accuracy = validation_accuracy
                torch.save(model.state_dict(), MODELS / f"{name}.pt")

            history.writerow([n, f"{train_loss:.4f}", f"{train_accuracy:.4f}",
                              f"{validation_loss:.4f}", f"{validation_accuracy:.4f}", int(kept)])
            f.flush()
            print(f"pass {n:2}/{passes}  train {train_accuracy:.1%}  "
                  f"validation {validation_accuracy:.1%}{'  <- best so far, saved' if kept else ''}",
                  flush=True)

    print(f"{name}: best validation accuracy {best_accuracy:.1%}, saved to models\\{name}.pt")
    return best_accuracy


# ---------------------------------------------------------------- testing

def predict(model, part):
    """Run the model over one part of the split.

    Returns (chances, labels). chances has one row per photo and one column
    per species; each row adds up to 1. labels holds the right answers.
    """
    model.eval()
    all_chances, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader(part):
            scores = model(images.to(DEVICE))
            all_chances.append(scores.softmax(1).cpu())   # scores -> chances
            all_labels.append(labels)
    return torch.cat(all_chances), torch.cat(all_labels)

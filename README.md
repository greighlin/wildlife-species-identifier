# Wildlife Species Identifier

Show it a photo of a wild mammal. It names the species, lists its five best guesses with a percent for each, and says "not sure" when its confidence is low.

It is a pretrained ResNet-50 fine-tuned on 246 mammal species from iNaturalist 2021.

Capstone project, Machine Learning and AI Bootcamp, University of Arizona. Greighlin Vasconcellos.

## Use it

You need Python 3.12 and, for training, an NVIDIA graphics card.

**1. Install** (once)

```
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**2. Build everything** (once: downloads the photos, trains, measures)

```
python source/run_all.py
```

The download is the slow part: a few hours on a home line.

**3. Open the demo**

```
python source/9_demo.py
```

A page opens in the browser. Drop a photo in.

## The steps

`run_all.py` runs these in order. Each one also runs alone, and each has a note at the top saying what it does and why.

| File in `source` | What it does | Results in |
|---|---|---|
| `0_download.py` | Gets the mammal photos | `data` |
| `1_look_at_data.py` | Counts photos, finds broken files, draws samples | `docs/results/data` |
| `2_split_and_load.py` | Splits photos into train, validation and test | `docs/results/split` |
| `3_first_model.py` | Baseline: trains only the new last layer | `docs/results/baseline` |
| `4_fine_tune.py` | Trains the whole model gently | `docs/results/finetune` |
| `5_augment.py` | Same, with randomly cropped, flipped and recoloured photos | `docs/results/augment` |
| `6_stop.py` | Charts training against validation, marks the pass that was kept | `docs/results/stop` |
| `7_measure.py` | Final score on the test photos, and the worst mistakes | `docs/results/measure` |
| `8_not_sure.py` | Picks the confidence cut-off for "not sure" | `docs/results/unsure` |
| `9_demo.py` | The demo page | |

`common.py` holds what several steps share: folder paths, photo preparation, the model, the training loop.

## Results

Training is running. Scores and charts are added here when it ends.

## The data

[iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021), mammals only: 246 species, 50 training photos and 10 test photos each. Non-commercial research and education use. The photos are not stored here; step 0 downloads them.

I chose it because the photos are taken by ordinary people outdoors (the kind someone would upload), the labels are checked at species level, every species has the same number of photos, and it comes with its own test set.

Others I looked at:

| Data set | Why not |
|---|---|
| [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) | Only 10 animals, mostly pets and farm animals. Too easy. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | Cat and dog breeds, not wildlife. |
| [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) | Its photos come from ImageNet, which the pretrained model already saw. |
| [Animals with Attributes 2](https://cvml.ista.ac.at/AwA2/) | Broad classes ("bat", "antelope"), not species. |
| [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) | Camera-trap frames: mostly empty or dark, very uneven, huge. |

## Credit

The training loop started from the official PyTorch [transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) by Sasank Chilamkurthy (BSD licence, copy in `docs/pytorch-tutorial-licence.txt`).

# Wildlife Species Identifier

Show it a photo of a wild mammal. It names the species, lists its five best guesses with a percent for each, and says "not sure" when its confidence is low.

Capstone project, Machine Learning and AI Bootcamp, University of Arizona. Greighlin Vasconcellos.

## How it works

I did not teach a model to see from nothing. I started with ResNet-50, a model that has already looked at over a million everyday pictures and knows edges, fur, eyes and shapes. Its last layer names everyday objects, so I swapped that layer for a new one with 246 answers, one for each mammal species.

Then I trained it on mammal photos from iNaturalist, in two rounds. First only the new last layer, which is quick and gives a first score to beat. Then the whole model, gently, so it adapts to mammals without forgetting what it already knows. While it trains, each photo is randomly cropped, flipped and recoloured, so the model has to learn what the animal looks like and cannot just memorise the pictures.

The score comes from photos the model never saw during training, so it is an honest one. When you give the demo a photo, the model gives every species a chance from 0 to 100%. The page shows the top five, and if the best one is below a set confidence level it says "not sure" instead of guessing.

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
| `0_download.py` | Gets the mammal photos from the iNaturalist 2021 archive | `data` |
| `0_download_recent.py` | Gets newer photos (2022 or later) from the iNaturalist API | `data` |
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

The data is collected. The model steps (3 to 9) are written and get trained and scored in the next stage of the capstone.

## The data

More than 16,800 photos of 246 wild mammal species, from two sources:

| Source | How I collect it | Photos | Used for |
|---|---|---|---|
| [iNaturalist 2021 competition archive](https://github.com/visipedia/inat_comp/tree/master/2021) | `0_download.py` reads the two archives (53 GB) as a stream from iNaturalist's public storage and keeps only the mammal folders | 12,300 training (50 per species) and 2,460 test (10 per species) | Training, validation, test |
| [iNaturalist API](https://api.inaturalist.org/v1/docs/) (the live site) | `0_download_recent.py` asks for up to 10 confirmed, wild, reusable-licence photos per species, taken in 2022 or later | Over 2,000 | A second test on photos newer than anything in the archive |

The photos themselves are not stored in this repository: they are a few GB, and they belong to their photographers. The two download scripts fetch them again from the original sources. What is stored here, in `data`:

- `species.csv`: the 246 species (label, Latin name, everyday name, order).
- `recent.csv`: every photo from the API, with a link to the sighting, the photographer and the licence.

The archive is for non-commercial research and education use.

### Why iNaturalist

I chose it because the photos are taken by ordinary people outdoors (the kind someone would upload), the labels are checked at species level, every species has the same number of photos, and it comes with its own test set.

### Other data sets I explored

| Data set | Why not |
|---|---|
| [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) | Only 10 animals, mostly pets and farm animals. Too easy. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | Cat and dog breeds, not wildlife. |
| [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) | Its photos come from ImageNet, which the pretrained model already saw. |
| [Animals with Attributes 2](https://cvml.ista.ac.at/AwA2/) | Broad classes ("bat", "antelope"), not species. |
| [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) | Camera-trap frames: mostly empty or dark, very uneven, huge. |

## Credit

The training loop started from the official PyTorch [transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) by Sasank Chilamkurthy (BSD licence, copy in `docs/pytorch-tutorial-licence.txt`).

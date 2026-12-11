# Wildlife Species Identifier

Show it a photo of a wild mammal. It names the species, lists its five best guesses with a percent for each, and says "not sure" when its confidence is low.

Capstone project, Machine Learning and AI Bootcamp, University of Arizona. Greighlin Vasconcellos.

## Where the code started

The starting point is the official PyTorch [Transfer Learning for Computer Vision](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) tutorial by Sasank Chilamkurthy (BSD licence, copy in `docs\pytorch-tutorial-licence.txt`). Its training loop became `train()` in `source\common.py`. Everything else is new.

| The tutorial | This project |
|---|---|
| 2 classes (ants, bees), 245 photos | 246 mammal species, 14,760 photos from iNaturalist 2021 |
| ResNet-18 | ResNet-50 |
| One long script | One short script per step, each runs alone and saves its own results |
| Train and validation only | Train, validation and a test set that is used once |
| Best weights kept in a temp folder | Best weights and a results table saved for every version |
| Top-1 accuracy | Top-1, top-5, score per species, most confused pairs |
| Shows a few predictions | A "not sure" cut-off and a demo web page |

## The idea in five lines

1. A model that was already trained on 1.2 million everyday pictures knows edges, fur, eyes and shapes.
2. Its last layer names 1,000 everyday objects. I swap it for a new layer with 246 outputs, one per mammal.
3. I train only that new layer first (fast, gives a score to beat).
4. Then I unlock the whole model and train it gently, so it adapts to mammals without forgetting what it knows.
5. I judge it only on photos it never saw.

## What is in this folder

```
README.md           this page
requirements.txt    the five libraries the code needs
source\             all the code: ten numbered steps and common.py
docs\results\       the tables and charts each step saved
data\               the photos (not on GitHub, step 0 downloads them)
models\             the trained weights (not on GitHub, steps 3 to 5 make them)
```

There is no other code. Every file in `source` is used.

## Run it yourself

You need Python 3.12, about 3 GB of free disk and, for training, an NVIDIA graphics card. (Without one it still runs, only much slower.)

```
git clone https://github.com/greighlin/wildlife-species-identifier
cd wildlife-species-identifier
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python source\0_download.py
```

Then run steps 1 to 9 in order (table below). On Mac or Linux type `/` where this page has `\`.

Step 0 is the slow one. It reads 53 GB from the internet to pick out 14,760 mammal photos, so it takes hours on a home line. Nothing but the mammal photos is saved.

## The steps

Run them in order from the project folder. Each one is a short file in `source`.

| Run | What it does | What it saves |
|---|---|---|
| `python source\0_download.py` | Streams the iNaturalist archives and keeps only the mammal folders | `data\train_mini`, `data\val`, `data\species.csv` |
| `python source\1_look_at_data.py` | Counts photos per species, opens every file to find broken ones, draws samples | `docs\results\data` |
| `python source\2_split_and_load.py` | Puts every photo in train (40 per species), validation (10) or test (10) | `data\split.csv`, `docs\results\split` |
| `python source\3_first_model.py` | Baseline: frozen pretrained model, train only the new last layer | `models\baseline.pt`, `docs\results\baseline` |
| `python source\4_fine_tune.py` | Unlock every layer, learning rate 10 times smaller | `models\finetune.pt`, `docs\results\finetune` |
| `python source\5_augment.py` | Same as step 4, but each training photo is randomly cropped, flipped and recoloured | `models\augment.pt`, `docs\results\augment` |
| `python source\6_stop.py` | Draws training against validation accuracy and marks the pass that was kept | `docs\results\stop` |
| `python source\7_measure.py` | The honest score on the test photos, per-species scores, confused pairs, worst mistakes | `docs\results\measure` |
| `python source\8_not_sure.py` | Picks the confidence cut-off below which the model says "not sure" | `models\cutoff.txt`, `docs\results\unsure` |
| `python source\9_demo.py` | Opens the web page: photo in, five guesses out | nothing |

`source\common.py` holds the pieces several steps share: folder paths, how a photo is prepared, how the model is built, the training loop and the prediction loop.

## How a photo becomes an answer

```
photo
  -> resize to 256, cut the middle 224 x 224          (common.py: plain)
  -> turn into numbers, shift colours like ImageNet    (common.py: normalize)
  -> ResNet-50: 49 layers turn it into 2,048 numbers   (the part that "sees")
  -> last layer: 2,048 numbers -> 246 scores           (the part I replaced)
  -> softmax: 246 scores -> 246 chances that add to 1
  -> best chance below the cut-off? say "not sure"     (8_not_sure.py)
  -> show the five highest                             (9_demo.py)
```

## How the model learns (one training step)

All of this is `one_pass()` in `source\common.py`.

1. Take 64 photos and their right answers.
2. The model gives 246 scores for each photo.
3. The loss function (cross-entropy) turns "how wrong were the scores" into one number.
4. `loss.backward()` works out, for every weight, which way to nudge it to make that number smaller.
5. `optimizer.step()` nudges them. The learning rate is the size of the nudge.

One pass (an epoch) is every training photo shown once. After each pass the model is tested on the validation photos, and the weights are saved only if that score went up.

## Why three sets of photos

- **Train**: the model learns from these.
- **Validation**: I use these to make choices (which pass to keep, which version is better, the "not sure" cut-off). Every choice leaks a little of them into the result.
- **Test**: no choice is ever made with these, so the final number is honest.

## Words

- **Pretrained**: already trained by someone else on a huge general set of pictures.
- **Transfer learning**: reusing what a pretrained model knows for a new task.
- **Freeze**: stop a layer's weights from changing during training.
- **Fine-tune**: carefully train a pretrained model further on new data.
- **Baseline**: the first simple result that everything later is compared with.
- **Augmentation**: random changes to training photos so the model cannot memorise them.
- **Overfitting**: the training score keeps rising while the validation score stops. The model is memorising.
- **Top-5**: the right answer is among the five best guesses.

## Results

Training is running. The scores, charts and worst mistakes are added here and in `docs\results` when it ends.

## The data

[iNaturalist 2021 competition data set](https://github.com/visipedia/inat_comp/tree/master/2021) (Van Horn et al.), mammals only: 246 species, 50 training photos and 10 held-out photos for each. It is for non-commercial research and education use. The photos are not in this repository. `source\0_download.py` fetches them, and they are never edited by hand.

### Why this one

- **The photos match the job.** They were taken by ordinary people outdoors with phones and cameras. That is the kind of photo someone will upload to the demo.
- **The labels are at species level and checked.** Each photo's species was agreed on by more than one person on iNaturalist.
- **It is balanced.** Every species has exactly 50 training photos, so the model is not pushed toward common animals and plain accuracy is a fair score.
- **It comes with an official held-out set.** I did not have to invent my own test.
- **It is hard enough to learn from.** 246 species, many of them lookalikes (several squirrels, several deer). The gap between the baseline and the fine-tuned model is easy to see.

Its weak points: only 50 photos per species, more photos from North America and Europe than from elsewhere, and no commercial use.

### Other data sets I looked at

| Data set | What it is | Why I did not use it |
|---|---|---|
| [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) | About 26,000 web photos, 10 animals (dog, cat, horse, cow...) | Too easy and mostly farm animals and pets. "Dog" is not a species-level answer. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | About 7,400 photos, 37 cat and dog breeds | Pets, not wildlife. |
| [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) | 20,580 photos, 120 dog breeds | The photos come from ImageNet, which my pretrained model already saw. The test would not be honest. |
| [Animals with Attributes 2](https://cvml.ista.ac.at/AwA2/) | 37,322 photos, 50 animal classes | Classes are broad ("bat", "antelope"), not species. |
| [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) and other camera-trap sets | Millions of automatic camera photos | Most frames are empty, dark or blurred, a few species make up most of the photos, and the download is huge. Camera-trap frames also look nothing like a photo a person uploads. |
| iNaturalist 2017 and 2018 | Earlier versions of the same competition | Very uneven: some species have thousands of photos, others a handful. The 2021 "mini" set fixed that. |

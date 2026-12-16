# Wildlife Species Identifier

Capstone project, Machine Learning and AI Bootcamp, University of Arizona. Greighlin Vasconcellos.

## How it works

You give it a photo of a wild mammal and it names the species, shows its five best guesses with a percent for each, and says "not sure" when its confidence is low. I did not teach a model to see from nothing. I start with ResNet-50, a model that has already learned from over a million everyday pictures, and swap its last layer for a new one with 246 answers, one per mammal species. I train that new layer first, then the whole model gently, while randomly cropping, flipping and recolouring the photos so it cannot just memorise them. The score comes only from photos it never saw in training.

## What it uses

Python, PyTorch and torchvision for the model, Gradio for the demo page, matplotlib for the charts, and an NVIDIA graphics card for training. The photos come from iNaturalist. All the code is in `source`: numbered scripts, one job each, with a note at the top of each saying what it does and why. `python source/run_all.py` runs them in order (download, check, split, train, measure) and `python source/9_demo.py` opens the demo. The libraries are listed in `requirements.txt`.

## The data, and the data I did not use

17,085 photos of 246 mammal species from iNaturalist, collected two ways. `0_download.py` streams the [iNaturalist 2021 competition archive](https://github.com/visipedia/inat_comp/tree/master/2021) and keeps only the mammals: 12,300 training photos and 2,460 test photos. `0_download_recent.py` asks the [iNaturalist API](https://api.inaturalist.org/v1/docs/) for 2,325 newer photos of 233 of those species, taken in 2022 or later, as a second test. No file was broken. The photos are not stored here because they are large and belong to their photographers; the scripts fetch them from the source. The lists are in `data` (`species.csv`, `recent.csv`, and `split.csv`, which says which part every photo belongs to), and the counts and sample pictures from `1_look_at_data.py` are in `docs/results/data`.

I chose iNaturalist because the photos are taken by ordinary people outdoors (the kind someone would upload), the species labels are checked by other people, every species has the same number of photos, and it comes with its own test set.

| Other data set | Why not |
|---|---|
| [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) | Only 10 animals, mostly pets and farm animals. Too easy. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | Cat and dog breeds, not wildlife. |
| [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/) | Its photos come from ImageNet, which the pretrained model already saw. |
| [Animals with Attributes 2](https://cvml.ista.ac.at/AwA2/) | Broad classes ("bat", "antelope"), not species. |
| [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) | Camera-trap frames: mostly empty or dark, very uneven, huge. |

The training loop started from the PyTorch [transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) (BSD licence, copy in `docs/pytorch-tutorial-licence.txt`).

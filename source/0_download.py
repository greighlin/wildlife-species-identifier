# Step 0: get the mammal photos.
#
# The iNaturalist 2021 archives hold 10,000 species (birds, plants, insects...).
# I only want the 246 mammals. Each species sits in its own folder, and the
# folder name contains the animal's class, for example:
#   04567_Animalia_Chordata_Mammalia_Carnivora_Canidae_Canis_latrans
# So I read the archive as a stream straight from the internet and save only
# the files whose folder name contains "_Mammalia_". The 45 GB archive never
# touches my disk.
#
# Run:  python source\0_download.py

import csv
import json
import tarfile
import urllib.request

from common import DATA

SITE = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/"

# archive name, folder it unpacks to, how many mammal photos it holds
# (246 species x 10 held-out photos, 246 species x 50 training photos)
ARCHIVES = [
    ("val.tar.gz", "val", 246 * 10),
    ("train_mini.tar.gz", "train_mini", 246 * 50),
]

for archive, folder, expected in ARCHIVES:
    already = sum(1 for _ in (DATA / folder).glob("*/*.jpg"))
    if already == expected:
        print(f"{folder}: already have all {expected} photos, skipping")
        continue

    print(f"{folder}: reading {archive} ...")
    saved = 0
    with urllib.request.urlopen(SITE + archive) as response:
        # "r|gz" = read a gzip stream front to back, without seeking
        with tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                if member.isfile() and "_Mammalia_" in member.name:
                    tar.extract(member, DATA, filter="data")
                    saved += 1
                    if saved % 500 == 0:
                        print(f"  {saved} / {expected} photos", flush=True)
                    if saved == expected:
                        break  # got every mammal, no need to read the rest

    print(f"{folder}: saved {saved} photos")
    assert saved == expected, f"expected {expected} photos, got {saved}"


# The folder names only carry the Latin name ("Canis latrans"). The small
# label file that comes with the data set also has the everyday name
# ("Coyote"). I save one row per mammal into data\species.csv. The row number
# becomes the species' label: the number the model learns to predict.
print("species names: reading val.json.tar.gz ...")
with urllib.request.urlopen(SITE + "val.json.tar.gz") as response:
    with tarfile.open(fileobj=response, mode="r|gz") as tar:
        for member in tar:
            if member.name.endswith(".json"):
                categories = json.load(tar.extractfile(member))["categories"]

mammals = sorted((c for c in categories if c["class"] == "Mammalia"), key=lambda c: c["image_dir_name"])
with open(DATA / "species.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["label", "folder", "latin_name", "common_name", "order"])
    for label, c in enumerate(mammals):
        writer.writerow([label, c["image_dir_name"], c["name"], c["common_name"], c["order"]])
print(f"species names: saved {len(mammals)} rows to data\\species.csv")
assert len(mammals) == 246

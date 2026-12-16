# Step 0, second source: recent photos from the live iNaturalist site.
#
# The 2021 archive is a frozen snapshot. Here I ask iNaturalist's public API
# for 10 newer photos of every species, observed in 2022 or later, so none of
# them can be in the archive. The model never trains on these. Step 7 uses
# them as a second test: does it still work on photos taken years later?
#
# What I ask the API for: "research grade" sightings (other people confirmed
# the species), wild animals only, and a licence that allows reuse.
#
# Run:  python source\0_download_recent.py   (after 0_download.py)
# Saves data\recent\<species folder>\<photo id>.jpg and data\recent.csv

import csv
import json
import time
import urllib.parse
import urllib.request

from common import DATA, read_species

API = "https://api.inaturalist.org/v1/"
MAMMALS = 40151  # iNaturalist's number for the class Mammalia
PER_SPECIES = 10


def ask(path, **params):
    """One question to the API. Waits a second first: iNaturalist asks for at most 60 a minute."""
    time.sleep(1)
    request = urllib.request.Request(API + path + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": "wildlife-species-identifier (student project)"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)


rows = []
listed = set()
for species in read_species():
    # The archive gives the Latin name. The API wants its own number for the
    # species, so I search the mammals for a species with exactly that name.
    # A few species were renamed on the site after 2021; those are skipped.
    found = ask("taxa", q=species["latin_name"], rank="species", taxon_id=MAMMALS, per_page=10)["results"]
    found = [taxon for taxon in found if taxon["name"] == species["latin_name"]]
    if not found:
        print(f"{species['latin_name']}: not on the site under this name, skipped", flush=True)
        continue

    sightings = ask("observations", taxon_id=found[0]["id"], quality_grade="research",
                    captive="false", photos="true", photo_license="cc0,cc-by,cc-by-nc",
                    d1="2022-01-01", order_by="id", order="asc", per_page=PER_SPECIES)["results"]

    folder = DATA / "recent" / species["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    for sighting in sightings:
        photo = sighting["photos"][0]  # the first photo of the sighting
        file = folder / f"{photo['id']}.jpg"
        if file in listed:  # the same photo can be attached to two sightings: count it once
            continue
        listed.add(file)
        # "medium" = longest side 500 px, the same size as the archive photos
        photo_url = photo["url"].replace("square", "medium")
        if not file.exists():  # so a second run only fetches what is missing
            urllib.request.urlretrieve(photo_url, file)
        rows.append([f"recent/{species['folder']}/{file.name}", species["label"], species["latin_name"],
                     f"https://www.inaturalist.org/observations/{sighting['id']}", sighting["observed_on"],
                     sighting["user"]["login"], photo["license_code"], photo_url])
    print(f"{species['common_name']}: {len(sightings)} photos", flush=True)

# One row per photo: where it came from, who took it and under which licence.
with open(DATA / "recent.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "label", "latin_name", "sighting", "observed_on", "photographer", "licence", "photo_url"])
    writer.writerows(rows)
print(f"saved {len(rows)} recent photos, listed in data\\recent.csv")

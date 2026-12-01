#!/bin/bash
# Download the five benchmarks into $DATA_RAW (default <repo>/data) and lay them out for the loaders:
#   $DATA_RAW/{CUB_200_2011, stanford_cars, fgvc-aircraft-2013b, food-101, semi-aves}
#   $DATA_RAW/fgssl/{CUB_200_2011 -> ../CUB_200_2011, fgssl_index -> <repo>/data_index}   <- this is data_dir
# Every step is skipped when its output already exists. Semi-Aves needs Kaggle credentials (see REPRODUCE.md).
# usage: bash tools/download_datasets.sh [cub cars aircraft food semiaves]
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
R=${DATA_RAW:-$REPO/data}; mkdir -p "$R/_dl" "$R/fgssl"
PY=${PY:-python}
want=${*:-cub cars aircraft food semiaves}
has() { [[ " $want " == *" $1 "* ]]; }

if has cub && [ ! -f "$R/CUB_200_2011/images.txt" ]; then
  echo "[$(date)] CUB-200-2011"
  curl -fL --retry 5 -o "$R/_dl/CUB_200_2011.tgz" https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz \
    && tar xzf "$R/_dl/CUB_200_2011.tgz" -C "$R" && rm -f "$R/_dl/CUB_200_2011.tgz"
fi
if has aircraft && [ ! -d "$R/fgvc-aircraft-2013b/data/images" ]; then
  echo "[$(date)] FGVC-Aircraft"
  curl -fL --retry 5 -o "$R/_dl/aircraft.tgz" https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz \
    && tar xzf "$R/_dl/aircraft.tgz" -C "$R" && rm -f "$R/_dl/aircraft.tgz"
fi
if has food && [ ! -f "$R/food-101/meta/train.txt" ]; then
  echo "[$(date)] Food-101"
  curl -fL --retry 5 -o "$R/_dl/food-101.tar.gz" http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz \
    && tar xzf "$R/_dl/food-101.tar.gz" -C "$R" && rm -f "$R/_dl/food-101.tar.gz"
fi
if has cars && [ ! -f "$R/stanford_cars/DONE" ]; then
  echo "[$(date)] Stanford Cars (HF mirror tanganke/stanford_cars, clean train-*/test-* parquet only)"
  # The mirror also ships corrupted variants (contrast, gaussian_noise, ...): they are excluded.
  # Images are numbered in parquet order; tools/verify_data.py checks the labels line-by-line against data_index/cars.
  rm -rf "$R/stanford_cars"; mkdir -p "$R/stanford_cars"
  CARS="$R/stanford_cars" $PY - <<'PY'
import os, io, json, glob
from huggingface_hub import snapshot_download
import pyarrow.parquet as pq
from PIL import Image
R = os.environ["CARS"]
snapshot_download("tanganke/stanford_cars", repo_type="dataset", local_dir=R + "/_hf",
                  allow_patterns=["data/train-*", "data/test-*", "README.md"])
names = None
for split in ("train", "test"):
    files = sorted(glob.glob(f"{R}/_hf/data/{split}-*.parquet")); print(split, files)
    os.makedirs(f"{R}/images/{split}", exist_ok=True); n = 0
    with open(f"{R}/{split}_list.txt", "w") as L:
        for f in files:
            t = pq.read_table(f)
            if names is None:
                names = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
            d = t.to_pydict()
            for im, y in zip(d["image"], d["label"]):
                rel = f"images/{split}/{n:05d}.jpg"; n += 1
                Image.open(io.BytesIO(im["bytes"])).convert("RGB").save(f"{R}/{rel}", quality=95)
                L.write(f"{rel}\t{y}\n")
    print(split, n)
open(R + "/classes.txt", "w").write("".join(f"{i}\t{c}\n" for i, c in enumerate(names)))
open(R + "/DONE", "w").write("ok")
PY
  rm -rf "$R/stanford_cars/_hf"
fi
if has semiaves && [ ! -d "$R/semi-aves/u_train_in" ]; then
  echo "[$(date)] Semi-Aves (Kaggle competition semi-inat-2020; needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)"
  mkdir -p "$R/semi-aves"
  if command -v kaggle >/dev/null; then
    kaggle competitions download -c semi-inat-2020 -p "$R/_dl" || echo "!! kaggle download failed (accept the competition rules on kaggle.com first)"
  else
    echo "!! kaggle CLI missing: pip install kaggle"
  fi
  if [ -f "$R/_dl/semi-inat-2020.zip" ]; then
    unzip -oq "$R/_dl/semi-inat-2020.zip" -d "$R/semi-aves" && rm -f "$R/_dl/semi-inat-2020.zip"
    for a in $(find "$R/semi-aves" \( -name "*.tar.gz" -o -name "*.tgz" -o -name "*.tar" \)); do
      tar xf "$a" -C "$(dirname "$a")" && rm -f "$a"; done
    find "$R/semi-aves" -name "._*" -delete
  fi
fi
# loader layout
ln -sfn ../CUB_200_2011 "$R/fgssl/CUB_200_2011"
ln -sfn "$REPO/data_index" "$R/fgssl/fgssl_index"
echo "[$(date)] done. data_dir = $R/fgssl   (next: python tools/verify_data.py)"

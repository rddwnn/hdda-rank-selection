"""Public UCI feature tables with time- or participant-disjoint holdouts."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

SOURCES = {
    "03_gas_sensor": (
        "224/gas+sensor+array+drift+dataset.zip",
        "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4",
    ),
    "04_har": (
        "240/human+activity+recognition+using+smartphones.zip",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    ),
}


def load_data(folder):
    folder = Path(folder)
    resource, sha = SOURCES[folder.name]
    data = folder / "data"
    data.mkdir(exist_ok=True)
    file = data / "source.zip"
    if file.exists():
        blob = file.read_bytes()
    else:
        with urlopen(
            "https://archive.ics.uci.edu/static/public/" + resource, timeout=120
        ) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"Check UCI source or incomplete download: {file}")
    if not file.exists():
        file.write_bytes(blob)
    with ZipFile(BytesIO(blob)) as archive:
        if folder.name == "03_gas_sensor":
            batches = []
            for b in range(1, 11):
                name = next(f for f in archive.namelist() if f.endswith(f"/batch{b}.dat"))
                with archive.open(name) as lines:
                    rows = []
                    for line in lines:
                        fields = [v.split(b":") for v in line.split()[1:]]
                        if [int(k) for k, _ in fields] != list(range(1, 129)):
                            raise ValueError("Unexpected sensor columns")
                        rows.append([float(v) for _, v in fields])
                    batches.append(np.array(rows))
            train, test = np.vstack(batches[:8]), np.vstack(batches[8:])
            shape = (13910, 128)
        else:
            with ZipFile(BytesIO(archive.read("UCI HAR Dataset.zip"))) as z:

                def read(split, field):
                    with z.open(f"UCI HAR Dataset/{split}/{field}_{split}.txt") as f:
                        return np.loadtxt(f)

                if np.intersect1d(read("train", "subject"), read("test", "subject")).size:
                    raise ValueError("Overlapping participants")
                train, test = read("train", "X"), read("test", "X")
            shape = (10299, 561)
    if (len(train) + len(test), train.shape[1]) != shape or not all(
        np.isfinite(x).all() for x in (train, test)
    ):
        raise ValueError("Invalid source data")
    return train, test


def columns(train, count=100):
    """Fixed random feature panel. Reject numerical dependencies on training data only."""
    indices = []
    z = train - train.mean(axis=0)
    for j in np.random.default_rng(20261217).permutation(train.shape[1]):
        trial = z[:, indices + [j]]
        scale = trial.std(axis=0)
        if scale.min() > 0 and np.linalg.cond(trial / scale) < 1e4:
            indices.append(j)
        if len(indices) == count:
            return np.sort(indices)
    raise ValueError("Not enough independent features")

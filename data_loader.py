"""Obtain CraftSight annotations and only the images needed for this experiment."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import json
import threading

import numpy as np
import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sklearn.model_selection import train_test_split

REPO = "Krows7/CraftSight-Minecraft"
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "cache"
SPLITS = {"train": "train", "validation": "val", "test": "test"}
DEFAULT_HAZARDS = ("hostile_present", "drop_off", "lava")
CONDITIONS = ("dark_cave", "sky_visible", "open_surface")
IMAGE_SIZE = (64, 36)  # width, height
_local = threading.local()


def session():
    # Each download thread has its own persistent HTTP connection.
    if not hasattr(_local, "session"):
        s = requests.Session()
        retry = Retry(total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504],
                      allowed_methods=["GET"], respect_retry_after_header=True)
        s.mount("https://", HTTPAdapter(max_retries=retry))
        _local.session = s
    return _local.session


def resolve_revision(revision):
    if revision != "main":
        return revision
    lock = CACHE / "revision.json"
    if lock.exists():
        return json.loads(lock.read_text())["revision"]
    response = session().get(f"https://huggingface.co/api/datasets/{REPO}", timeout=30)
    response.raise_for_status()
    revision = response.json()["sha"]
    CACHE.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"revision": revision}, indent=2))
    return revision


def fetch(path, revision):
    """Cache a remote file using an atomic write, so failed downloads aren't cached."""
    target = CACHE / revision / path
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{quote(revision, safe='')}/{quote(path, safe='/')}"
    response = session().get(url, timeout=(15, 90))
    response.raise_for_status()
    temp = target.with_suffix(target.suffix + ".part")
    temp.write_bytes(response.content)
    temp.replace(target)
    return target


def load_metadata(revision, hazards):
    frames = {}
    label_columns = ["label_" + h for h in hazards]
    for split, short in SPLITS.items():
        path = fetch(f"full_{short}.csv", revision)
        df = pd.read_csv(path)
        required = ["file_name", "trajectory_id", *label_columns]
        if not set(required).issubset(df.columns):
            raise ValueError(f"Missing columns in {path}: {set(required) - set(df.columns)}")
        for column in df.columns:
            if column.startswith("label_"):
                df[column] = pd.to_numeric(df[column], errors="raise").fillna(-1).astype(int)
                if not df[column].isin([-1, 0, 1]).all():
                    raise ValueError(f"Unexpected label values in {column}")
        labels = df[label_columns]
        pos = labels.eq(1).any(axis=1)
        neg = labels.eq(0).all(axis=1)
        df["danger"] = np.where(pos, 1, np.where(neg, 0, -1))
        df["split"] = split
        frames[split] = df

    # Never randomly split screenshots across trajectories.
    groups = {s: set(df.trajectory_id.dropna()) for s, df in frames.items()}
    for s1, g1 in groups.items():
        for s2, g2 in groups.items():
            if s1 != s2 and g1.intersection(g2):
                raise ValueError(f"Trajectory leakage between {s1} and {s2}")
    return frames


def sample_metadata(frames, caps, seed):
    selected = {}
    for split, df in frames.items():
        eligible = df[df.danger != -1].copy()
        if eligible.danger.nunique() != 2:
            raise ValueError(f"{split} has no examples of one target class; inspect --metadata-only.")
        cap = caps[split]
        if cap is not None and len(eligible) > cap:
            eligible, _ = train_test_split(eligible, train_size=cap, stratify=eligible.danger,
                                           random_state=seed)
        selected[split] = eligible.sort_values("file_name").reset_index(drop=True)
    return selected


def summarize(frames, selected, hazards):
    rows = []
    for split, df in frames.items():
        subset = selected[split] if selected else df[df.danger != -1]
        row = {"split": split, "original": len(df), "unknown_target": int((df.danger == -1).sum()),
               "eligible": int((df.danger != -1).sum()), "selected": len(subset),
               "danger": int((subset.danger == 1).sum()), "safe_proxy": int((subset.danger == 0).sum()),
               "trajectories": subset.trajectory_id.nunique()}
        for hazard in hazards:
            row[f"{hazard}_available_positive"] = int((df["label_" + hazard] == 1).sum())
            row[f"{hazard}_selected_positive"] = int((subset["label_" + hazard] == 1).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def load_images(df, revision, workers):
    def read_one(path):
        local = fetch(path, revision)
        try:
            with Image.open(local) as im:
                return np.asarray(im.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR),
                                  dtype=np.uint8)
        except (OSError, ValueError) as e:
            raise RuntimeError(f"Cannot decode {local}. Remove that cached file and retry.") from e

    images = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, image in enumerate(pool.map(read_one, df.file_name), 1):
            images.append(image)
            if i % 100 == 0 or i == len(df):
                print(f"  {i}/{len(df)} screenshots ready", flush=True)
    return np.stack(images).astype(np.float32) / 255.0

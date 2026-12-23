from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Iterable

import pandas as pd
from datasets import load_dataset

from .config import DATASET_ID, STREAM_LIMIT, LABEL_MAP


def _normalise_label(value):
    """Return an integer class id for supported numeric dataset labels."""
    try:
        # HF rows may expose Python ints, NumPy scalars or numeric strings.
        label = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return label if label in LABEL_MAP else None


def _balanced_reservoir_sample(rows: Iterable[dict], limit: int, seed: int = 42):
    """
    Make a deterministic, class-balanced sample in one streaming pass.

    The source CSV is grouped by label, so taking its first N rows can return
    only the first class. Reservoir sampling scans the iterable but retains
    only the requested sample in memory; it does not write the full corpus
    to local disk.
    """
    limit = max(3, int(limit))
    class_ids = sorted(LABEL_MAP)
    base, remainder = divmod(limit, len(class_ids))
    quotas = {label: base + (1 if i < remainder else 0)
              for i, label in enumerate(class_ids)}

    rng = random.Random(seed)
    reservoirs = {label: [] for label in class_ids}
    seen = Counter()
    for row in rows:
        if not isinstance(row, dict):
            continue
        label = _normalise_label(row.get("label"))
        if label is None:
            continue
        text = str(row.get("text") or "").strip()
        if not text:
            continue

        seen[label] += 1
        bucket = reservoirs[label]
        quota = quotas[label]
        if len(bucket) < quota:
            bucket.append({"text": text, "label": label})
        else:
            replacement = rng.randrange(seen[label])
            if replacement < quota:
                bucket[replacement] = {"text": text, "label": label}

    sampled = [row for label in class_ids for row in reservoirs[label]]
    counts = Counter(row["label"] for row in sampled)
    if len(counts) < 2:
        raise ValueError(
            "The streamed dataset scan did not find at least two supported classes. "
            f"Observed source counts: {dict(seen)}. Check the dataset label schema or availability."
        )
    if len(counts) < len(class_ids):
        missing = sorted(set(class_ids) - set(counts))
        raise ValueError(
            "The dataset scan did not find all three expected classes "
            f"({[LABEL_MAP[x] for x in missing]} missing). Source label counts: {dict(seen)}."
        )

    rng.shuffle(sampled)
    return sampled, dict(seen)


def load_email_sample(limit: int = STREAM_LIMIT) -> pd.DataFrame:
    """
    Stream the Hugging Face training split and retain a balanced sample.

    Important: this scans the stream to the end to avoid the source's
    label-ordered rows producing a single-class prefix. It does not save the
    complete dataset locally, but it may take longer and transfer more data
    than a simple take(limit) call.
    """
    try:
        stream = load_dataset(DATASET_ID, split="train", streaming=True)
        rows, source_counts = _balanced_reservoir_sample(stream, limit)
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(
            "Could not stream the Hugging Face dataset. Check the internet connection, "
            "dataset availability, and the installed 'datasets' package."
        ) from exc

    df = pd.DataFrame(rows)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    if df["label"].nunique() < 2:
        raise ValueError(
            "The selected sample contains fewer than two classes after duplicate removal. "
            f"Source label counts: {source_counts}."
        )
    df.attrs["source_label_counts"] = source_counts
    df.attrs["sample_label_counts"] = {
        LABEL_MAP[int(k)]: int(v) for k, v in df["label"].value_counts().to_dict().items()
    }
    return df

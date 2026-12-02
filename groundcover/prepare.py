"""Download verified course archives and publish their paired PNG manifest."""
import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from filelock import FileLock
from huggingface_hub import hf_hub_download

from .download import ranged_zip
from .layout import (CLASSES, DEFAULT_DATA, FIELDS, FULL_COUNTS, IGNORE, REPO,
                     REVISION, read_pairs, sha256, write_json)


def fetch(cache, name, digest=None):
    cached = cache / name
    if digest and cached.is_file() and sha256(cached) == digest:
        return cached
    for force in (False, True):
        path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                    local_dir=str(cache), force_download=force))
        if digest is None or sha256(path) == digest:
            return path
    raise ValueError(f"SHA-256 mismatch after re-download: {name}")


def extract_pairs(archive, root, rows, digest):
    """Only extract members named by pairs.csv. Publish each PNG after CRC verification."""
    part_dir = root.joinpath(*PurePosixPath(rows[0].image).parts[:2])
    marker = part_dir / ".verified"
    reusable = marker.exists() and marker.read_text(encoding="ascii") == digest
    with ZipFile(archive) as bundle:
        for row in rows:
            for name in (row.image, row.mask):
                info = bundle.getinfo(name)
                path = root / name
                if reusable and path.is_file() and path.stat().st_size == info.file_size:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(".png.tmp")
                with bundle.open(info) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                temp.replace(path)
    marker.write_text(digest, encoding="ascii")


def prepare(root, preview, transport):
    cache = root / ".download"
    sums = {}
    for line in fetch(cache, "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split(maxsplit=1)
        sums[name.lstrip("*")] = checksum
    manifest = fetch(cache, "pairs.csv", sums["pairs.csv"])
    class_map = json.loads(fetch(cache, "class_map.json", sums["class_map.json"]).read_text())
    if tuple(class_map["class_names_in_id_order"]) != CLASSES or class_map["ignore_index"] != IGNORE:
        raise ValueError("Source label IDs differ from this model's label contract")
    rows = read_pairs(manifest)
    if Counter(r.split for r in rows) != FULL_COUNTS:
        raise ValueError("Unexpected source split sizes")
    groups = defaultdict(list)
    for row in rows:
        groups[(row.split, PurePosixPath(row.image).parts[1])].append(row)
    selected = set()
    for name, digest in sorted(sums.items()):
        match = re.fullmatch(r"data/(train|validation)-(\d+)-of-\d+\.zip", name)
        if not match:
            continue
        split = "train" if match[1] == "train" else "val"
        number = int(match[2])
        if preview and number != 0:
            continue
        key = (split, f"part-{number:03d}")
        if key not in groups or key in selected:
            raise ValueError(f"Unmatched archive {name}")
        print(f"Preparing {name} ({len(groups[key])} pairs)", flush=True)
        download = ranged_zip if transport == "range" else fetch
        extract_pairs(download(cache, name, digest), root, groups[key], digest)
        selected.add(key)
    expected = {k for k in groups if not preview or k[1] == "part-000"}
    if selected != expected or {k[0] for k in selected} != set(FULL_COUNTS):
        raise ValueError("Archives do not cover the requested split")
    active = [row for row in rows if (row.split, PurePosixPath(row.image).parts[1]) in selected]
    temp = root / "pairs.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(asdict(row) for row in active)
    metadata = {"dataset": REPO, "revision": REVISION, "preview": preview,
                "source_manifest_sha256": sums["pairs.csv"], "manifest_sha256": sha256(temp),
                "counts": dict(Counter(r.split for r in active)), "classes": CLASSES}
    write_json(root / "dataset.json", metadata)
    temp.replace(root / "pairs.csv")
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--preview", action="store_true", help="Only the first train and validation ZIP")
    parser.add_argument("--transport", choices=("hub", "range"), default="range",
                        help="Use range for smaller resumable transfers on unreliable connections")
    args = parser.parse_args()
    root = args.data_dir or (Path("data/preview") if args.preview else DEFAULT_DATA)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".prepare.lock")):
        prepare(root, args.preview, args.transport)


if __name__ == "__main__":
    main()

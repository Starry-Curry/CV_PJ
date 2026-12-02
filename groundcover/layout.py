"""The published SyntheWorld split, label contract and run artifacts."""
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO = "emiliiia/SyntheWorld-Ground-Cover-4Class"
REVISION = "809a459b5cdff5b73586d15b93bd26682a7d71eb"
CLASSES = ("other", "buildings", "water", "trees")
IGNORE = 255
FULL_COUNTS = {"train": 24080, "val": 6020}
DEFAULT_DATA = Path("data/syntheworld")
FIELDS = ("id", "split", "image", "mask")


@dataclass(frozen=True)
class Pair:
    id: str
    split: str
    image: str
    mask: str


def read_pairs(path):
    """Validate the source manifest before any split is passed to a loader."""
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path}: expected columns {FIELDS}")
        for record in reader:
            row = Pair(**record)
            if row.split not in FULL_COUNTS or not row.id or row.id in seen:
                raise ValueError(f"Invalid split or duplicate/empty id: {row}")
            seen.add(row.id)
            image, mask = PurePosixPath(row.image), PurePosixPath(row.mask)
            expected = (row.id + ".png").split("/")
            for member, role in ((image, "images"), (mask, "masks")):
                parts = member.parts
                if (len(parts) < 4 or parts[0] != row.split or parts[2] != role
                        or list(parts[3:]) != expected or ".." in parts
                        or "\\" in str(member) or ":" in str(member)):
                    raise ValueError(f"{row.id}: unexpected {role} path {member}")
            if image.parts[1] != mask.parts[1]:
                raise ValueError(f"Different archive parts for {row.id}")
            rows.append(row)
    if {r.split for r in rows} != set(FULL_COUNTS):
        raise ValueError("Expected both train and val in the course manifest")
    return rows


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)

"""Resumable ranged ZIP transport for servers whose proxy cuts long responses."""
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_url

from .layout import REPO, REVISION, sha256

BLOCK = 8 * 1024 * 1024


def read_range(url, start, end):
    request = Request(f"{url}?download=true&range_start={start}&range_end={end}",
                      headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                header = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
                if response.status != 206 or not match or (int(match[1]), int(match[2])) != (start, end):
                    raise OSError(f"Server did not honor the requested byte range: {header}")
                content = response.read(end - start + 2)
                if len(content) != end - start + 1:
                    raise OSError("Incomplete range response")
                return content, int(match[3])
        except (OSError, HTTPException):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def ranged_zip(cache, name, digest):
    path = Path(cache) / name
    if path.is_file() and sha256(path) == digest:
        return path
    url = hf_hub_url(REPO, name, repo_type="dataset", revision=REVISION)
    _, size = read_range(url, 0, 0)
    parts = path.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, size, BLOCK))

    def piece(start):
        dest = parts / f"{start:012d}"
        length = min(BLOCK, size - start)
        if dest.is_file() and dest.stat().st_size == length:
            return dest
        content, reported = read_range(url, start, start + length - 1)
        if reported != size:
            raise ValueError("Archive size changed during download")
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(content)
        temp.replace(dest)
        return dest

    with ThreadPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(piece, offsets))
    assembled = path.with_suffix(".zip.tmp")
    with assembled.open("wb") as output:
        for chunk in chunks:
            with chunk.open("rb") as src:
                shutil.copyfileobj(src, output)
    valid = sha256(assembled) == digest
    for chunk in chunks:
        chunk.unlink()
    parts.rmdir()
    if not valid:
        assembled.unlink()
        raise ValueError(f"SHA-256 mismatch for {name}; rerun to fetch fresh chunks.")
    assembled.replace(path)
    return path

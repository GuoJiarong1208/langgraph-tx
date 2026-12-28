"""Download and verify the two public inputs used by the AgentOS benchmarks."""

import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


RAW = Path(__file__).resolve().parent / "raw"
DATASETS = {
    "online-retail-ii.zip": (
        "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip",
        "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb",
    ),
    "git_good_bench.csv": (
        "https://huggingface.co/datasets/JetBrains/git_good_bench/resolve/"
        "09ea69bd80fe88ad86a0919fc57b0eb357b6b04f/git_good_bench.csv",
        "b952d71899adfb09b8de913647b784c378a706d1951e17969d000d9101718b5e",
    ),
}


def verify(path: Path, expected: str) -> None:
    if path.suffix == ".csv":
        # Git may have converted the original CSV to CRLF on Windows.
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n"))
    else:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256")
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: got {digest.hexdigest()}")


def download(path: Path, url: str, expected: str) -> None:
    if path.exists():
        verify(path, expected)
        print(f"Verified existing {path.name}")
        return

    print(f"Downloading {path.name} ...", flush=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        with urlopen(url, timeout=60) as source, temp.open("wb") as output:
            shutil.copyfileobj(source, output)
        verify(temp, expected)
        temp.rename(path)
    print(f"Verified and saved {path.name}")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, (url, expected) in DATASETS.items():
        try:
            download(RAW / name, url, expected)
        except (OSError, ValueError) as error:
            print(f"{name}: {error}. See data/README.md.", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

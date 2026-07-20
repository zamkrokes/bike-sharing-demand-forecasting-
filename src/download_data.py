"""Download and extract the UCI Bike Sharing dataset into data/raw/."""

import io
import pathlib
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
RAW_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    archive.extractall(RAW_DIR)
    print(f"Extracted {', '.join(archive.namelist())} -> {RAW_DIR}")


if __name__ == "__main__":
    main()

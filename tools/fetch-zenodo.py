#!/usr/bin/env python3
"""Download Zenodo records with checksum verification and record their provenance.

Usage: fetch-zenodo.py <datasets-dir> <record-id>=<folder-name>[:<file>,<file>] ...
Without a file list the whole record is downloaded.
Each folder gets the files plus source.json (record, title, licence, creators).
Archives are left packed. Re-running resumes and re-verifies.
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


def fetch_record(record_id):
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record_id}", timeout=60) as response:
        return json.load(response)


def download(record_id, folder, only):
    record = fetch_record(record_id)
    entries = [entry for entry in record["files"] if not only or entry["key"] in only]
    missing = set(only) - {entry["key"] for entry in entries}
    if missing:
        raise SystemExit(f"record {record_id} has no {sorted(missing)}")
    metadata = record["metadata"]
    folder.mkdir(parents=True, exist_ok=True)

    lines = []
    for entry in entries:
        name = entry["key"]
        if name != Path(name).name or name in ("", ".", ".."):
            raise SystemExit(f"unsafe file name in record {record_id}: {name!r}")
        algorithm, digest = entry["checksum"].split(":")
        lines += [entry["links"]["self"], f"  out={name}", f"  checksum={algorithm}={digest}"]

    subprocess.run(
        ["aria2c", "--input-file=-", f"--dir={folder}", "--continue=true", "--check-integrity=true",
         "--max-concurrent-downloads=4", "--max-connection-per-server=2", "--auto-file-renaming=false",
         "--max-tries=8", "--retry-wait=10", "--console-log-level=warn", "--summary-interval=0"],
        input="\n".join(lines), text=True, check=True)

    source = {
        "record": f"https://zenodo.org/records/{record_id}",
        "doi": record.get("doi"),
        "title": metadata["title"],
        "license": metadata.get("license", {}).get("id"),
        "creators": [creator["name"] for creator in metadata["creators"]],
        "files": len(entries),
    }
    (folder / "source.json").write_text(json.dumps(source, indent=2, ensure_ascii=False) + "\n")
    print(f"OK {folder.name}: {source['files']} files, licence {source['license']}", flush=True)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    for pair in sys.argv[2:]:
        record_id, name = pair.split("=", 1)
        name, _, files = name.partition(":")
        download(record_id, root / name, files.split(",") if files else [])


if __name__ == "__main__":
    main()

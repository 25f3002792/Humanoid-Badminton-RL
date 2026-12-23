"""Fetch pinned upstream assets without creating another Git repository.

Only Python's standard library is needed. Existing mismatched files are never
overwritten. The supplied motion is fetched as one ranged ZIP member (~650 KiB).
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(url, byte_range=None):
    headers = {"User-Agent": "Humanoid-Badminton-RL-controller-baseline"}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
        if byte_range:
            expected = f"bytes {byte_range[0]}-{byte_range[1]}/"
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                raise RuntimeError("Server did not honor the bounded Range request")
            data = response.read(byte_range[1]-byte_range[0]+2)
            if len(data) != byte_range[1]-byte_range[0]+1:
                raise RuntimeError("Incomplete ranged response")
            return data
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "assets/provenance.json").read_text())
    missing = []
    for name, metadata in manifest["files"].items():
        path = ROOT / name
        if not path.exists():
            missing.append(name)
        elif digest(path.read_bytes()) != metadata["sha256"]:
            raise RuntimeError(f"Existing file differs from pinned upstream; preserve and inspect it: {path}")
    if args.verify_only:
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} pinned files; run this script without --verify-only")
        print(f"Verified all {len(manifest['files'])} pinned files")
        return
    motion_name = "assets/motions/mocap_0.pkl"
    source_missing = [name for name in missing if name != motion_name]
    if source_missing:
        cache = ROOT / ".cache/twist-42d8c134.zip"
        if not cache.exists():
            url = f"https://codeload.github.com/YanjieZe/TWIST/zip/{manifest['commit']}"
            archive = download(url)
            if digest(archive) != manifest["archive_sha256"]:
                raise RuntimeError("Upstream archive checksum mismatch")
            cache.parent.mkdir(exist_ok=True)
            cache.write_bytes(archive)
        archive = cache.read_bytes()
        if digest(archive) != manifest["archive_sha256"]:
            raise RuntimeError("Cached source archive checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            for name in source_missing:
                upstream = name.removeprefix("third_party/twist/")
                data = source.read(f"TWIST-{manifest['commit']}/{upstream}")
                save(name, data, manifest)
    if motion_name in missing:
        motion = manifest["motion"]
        start = motion["header_offset"]
        raw = download(motion["url"], (start, start+motion["compressed_bytes"]+999))
        header = struct.unpack_from("<4s5H3L2H", raw)
        name_len, extra_len = header[-2:]
        if header[0] != b"PK\x03\x04" or header[3] != 8:
            raise RuntimeError("Unexpected ZIP member header or compression")
        if raw[30:30+name_len].decode() != motion["member"]:
            raise RuntimeError("Motion archive member changed")
        offset = 30+name_len+extra_len
        data = zlib.decompress(raw[offset:offset+motion["compressed_bytes"]], -15)
        if zlib.crc32(data) != motion["crc32"]:
            raise RuntimeError("Motion ZIP CRC mismatch")
        save(motion_name, data, manifest)
    print(f"Ready: {len(manifest['files'])} verified files, {len(missing)} fetched")


def save(name, data, manifest):
    meta = manifest["files"][name]
    if len(data) != meta["bytes"] or digest(data) != meta["sha256"]:
        raise RuntimeError(f"Checksum/size mismatch: {name}")
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(data)


if __name__ == "__main__":
    main()

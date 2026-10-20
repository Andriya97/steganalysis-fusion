"""Extract a deterministic BOSSbase subset from its official ZIP archive."""
from __future__ import annotations

import argparse
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath

URL = "https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_SIGNATURE = 0x04034B50


def _partial_members(archive: Path) -> list[tuple[str, int, int, int, int, int]]:
    """Read complete PGM records from a ZIP prefix that lacks its directory."""
    members: list[tuple[str, int, int, int, int, int]] = []
    size = archive.stat().st_size
    with archive.open("rb") as source:
        offset = 0
        while offset + LOCAL_HEADER.size <= size:
            source.seek(offset)
            header = source.read(LOCAL_HEADER.size)
            if len(header) != LOCAL_HEADER.size:
                break
            (signature, _version, flags, method, _time, _date, crc, compressed,
             uncompressed, name_len, extra_len) = LOCAL_HEADER.unpack(header)
            if signature != LOCAL_SIGNATURE or flags & 0x08:
                break  # Central directory, unsupported data descriptor, or damaged entry.
            name_bytes = source.read(name_len)
            source.seek(extra_len, 1)
            data_offset = source.tell()
            record_end = data_offset + compressed
            if record_end > size:
                break  # Ignore a final truncated image record.
            name = name_bytes.decode("utf-8" if flags & 0x800 else "cp437")
            if name.lower().endswith(".pgm"):
                members.append((name, data_offset, compressed, uncompressed, method, crc))
            offset = record_end
    return members


def _extract_partial(archive: Path, raw: Path, limit: int) -> int:
    members = sorted(_partial_members(archive), key=lambda item: PurePosixPath(item[0]).name.casefold())
    if len(members) < limit:
        raise RuntimeError(f"Partial ZIP contains only {len(members)} complete PGM records; need {limit}")
    for name, data_offset, compressed, uncompressed, method, expected_crc in members[:limit]:
        target = raw / PurePosixPath(name).name
        if target.exists():
            continue
        with archive.open("rb") as source:
            source.seek(data_offset)
            payload = source.read(compressed)
        if method == 0:
            data = payload
        elif method == 8:
            data = zlib.decompress(payload, -15)
        else:
            raise RuntimeError(f"Unsupported ZIP compression method {method} in {name}")
        if len(data) != uncompressed or (zlib.crc32(data) & 0xFFFFFFFF) != expected_crc:
            raise RuntimeError(f"CRC or length validation failed for {name}")
        target.write_bytes(data)
    return len(members)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--archive", default="work/BOSSbase_1.01.zip")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from steg.config import load_config

    project = Path(__file__).resolve().parents[1]
    cfg = load_config(project / args.config)
    root = cfg["project_root"]
    archive = Path(args.archive)
    if not archive.is_absolute():
        archive = root / archive
    raw = root / cfg["paths"]["raw_covers"]
    limit = int(cfg["data"]["n_covers"])
    if args.download or not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading BOSSbase 1.01 from {URL}", flush=True)
        urllib.request.urlretrieve(URL, archive)
    raw.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as bundle:
            members = sorted((m for m in bundle.infolist() if m.filename.lower().endswith(".pgm")),
                             key=lambda m: PurePosixPath(m.filename).name.casefold())[:limit]
            for member in members:
                target = raw / PurePosixPath(member.filename).name
                if not target.exists():
                    target.write_bytes(bundle.read(member))
            source_count = len([m for m in bundle.infolist() if m.filename.lower().endswith(".pgm")])
    except zipfile.BadZipFile:
        source_count = _extract_partial(archive, raw, limit)
    selected = sorted(raw.glob("*.pgm"), key=lambda p: p.name.casefold())[:limit]
    if len(selected) < limit:
        raise RuntimeError(f"Only {len(selected)} selected PGM covers are available; need {limit}")
    print(f"BOSSbase raw covers ready: {len(selected)} selected PGM images from {source_count} complete archive records")


if __name__ == "__main__":
    main()

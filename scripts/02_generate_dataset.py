"""Create paired spatial and JPEG DCT benchmarks with cover-level labels."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image
from joblib import Parallel, delayed

from steg.config import load_config
from steg.embed_lsb import embed_lsb
from steg.utils import read_gray, save_gray


def _seed(base: int, cover_id: str, payload: float) -> int:
    digest = hashlib.sha256(f"{base}|{cover_id}|{payload:.4f}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    cfg = load_config(args.config); root = cfg["project_root"]
    splits = pd.read_csv(root / "data/splits.csv")
    covers = sorted((root / cfg["paths"]["covers"]).glob("*.png"))
    if args.smoke:
        keep = set(splits.cover_id.iloc[:cfg["data"]["smoke_n_covers"]])
        covers = [p for p in covers if p.stem in keep]
    records = []
    for cover in covers:
        cid = cover.stem; split_row = splits.loc[splits.cover_id == cid].iloc[0]
        records.append(dict(file_path=str(cover.relative_to(root)), cover_id=cid,
                            split=split_row.split, domain="spatial", label=0, payload=0.0,
                            content_label=split_row.content_label, source="own", seed=0))
        image = read_gray(cover)
        jobs = []
        for payload in cfg["data"]["payloads"]:
            seed = _seed(cfg["seed"], cid, payload)
            rel = Path(cfg["paths"]["stego_lsb"]) / f"{cid}_p{int(payload*100):02d}.png"
            jobs.append((payload, seed, rel))
        stegos=Parallel(n_jobs=args.n_jobs,prefer="threads")(delayed(embed_lsb)(image,payload,seed,cfg["lsb"]["mode"]) for payload,seed,_ in jobs)
        for (payload, seed, rel),stego in zip(jobs,stegos):
            save_gray(stego, root / rel)
            records.append(dict(file_path=str(rel), cover_id=cid, split=split_row.split,
                                domain="spatial", label=1, payload=payload,
                                content_label=split_row.content_label, source="own", seed=seed))
        jpeg_rel = Path(cfg["paths"]["clean_jpeg"]) / f"{cid}.jpg"
        jpeg_path = root / jpeg_rel; jpeg_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(jpeg_path, quality=cfg["data"]["jpeg_quality"], subsampling=0)
        records.append(dict(file_path=str(jpeg_rel), cover_id=cid, split=split_row.split,
                            domain="dct", label=0, payload=0.0,
                            content_label=split_row.content_label, source="own", seed=0))
        for payload in cfg["data"]["payloads"]:
            seed = _seed(cfg["seed"], cid, payload)
            rel = Path(cfg["paths"]["stego_dct"]) / f"{cid}_p{int(payload*100):02d}.jpg"
            try:
                from steg.embed_dct import embed_dct
                embed_dct(jpeg_path, root / rel, payload, seed)
            except Exception as exc:
                failures = root / "results/failed_files.csv"
                failures.parent.mkdir(parents=True, exist_ok=True)
                with failures.open("a", encoding="utf-8") as out:
                    out.write(f'"{cid}","dct",{payload},"{type(exc).__name__}: {exc}"\n')
                raise
            records.append(dict(file_path=str(rel), cover_id=cid, split=split_row.split,
                                domain="dct", label=1, payload=payload,
                                content_label=split_row.content_label, source="own", seed=seed))
    labels = pd.DataFrame(records)
    labels.to_csv(root / "data/labels.csv", index=False)
    print(f"Phase 2 complete: {len(labels)} labeled files from {len(covers)} covers")


if __name__ == "__main__":
    main()

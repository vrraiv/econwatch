"""Upload compiled static JSON shards to Cloudflare R2 via Wrangler CLI (content-hash incremental sync)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SHORT_TTL_REL_PATHS = {"manifest.json", "reports/weekly_index.json"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_wrangler_cmd(repo_root: Path) -> list[str]:
    """Locate the project-local Wrangler binary (avoiding slow npx resolution per file)."""
    win_bin = repo_root / "web" / "node_modules" / ".bin" / "wrangler.cmd"
    if win_bin.exists():
        return [str(win_bin)]
    posix_bin = repo_root / "web" / "node_modules" / ".bin" / "wrangler"
    if posix_bin.exists():
        return [str(posix_bin)]
    global_bin = shutil.which("wrangler")
    if global_bin:
        return [global_bin]
    npx_bin = shutil.which("npx")
    if npx_bin:
        return [npx_bin, "wrangler"]
    raise FileNotFoundError(
        "Could not find `wrangler` binary. Run `npm --prefix web install` first."
    )


def _upload_one(
    wrangler_cmd: list[str],
    cwd: Path,
    bucket_name: str,
    key: str,
    file_path: Path,
    cache_control: str,
    max_attempts: int = 3,
) -> tuple[str, int]:
    cmd = [
        *wrangler_cmd,
        "r2",
        "object",
        "put",
        f"{bucket_name}/{key}",
        "--file",
        str(file_path),
        "--content-type",
        "application/json; charset=utf-8",
        "--cache-control",
        cache_control,
        "--remote",
    ]
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return key, file_path.stat().st_size
        last_err = (proc.stderr or proc.stdout or "").strip()
        if attempt < max_attempts:
            time.sleep(0.8 * attempt)
    raise RuntimeError(f"Failed to upload R2 object {bucket_name}/{key}: {last_err}")


def sync_shards_to_r2(
    source_dir: Path,
    *,
    repo_root: Path,
    bucket_name: str = "econwatch-data",
    prefix: str = "v1",
    max_workers: int = 6,
    force: bool = False,
) -> dict[str, Any]:
    """Upload changed compiled JSON shards under `source_dir` to Cloudflare R2 (`manifest.json` last)."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Shard directory does not exist: {source_dir}")

    wrangler_cmd = _resolve_wrangler_cmd(repo_root)
    cwd = repo_root / "web" if (repo_root / "web").exists() else repo_root

    all_files = sorted(
        p for p in source_dir.rglob("*.json") if not p.name.endswith(".tmp.json")
    )
    if not all_files:
        raise RuntimeError(f"No compiled JSON shards found under {source_dir}")

    # Load previous SHA-256 sync state (stored under gitignored data/) to skip unchanged files
    state_path = repo_root / "data" / f".r2_sync_{bucket_name}_{prefix.strip('/')}.json"
    prev_hashes: dict[str, str] = {}
    if not force and state_path.exists():
        try:
            prev_hashes = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prev_hashes = {}

    # Upload manifest.json LAST so edge clients never see an updated manifest pointing to stale shards
    manifest_file: Path | None = None
    data_files: list[tuple[Path, str, str]] = []
    skipped = 0
    new_hashes: dict[str, str] = dict(prev_hashes)

    for p in all_files:
        rel = p.relative_to(source_dir).as_posix()
        digest = _sha256_file(p)
        if rel == "manifest.json":
            manifest_file = p
            continue
        if not force and prev_hashes.get(rel) == digest:
            skipped += 1
            continue
        data_files.append((p, rel, digest))

    t0 = time.perf_counter()
    uploaded = 0
    total_bytes = 0

    def _job(fp: Path, rel: str, digest: str) -> tuple[str, str, int]:
        key = f"{prefix.strip('/')}/{rel}" if prefix.strip("/") else rel
        cc = (
            "public, max-age=60, stale-while-revalidate=300"
            if rel in SHORT_TTL_REL_PATHS
            else "public, max-age=300, stale-while-revalidate=3600"
        )
        _, sz = _upload_one(wrangler_cmd, cwd, bucket_name, key, fp, cc)
        return rel, digest, sz

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_job, fp, rel, dg) for fp, rel, dg in data_files]
        for fut in as_completed(futures):
            rel_done, dg_done, sz = fut.result()
            new_hashes[rel_done] = dg_done
            uploaded += 1
            total_bytes += sz

    if manifest_file is not None:
        m_digest = _sha256_file(manifest_file)
        if force or uploaded > 0 or prev_hashes.get("manifest.json") != m_digest:
            _, dg_done, sz = _job(manifest_file, "manifest.json", m_digest)
            new_hashes["manifest.json"] = dg_done
            uploaded += 1
            total_bytes += sz
        else:
            skipped += 1

    # Persist updated sync state only after all uploads succeeded cleanly
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(new_hashes, indent=2, sort_keys=True), encoding="utf-8")

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "bucket": bucket_name,
        "prefix": prefix,
        "files_uploaded": uploaded,
        "files_skipped": skipped,
        "bytes_uploaded": total_bytes,
        "elapsed_seconds": elapsed_s,
    }

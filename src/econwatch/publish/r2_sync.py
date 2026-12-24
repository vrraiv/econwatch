"""Upload compiled static JSON shards to Cloudflare R2 via Wrangler CLI (content-hash incremental sync)."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import duckdb

from econwatch.config import Settings, get_settings

SHORT_TTL_REL_PATHS = {"manifest.json", "reports/weekly_index.json"}
# Wrangler CLI enforces a 300 MiB hard cap per `r2 object put`. Split archives >250 MiB into 200 MiB chunks.
MAX_SINGLE_R2_UPLOAD_BYTES = 250 * 1024 * 1024
R2_CHUNK_BYTES = 200 * 1024 * 1024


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
    content_type: str = "application/json; charset=utf-8",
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
        content_type,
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


def _download_one(
    wrangler_cmd: list[str],
    cwd: Path,
    bucket_name: str,
    key: str,
    out_path: Path,
    *,
    allow_missing: bool = False,
    max_attempts: int = 3,
) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        *wrangler_cmd,
        "r2",
        "object",
        "get",
        f"{bucket_name}/{key}",
        "--file",
        str(out_path),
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
        if proc.returncode == 0 and out_path.exists():
            return True
        last_err = (proc.stderr or proc.stdout or "").strip()
        low = last_err.lower()
        if allow_missing and ("does not exist" in low or "not found" in low or "404" in low):
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            return False
        if attempt < max_attempts:
            time.sleep(0.8 * attempt)
    raise RuntimeError(f"Failed to download R2 object {bucket_name}/{key}: {last_err}")


def upload_single_shard_to_r2(
    file_path: Path,
    *,
    repo_root: Path,
    key: str,
    bucket_name: str = "econwatch-data",
    content_type: str = "application/json; charset=utf-8",
    cache_control: str = "public, max-age=60, stale-while-revalidate=300",
) -> dict[str, Any]:
    """Upload a single compiled shard (e.g. `v1/reports/weekly_index.json`) directly to Cloudflare R2."""
    if not file_path.exists():
        raise FileNotFoundError(f"Shard file does not exist: {file_path}")
    wrangler_cmd = _resolve_wrangler_cmd(repo_root)
    cwd = repo_root / "web" if (repo_root / "web").exists() else repo_root
    t0 = time.perf_counter()
    _, sz = _upload_one(
        wrangler_cmd,
        cwd,
        bucket_name,
        key,
        file_path,
        cache_control,
        content_type=content_type,
    )
    return {
        "bucket": bucket_name,
        "key": key,
        "bytes_uploaded": sz,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def _gzip_compress(src: Path, dst: Path, *, compresslevel: int = 3) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=compresslevel) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    return dst.stat().st_size


def _gzip_decompress(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    with gzip.open(src, "rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    tmp.replace(dst)
    return dst.stat().st_size


def compact_warehouse_duckdb(src_path: Path, dst_path: Path) -> Path:
    """Compact a DuckDB warehouse into a fresh file, reclaiming freed pages and pruning YFINANCE vintage bloat."""
    from econwatch.db.connection import get_schema_sql

    with duckdb.connect(str(src_path)) as src_conn:
        src_conn.execute("CHECKPOINT;")
        src_tables = [
            r[0]
            for r in src_conn.execute(
                "SELECT table_name FROM duckdb_tables() WHERE NOT internal"
            ).fetchall()
        ]

    # Full EconWatch warehouse compaction via canonical schema + BY NAME copy
    if "observations" in src_tables and "series_registry" in src_tables:
        if dst_path.exists():
            dst_path.unlink()
        dst_conn = duckdb.connect(str(dst_path))
        try:
            dst_conn.execute(get_schema_sql())
            escaped = src_path.resolve().as_posix().replace("'", "''")
            dst_conn.execute(f"ATTACH '{escaped}' AS src_db (READ_ONLY);")
            dst_tables = {
                r[0]
                for r in dst_conn.execute(
                    "SELECT table_name FROM duckdb_tables() WHERE database_name = 'memory' OR database_name != 'src_db'"
                ).fetchall()
            }
            for tbl in src_tables:
                if tbl not in dst_tables:
                    continue
                if tbl == "observations":
                    # Prune duplicate non-latest YFINANCE float-jitter vintages and normalize to baseline epoch
                    dst_conn.execute(
                        "INSERT INTO observations BY NAME SELECT * FROM src_db.observations "
                        "WHERE NOT (split_part(series_uid, '.', 3) = 'YFINANCE' AND is_latest_vintage = FALSE)"
                    )
                    dst_conn.execute(
                        "UPDATE observations SET vintage_date = DATE '1900-01-01' "
                        "WHERE split_part(series_uid, '.', 3) = 'YFINANCE' AND vintage_date != DATE '1900-01-01'"
                    )
                else:
                    dst_conn.execute(f"INSERT INTO {tbl} BY NAME SELECT * FROM src_db.{tbl}")
            dst_conn.execute("DETACH src_db;")
            dst_conn.execute("CHECKPOINT;")
        finally:
            dst_conn.close()
        return dst_path

    # Non-standard / minimal DuckDB (e.g. unit test fixtures): copy checkpointed file directly
    shutil.copy2(src_path, dst_path)
    return dst_path


def push_warehouse_to_r2(
    settings: Settings | None = None,
    *,
    bucket_name: str = "econwatch-data",
    prefix: str = "_warehouse",
    include_manual: bool = True,
    max_single_bytes: int = MAX_SINGLE_R2_UPLOAD_BYTES,
    chunk_bytes: int = R2_CHUNK_BYTES,
) -> dict[str, Any]:
    """Compact DuckDB, gzip-compress, and upload private warehouse snapshot to Cloudflare R2.

    Automatically splits the compressed archive into multi-part chunks with a manifest if it
    ever exceeds `max_single_bytes` (safely below Wrangler's 300 MiB single-object cap).
    """
    cfg = settings or get_settings()
    if not cfg.warehouse_path.exists():
        raise FileNotFoundError(f"Warehouse database not found: {cfg.warehouse_path}")

    wrangler_cmd = _resolve_wrangler_cmd(cfg.repo_root)
    cwd = cfg.repo_root / "web" if (cfg.repo_root / "web").exists() else cfg.repo_root
    clean_prefix = prefix.strip("/")

    t0 = time.perf_counter()
    uploaded: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="econwatch_wh_push_") as td:
        tmp_dir = Path(td)

        compacted_db = compact_warehouse_duckdb(cfg.warehouse_path, tmp_dir / "econwatch.compacted.duckdb")
        db_gz = tmp_dir / "econwatch.duckdb.gz"
        db_gz_bytes = _gzip_compress(compacted_db, db_gz, compresslevel=6)

        if db_gz_bytes <= max_single_bytes:
            db_key = f"{clean_prefix}/econwatch.duckdb.gz"
            _upload_one(
                wrangler_cmd,
                cwd,
                bucket_name,
                db_key,
                db_gz,
                cache_control="private, no-store",
                content_type="application/gzip",
            )
            uploaded.append({"key": db_key, "bytes": db_gz_bytes})
        else:
            part_keys: list[str] = []
            full_sha = _sha256_file(db_gz)
            with db_gz.open("rb") as fin:
                part_idx = 0
                while True:
                    buf = fin.read(chunk_bytes)
                    if not buf:
                        break
                    part_path = tmp_dir / f"econwatch.duckdb.gz.part{part_idx:03d}"
                    part_path.write_bytes(buf)
                    part_key = f"{clean_prefix}/econwatch.duckdb.gz.part{part_idx:03d}"
                    _upload_one(
                        wrangler_cmd,
                        cwd,
                        bucket_name,
                        part_key,
                        part_path,
                        cache_control="private, no-store",
                        content_type="application/octet-stream",
                    )
                    part_keys.append(part_key)
                    uploaded.append({"key": part_key, "bytes": len(buf)})
                    part_idx += 1

            manifest_payload = {
                "format": "chunked",
                "parts": part_keys,
                "total_bytes": db_gz_bytes,
                "sha256": full_sha,
            }
            manifest_path = tmp_dir / "econwatch.duckdb.manifest.json"
            manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
            manifest_key = f"{clean_prefix}/econwatch.duckdb.manifest.json"
            _upload_one(
                wrangler_cmd,
                cwd,
                bucket_name,
                manifest_key,
                manifest_path,
                cache_control="private, no-store",
                content_type="application/json; charset=utf-8",
            )
            uploaded.append({"key": manifest_key, "bytes": manifest_path.stat().st_size})

        boc_csv = cfg.bronze_dir / "manual" / "boc_yield_curves.csv"
        if include_manual and boc_csv.exists():
            boc_gz = tmp_dir / "boc_yield_curves.csv.gz"
            boc_gz_bytes = _gzip_compress(boc_csv, boc_gz, compresslevel=3)
            boc_key = f"{clean_prefix}/boc_yield_curves.csv.gz"
            _upload_one(
                wrangler_cmd,
                cwd,
                bucket_name,
                boc_key,
                boc_gz,
                cache_control="private, no-store",
                content_type="application/gzip",
            )
            uploaded.append({"key": boc_key, "bytes": boc_gz_bytes})

        sync_state = cfg.repo_root / "data" / f".r2_sync_{bucket_name}_v1.json"
        if sync_state.exists():
            st_key = f"{clean_prefix}/r2_sync_state.json"
            _, st_bytes = _upload_one(
                wrangler_cmd,
                cwd,
                bucket_name,
                st_key,
                sync_state,
                cache_control="private, no-store",
                content_type="application/json; charset=utf-8",
            )
            uploaded.append({"key": st_key, "bytes": st_bytes})

    return {
        "bucket": bucket_name,
        "prefix": clean_prefix,
        "objects": uploaded,
        "total_bytes": sum(int(item["bytes"]) for item in uploaded),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def pull_warehouse_from_r2(
    settings: Settings | None = None,
    *,
    bucket_name: str = "econwatch-data",
    prefix: str = "_warehouse",
    include_manual: bool = True,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Download private gzip-compressed DuckDB warehouse (single or chunked) and manual archives from R2."""
    cfg = settings or get_settings()
    wrangler_cmd = _resolve_wrangler_cmd(cfg.repo_root)
    cwd = cfg.repo_root / "web" if (cfg.repo_root / "web").exists() else cfg.repo_root
    clean_prefix = prefix.strip("/")

    t0 = time.perf_counter()
    downloaded: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="econwatch_wh_pull_") as td:
        tmp_dir = Path(td)

        db_gz = tmp_dir / "econwatch.duckdb.gz"
        found_db = False
        db_key_logged = f"{clean_prefix}/econwatch.duckdb.gz"

        # Check for chunked warehouse manifest first (used only if compressed archive > 250 MiB)
        manifest_key = f"{clean_prefix}/econwatch.duckdb.manifest.json"
        manifest_path = tmp_dir / "econwatch.duckdb.manifest.json"
        if _download_one(
            wrangler_cmd,
            cwd,
            bucket_name,
            manifest_key,
            manifest_path,
            allow_missing=True,
        ):
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_data.get("format") == "chunked" and manifest_data.get("parts"):
                with db_gz.open("wb") as fout:
                    for part_idx, part_key in enumerate(manifest_data["parts"]):
                        part_path = tmp_dir / f"part{part_idx:03d}"
                        _download_one(
                            wrangler_cmd,
                            cwd,
                            bucket_name,
                            part_key,
                            part_path,
                            allow_missing=False,
                        )
                        with part_path.open("rb") as fin:
                            shutil.copyfileobj(fin, fout, length=1024 * 1024)
                expected_sha = manifest_data.get("sha256")
                if expected_sha and _sha256_file(db_gz) != expected_sha:
                    raise RuntimeError("Chunked DuckDB warehouse SHA-256 checksum mismatch after reassembly")
                found_db = True
                db_key_logged = manifest_key

        if not found_db:
            found_db = _download_one(
                wrangler_cmd,
                cwd,
                bucket_name,
                db_key_logged,
                db_gz,
                allow_missing=allow_missing,
            )

        if found_db:
            # Remove any stale WAL file before swapping in the downloaded database file
            wal_path = Path(f"{cfg.warehouse_path}.wal")
            if wal_path.exists():
                wal_path.unlink(missing_ok=True)
            db_raw_bytes = _gzip_decompress(db_gz, cfg.warehouse_path)
            downloaded.append(
                {
                    "key": db_key_logged,
                    "compressed_bytes": db_gz.stat().st_size,
                    "restored_bytes": db_raw_bytes,
                }
            )

        if include_manual:
            boc_key = f"{clean_prefix}/boc_yield_curves.csv.gz"
            boc_gz = tmp_dir / "boc_yield_curves.csv.gz"
            if _download_one(
                wrangler_cmd,
                cwd,
                bucket_name,
                boc_key,
                boc_gz,
                allow_missing=True,
            ):
                boc_dst = cfg.bronze_dir / "manual" / "boc_yield_curves.csv"
                boc_raw_bytes = _gzip_decompress(boc_gz, boc_dst)
                downloaded.append(
                    {
                        "key": boc_key,
                        "compressed_bytes": boc_gz.stat().st_size,
                        "restored_bytes": boc_raw_bytes,
                    }
                )

        st_key = f"{clean_prefix}/r2_sync_state.json"
        sync_state = cfg.repo_root / "data" / f".r2_sync_{bucket_name}_v1.json"
        if _download_one(
            wrangler_cmd,
            cwd,
            bucket_name,
            st_key,
            sync_state,
            allow_missing=True,
        ):
            sz = sync_state.stat().st_size
            downloaded.append({"key": st_key, "compressed_bytes": sz, "restored_bytes": sz})

    return {
        "bucket": bucket_name,
        "prefix": clean_prefix,
        "objects": downloaded,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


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

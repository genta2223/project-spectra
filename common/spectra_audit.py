"""Project SPECTRA common audit, AST zero-assert verification, and deterministic JSON/JSONL utilities."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
MANIFEST_REL_PATHS = {
    "manifests/sprint01.sha256",
    "manifests/sprint01r_cpu.sha256",
    "manifests/sprint02_cpu.sha256",
    "manifests/sprint03_cpu.sha256",
    "manifests/sprint04_cpu.sha256",
    "manifests/sprint05_cpu.sha256",
    "manifests/sprint06_cpu.sha256",
    "manifests/sprint07_cpu.sha256",
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_zero_ast_asserts(py_paths: list[Path]) -> dict[str, Any]:
    """Scan Python files via AST to ensure zero `assert` statements exist across repository scripts."""
    counts: dict[str, int] = {}
    total_asserts = 0
    for path in py_paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        count = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        counts[path.as_posix()] = count
        total_asserts += count
    return {
        "total_asserts": total_asserts,
        "files_checked": len(py_paths),
        "per_file_asserts": counts,
        "passed": total_asserts == 0,
    }


def collect_tracked_files(repo_root: Path, manifest_rel_path: str = "manifests/sprint01r_cpu.sha256") -> list[Path]:
    """Collect all repository files deterministically, excluding git internals, venvs, caches, and manifests."""
    excluded_manifests = set(MANIFEST_REL_PATHS) | {manifest_rel_path.replace("\\", "/")}
    collected: list[Path] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        rel_posix = path.relative_to(repo_root).as_posix()
        if rel_posix in excluded_manifests:
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        collected.append(path)
    collected.sort(key=lambda p: p.relative_to(repo_root).as_posix())
    return collected


def generate_sha256_manifest(repo_root: Path, manifest_rel_path: str = "manifests/sprint01r_cpu.sha256") -> Path:
    """Generate SHA-256 manifest in standard `<sha256>  <rel_posix_path>` format."""
    files = collect_tracked_files(repo_root, manifest_rel_path=manifest_rel_path)
    lines = [f"{sha256_file(fp)}  {fp.relative_to(repo_root).as_posix()}" for fp in files]
    manifest_path = repo_root / manifest_rel_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return manifest_path


def verify_sha256_manifest(repo_root: Path, manifest_rel_path: str = "manifests/sprint01r_cpu.sha256") -> dict[str, Any]:
    """Verify every entry in the SHA-256 manifest and ensure zero unlisted or missing tracked files."""
    manifest_path = repo_root / manifest_rel_path
    if not manifest_path.exists():
        return {
            "passed": False,
            "total_entries": 0,
            "verified_entries": 0,
            "mismatches": ["Manifest missing"],
            "missing_files": [],
            "unlisted_files": [],
        }

    raw_lines = [
        ln.strip()
        for ln in manifest_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    mismatches: list[str] = []
    missing_files: list[str] = []
    listed_paths: set[str] = set()
    verified = 0

    for ln in raw_lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            mismatches.append(f"Malformed line: {ln}")
            continue
        exp_hash, rel_posix = parts
        listed_paths.add(rel_posix)
        target = repo_root / Path(rel_posix)
        if not target.exists():
            missing_files.append(rel_posix)
            continue
        act_hash = sha256_file(target)
        if act_hash != exp_hash:
            mismatches.append(f"{rel_posix}: expected {exp_hash}, got {act_hash}")
        else:
            verified += 1

    actual_files = {
        p.relative_to(repo_root).as_posix()
        for p in collect_tracked_files(repo_root, manifest_rel_path=manifest_rel_path)
    }
    unlisted = sorted(actual_files - listed_paths)
    passed = (
        len(raw_lines) > 0
        and verified == len(raw_lines)
        and not mismatches
        and not missing_files
        and not unlisted
    )
    return {
        "passed": passed,
        "total_entries": len(raw_lines),
        "verified_entries": verified,
        "mismatches": mismatches,
        "missing_files": missing_files,
        "unlisted_files": unlisted,
    }


def save_json(payload: dict[str, Any], path: Path) -> Path:
    """Write deterministic UTF-8 JSON with LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def upsert_anomaly_jsonl(jsonl_path: Path, entries: list[dict[str, Any]]) -> Path:
    """Idempotently upsert anomaly entries by `id` into `anomalies/anomaly_registry.jsonl`."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            aid = str(obj["id"])
            if aid not in by_id:
                ordered_ids.append(aid)
            by_id[aid] = obj

    for ent in entries:
        aid = str(ent["id"])
        if aid not in by_id:
            ordered_ids.append(aid)
        by_id[aid] = ent

    lines = [json.dumps(by_id[aid], ensure_ascii=False) for aid in ordered_ids]
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return jsonl_path

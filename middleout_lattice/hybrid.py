from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from .archive import BlockMeta, FileRecord, compress_file_bytes, decompress_file_bytes
from .fast_inference import FastCompressor

MAGIC = b"HYB1"
TEXT_EXTS = {
    ".txt",
    ".md",
    ".rst",
    ".json",
    ".csv",
    ".xml",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".sql",
    ".py",
    ".sh",
    ".log",
    ".svg",
}
BINARY_DOC_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".xls", ".doc", ".ppt", ".odt", ".ods", ".rtf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".heic"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar"}


@dataclass
class HybridFileRecord:
    path: str
    kind: str
    strategy: str
    original_bytes: int
    stored_bytes: int
    sha256: str
    storage_path: str
    model_ref: str | None = None
    neural_backend: str | None = None
    neural_context_len: int | None = None
    neural_chunk_size: int | None = None
    archive_record: dict[str, Any] | None = None


@dataclass
class HybridManifest:
    version: int
    root: str
    model_ref: str | None
    files: list[HybridFileRecord]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pack(header: dict[str, Any], payload: bytes) -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return MAGIC + len(header_bytes).to_bytes(8, "little") + header_bytes + payload


def _unpack(blob: bytes) -> tuple[dict[str, Any], bytes]:
    if not blob.startswith(MAGIC):
        raise ValueError("invalid hybrid archive")
    header_len = int.from_bytes(blob[len(MAGIC) : len(MAGIC) + 8], "little")
    start = len(MAGIC) + 8
    header = json.loads(blob[start : start + header_len].decode("utf-8"))
    payload = blob[start + header_len :]
    return header, payload


def _kind_from_name(name: str | None, data: bytes) -> str:
    suffix = Path(name or "").suffix.lower()
    head = data[:16]

    if head.startswith(b"%PDF") or suffix == ".pdf":
        return "pdf"
    if suffix in {".xlsx", ".xlsm", ".xls", ".ods", ".docx", ".pptx"} or head.startswith(b"PK\x03\x04"):
        if suffix in {".xlsx", ".xlsm", ".xls", ".ods"}:
            return "xlsx"
        return "office"
    if head.startswith(b"\x89PNG\r\n\x1a\n") or suffix in {".png"}:
        return "image"
    if head.startswith(b"\xff\xd8\xff") or suffix in {".jpg", ".jpeg"}:
        return "image"
    if head[:6] in {b"GIF87a", b"GIF89a"} or suffix == ".gif":
        return "image"
    if head[8:12] == b"WEBP" or suffix == ".webp":
        return "image"
    if suffix in VIDEO_EXTS or (len(data) >= 12 and data[4:8] == b"ftyp") or head.startswith(b"\x1aE\xdf\xa3"):
        return "video"
    if suffix in AUDIO_EXTS or (head.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WAVE"):
        return "audio"
    if suffix in ARCHIVE_EXTS or head.startswith(b"PK\x03\x04"):
        return "archive"
    if suffix in TEXT_EXTS:
        return "text"
    return "binary"


def _prefer_neural(kind: str) -> bool:
    return kind == "text"


def _archive_record_to_dict(record: FileRecord) -> dict[str, Any]:
    return {
        "path": record.path,
        "mode": record.mode,
        "original_bytes": record.original_bytes,
        "stored_bytes": record.stored_bytes,
        "sha256": record.sha256,
        "block_size": record.block_size,
        "storage_path": record.storage_path,
        "blocks": [asdict(block) for block in record.blocks],
    }


def _archive_record_from_dict(record: dict[str, Any]) -> FileRecord:
    return FileRecord(
        path=record["path"],
        mode=record["mode"],
        original_bytes=int(record["original_bytes"]),
        stored_bytes=int(record["stored_bytes"]),
        sha256=record["sha256"],
        block_size=int(record["block_size"]),
        storage_path=record["storage_path"],
        blocks=[BlockMeta(**block) for block in record["blocks"]],
    )


class HybridCompressor:
    def __init__(self, model_path: str | Path | None = None, device: str = "cpu"):
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self._fast: FastCompressor | None = None

    def _fast_compressor(self) -> FastCompressor:
        if self.model_path is None:
            raise ValueError("model_path is required for neural compression")
        if self._fast is None:
            self._fast = FastCompressor(self.model_path, backend="auto", device=self.device)
        return self._fast

    def compress_bytes(self, data: bytes, name: str | None = None) -> bytes:
        kind = _kind_from_name(name, data)
        archive_blob, archive_record = compress_file_bytes(data)

        use_neural = self.model_path is not None and _prefer_neural(kind) and len(data) >= 1024
        if use_neural:
            neural = self._fast_compressor().compress(data)
            if len(neural) <= len(archive_blob):
                header = {
                    "kind": kind,
                    "strategy": "neural",
                    "sha256": _sha256(data),
                    "size": len(data),
                    "name": name or "",
                    "model_ref": str(self.model_path),
                    "neural_backend": self._fast_compressor().backend,
                    "neural_context_len": self._fast_compressor().context_len,
                    "neural_chunk_size": self._fast_compressor().chunk_size,
                }
                return _pack(header, neural)

        header = {
            "kind": kind,
            "strategy": "archive",
            "sha256": _sha256(data),
            "size": len(data),
            "name": name or "",
            "archive_record": _archive_record_to_dict(archive_record),
        }
        return _pack(header, archive_blob)

    def decompress_bytes(self, blob: bytes, model_path: str | Path | None = None) -> bytes:
        header, payload = _unpack(blob)
        strategy = header["strategy"]
        if strategy == "archive":
            record = _archive_record_from_dict(header["archive_record"])
            data = decompress_file_bytes(payload, record)
        elif strategy == "neural":
            compressor = HybridCompressor(model_path or header.get("model_ref"), device=self.device)
            data = compressor._fast_compressor().decompress(payload)
        else:
            raise ValueError(f"unknown strategy: {strategy}")

        if _sha256(data) != header["sha256"]:
            raise ValueError("checksum mismatch")
        if len(data) != int(header["size"]):
            raise ValueError("size mismatch")
        return data

    def compress_path(self, source: Path, target_dir: Path) -> Path:
        data = source.read_bytes()
        blob = self.compress_bytes(data, name=source.name)
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / f"{source.name}.hyb"
        out.write_bytes(blob)
        return out

    def decompress_path(self, source: Path, target_path: Path) -> Path:
        data = self.decompress_bytes(source.read_bytes())
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(data)
        return target_path


class HybridStore:
    def __init__(self, manifest_path: Path, model_path: str | Path | None = None, device: str = "cpu"):
        self.manifest_path = manifest_path
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self.compressor = HybridCompressor(self.model_path, device=device)

    @classmethod
    def from_source(cls, source_dir: Path, target_dir: Path, model_path: str | Path | None = None, device: str = "cpu") -> "HybridStore":
        manifest_path = compress_directory(source_dir, target_dir, model_path=model_path, device=device)
        return cls(manifest_path, model_path=model_path, device=device)

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text())

    def files(self) -> list[Path]:
        return [Path(entry["path"]) for entry in self.manifest["files"]]

    def file_record(self, rel_path: str | Path) -> dict[str, Any]:
        rel = str(Path(rel_path))
        for entry in self.manifest["files"]:
            if entry["path"] == rel:
                return entry
        raise FileNotFoundError(rel)

    def read_bytes(self, rel_path: str | Path) -> bytes:
        entry = self.file_record(rel_path)
        stored = self.manifest_path.parent / entry["storage_path"]
        if entry["mode"] == "raw":
            data = stored.read_bytes()
        else:
            data = self.compressor.decompress_bytes(stored.read_bytes(), model_path=entry.get("model_ref"))
        if _sha256(data) != entry["sha256"]:
            raise ValueError(f"checksum mismatch for {rel_path}")
        return data

    def materialize(self, target_dir: Path, paths: list[str | Path] | None = None) -> Path:
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        if paths is None:
            for entry in self.manifest["files"]:
                rel = Path(entry["path"])
                out = target_dir / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(self.read_bytes(rel))
            return target_dir
        for rel_path in paths:
            rel = Path(rel_path)
            out = target_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.read_bytes(rel))
        return target_dir

    @contextmanager
    def open_materialized(self, paths: list[str | Path] | None = None) -> Iterator[Path]:
        tmp_dir = Path(tempfile.mkdtemp(prefix="middleout-hybrid-"))
        try:
            yield self.materialize(tmp_dir, paths=paths)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def summary(self) -> dict[str, Any]:
        files = self.manifest["files"]
        original_bytes = sum(int(entry["original_bytes"]) for entry in files)
        stored_bytes = sum(int(entry["stored_bytes"]) for entry in files)
        return {
            "files": len(files),
            "original_bytes": original_bytes,
            "stored_bytes": stored_bytes,
            "ratio": round(original_bytes / max(1, stored_bytes), 4),
            "model_ref": self.manifest.get("model_ref"),
        }


def compress_directory(source_dir: Path, target_dir: Path, model_path: str | Path | None = None, device: str = "cpu") -> Path:
    source_dir = source_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    compressor = HybridCompressor(model_path, device=device)
    manifest: dict[str, Any] = {"version": 1, "root": str(source_dir), "model_ref": str(model_path) if model_path else None, "files": []}

    for source in sorted(source_dir.rglob("*")):
        if not source.is_file():
            continue
        rel = source.relative_to(source_dir)
        data = source.read_bytes()
        blob = compressor.compress_bytes(data, name=source.name)
        header, payload = _unpack(blob)
        record = {
            "path": str(rel),
            "kind": header["kind"],
            "mode": header["strategy"],
            "original_bytes": len(data),
            "stored_bytes": len(blob),
            "sha256": header["sha256"],
            "storage_path": f"{rel}.hyb" if header["strategy"] != "raw" else str(rel),
            "model_ref": header.get("model_ref"),
        }
        if header["strategy"] == "archive":
            record["archive_record"] = header["archive_record"]
        if header["strategy"] == "raw":
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        else:
            dest = target_dir / f"{rel}.hyb"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        manifest["files"].append(record)

    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def decompress_directory(manifest_path: Path, target_dir: Path, model_path: str | Path | None = None, device: str = "cpu") -> Path:
    manifest = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent
    compressor = HybridCompressor(model_path or manifest.get("model_ref"), device=device)
    target_dir.mkdir(parents=True, exist_ok=True)

    for entry in manifest["files"]:
        rel = Path(entry["path"])
        stored = base_dir / entry["storage_path"]
        if entry["mode"] == "raw":
            data = stored.read_bytes()
        else:
            data = compressor.decompress_bytes(stored.read_bytes(), model_path=entry.get("model_ref"))
        out = target_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        if _sha256(data) != entry["sha256"]:
            raise ValueError(f"checksum mismatch for {rel}")

    return target_dir

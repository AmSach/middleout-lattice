from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .codec import compress_bytes, decompress_bytes

MAGIC = b"MOCS1"


@dataclass
class CorpusDictionaryEntry:
    index: int
    length: int
    sha256: str
    stored_size: int


@dataclass
class CorpusFileRecord:
    path: str
    mode: str
    atom_mode: str
    atom_size: int
    original_bytes: int
    stored_bytes: int
    sha256: str
    storage_path: str


@dataclass
class CorpusManifest:
    version: int
    root: str
    dictionary_path: str
    dictionary_entries: list[CorpusDictionaryEntry]
    files: list[CorpusFileRecord]


@dataclass
class CorpusStore:
    manifest_path: Path
    storage_root: Path
    source_root: Path

    @classmethod
    def from_source(cls, source_dir: Path, target_dir: Path) -> "CorpusStore":
        manifest_path = compress_corpus(source_dir, target_dir)
        return cls.from_manifest(manifest_path)

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "CorpusStore":
        manifest = json.loads(manifest_path.read_text())
        return cls(
            manifest_path=manifest_path,
            storage_root=manifest_path.parent,
            source_root=Path(manifest["root"]),
        )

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

    def summary(self) -> dict[str, Any]:
        manifest = self.manifest
        files = manifest["files"]
        original_bytes = sum(int(entry["original_bytes"]) for entry in files)
        stored_bytes = sum(int(entry["stored_bytes"]) for entry in files)
        raw_files = sum(1 for entry in files if entry["mode"] == "raw")
        return {
            "files": len(files),
            "raw_files": raw_files,
            "compressed_files": len(files) - raw_files,
            "original_bytes": original_bytes,
            "stored_bytes": stored_bytes,
            "ratio": round(original_bytes / max(1, stored_bytes), 4),
            "source_root": str(self.source_root),
        }

    def _dictionary_entries(self) -> list[bytes]:
        manifest = self.manifest
        stored = self.storage_root / manifest["dictionary_path"]
        packed = decompress_bytes(stored.read_bytes())
        entries_meta = manifest["dictionary_entries"]
        entries: list[bytes] = []
        cursor = 0
        for meta in entries_meta:
            length = int(meta["length"])
            chunk = packed[cursor : cursor + length]
            cursor += length
            if hashlib.sha256(chunk).hexdigest() != meta["sha256"]:
                raise ValueError("dictionary checksum mismatch")
            entries.append(chunk)
        if cursor != len(packed):
            raise ValueError("dictionary size mismatch")
        return entries

    def read_bytes(self, rel_path: str | Path) -> bytes:
        entry = self.file_record(rel_path)
        stored = self.storage_root / entry["storage_path"]
        if entry["mode"] == "raw":
            data = stored.read_bytes()
        else:
            payload = decompress_bytes(stored.read_bytes())
            data = _decode_token_stream(payload, self._dictionary_entries(), entry["atom_mode"], int(entry["atom_size"]))
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"checksum mismatch for {rel_path}")
        return data

    def materialize(self, target_dir: Path, paths: Iterable[str | Path] | None = None) -> Path:
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        if paths is None:
            decompress_corpus(self.manifest_path, target_dir)
            return target_dir
        for rel_path in paths:
            rel = Path(rel_path)
            out = target_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(self.read_bytes(rel))
        return target_dir

    def open_materialized(self, paths: Iterable[str | Path] | None = None):
        from contextlib import contextmanager
        import tempfile

        @contextmanager
        def _ctx():
            tmp_dir = Path(tempfile.mkdtemp(prefix="middleout-corpus-"))
            try:
                yield self.materialize(tmp_dir, paths=paths)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        return _ctx()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_probably_text(data: bytes) -> bool:
    if not data:
        return True
    if b"\x00" in data:
        return False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if not text:
        return True
    printable = 0
    for ch in text:
        if ch.isprintable() or ch in "\n\r\t":
            printable += 1
    return printable / max(1, len(text)) > 0.85


def _split_text_atoms(data: bytes) -> list[bytes]:
    return [chunk for chunk in data.splitlines(keepends=True)] or [data]


def _split_binary_atoms(data: bytes, atom_size: int) -> list[bytes]:
    return [data[i : i + atom_size] for i in range(0, len(data), atom_size)] or [data]


def _mode_atoms(data: bytes, mode: str) -> list[bytes]:
    if mode == "text-lines":
        return _split_text_atoms(data)
    if mode.startswith("binary-"):
        return _split_binary_atoms(data, int(mode.split("-", 1)[1]))
    raise ValueError(f"unknown atom mode: {mode}")


def _candidate_modes(data: bytes) -> list[tuple[str, int]]:
    if _is_probably_text(data):
        return [("text-lines", 0)]
    return [("binary-64", 64), ("binary-128", 128), ("binary-256", 256)]


def _varint_encode(value: int) -> bytes:
    if value < 0:
        raise ValueError("varint requires non-negative integer")
    out = bytearray()
    n = value
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _varint_decode(stream: bytes, cursor: int) -> tuple[int, int]:
    shift = 0
    value = 0
    while True:
        if cursor >= len(stream):
            raise ValueError("truncated varint")
        byte = stream[cursor]
        cursor += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, cursor
        shift += 7
        if shift > 63:
            raise ValueError("varint too large")


def _pack_tokens(tokens: list[tuple[str, bytes | int]]) -> bytes:
    out = bytearray()
    for kind, value in tokens:
        if kind == "literal":
            literal = value if isinstance(value, bytes) else bytes(value)
            out.append(0)
            out.extend(_varint_encode(len(literal)))
            out.extend(literal)
        elif kind == "ref":
            out.append(1)
            out.extend(_varint_encode(int(value)))
        else:
            raise ValueError(f"unknown token kind: {kind}")
    return bytes(out)


def _unpack_tokens(stream: bytes) -> list[tuple[str, bytes | int]]:
    tokens: list[tuple[str, bytes | int]] = []
    cursor = 0
    while cursor < len(stream):
        tag = stream[cursor]
        cursor += 1
        if tag == 0:
            length, cursor = _varint_decode(stream, cursor)
            literal = bytes(stream[cursor : cursor + length])
            cursor += length
            if len(literal) != length:
                raise ValueError("truncated literal token")
            tokens.append(("literal", literal))
        elif tag == 1:
            index, cursor = _varint_decode(stream, cursor)
            tokens.append(("ref", index))
        else:
            raise ValueError("invalid token tag")
    return tokens


def _build_dictionary(files: list[tuple[Path, bytes]]) -> list[bytes]:
    counts: dict[bytes, int] = {}
    lengths_seen: dict[int, int] = {}
    for _, data in files:
        for mode, _ in _candidate_modes(data):
            atoms = _mode_atoms(data, mode)
            for atom in atoms:
                if len(atom) < 8:
                    continue
                counts[atom] = counts.get(atom, 0) + 1
                lengths_seen[len(atom)] = lengths_seen.get(len(atom), 0) + 1

    scored: list[tuple[int, int, bytes]] = []
    for atom, count in counts.items():
        if count < 2:
            continue
        gain = (len(atom) - 4) * (count - 1)
        if gain <= 0:
            continue
        scored.append((gain, len(atom), atom))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    dictionary: list[bytes] = []
    used = 0
    seen = set()
    for gain, length, atom in scored:
        if atom in seen:
            continue
        if used + length > 1_048_576:
            break
        dictionary.append(atom)
        seen.add(atom)
        used += length
    return dictionary


def _encode_tokens_for_mode(data: bytes, dictionary_index: dict[bytes, int], mode: str) -> tuple[bytes, int, int]:
    atoms = _mode_atoms(data, mode)
    tokens: list[tuple[str, bytes | int]] = []
    literal_bytes = 0
    ref_count = 0
    for atom in atoms:
        index = dictionary_index.get(atom)
        if index is not None:
            tokens.append(("ref", index))
            ref_count += 1
        else:
            tokens.append(("literal", atom))
            literal_bytes += len(atom)
    packed = _pack_tokens(tokens)
    return packed, literal_bytes, ref_count


def _decode_token_stream(stream: bytes, dictionary: list[bytes], mode: str, atom_size: int) -> bytes:
    tokens = _unpack_tokens(stream)
    parts: list[bytes] = []
    for kind, value in tokens:
        if kind == "literal":
            parts.append(value if isinstance(value, bytes) else bytes(value))
        else:
            index = int(value)
            if index < 0 or index >= len(dictionary):
                raise ValueError("dictionary reference out of range")
            parts.append(dictionary[index])
    data = b"".join(parts)
    if mode == "text-lines":
        return data
    if mode.startswith("binary-"):
        expected = atom_size
        if expected <= 0:
            raise ValueError("invalid atom size")
        return data
    raise ValueError(f"unknown atom mode: {mode}")


def compress_corpus(source_dir: Path, target_dir: Path) -> Path:
    source_dir = source_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    files_data: list[tuple[Path, bytes]] = []
    for source in sorted(source_dir.rglob("*")):
        if source.is_file():
            files_data.append((source.relative_to(source_dir), source.read_bytes()))

    dictionary = _build_dictionary([(source_dir / rel, data) for rel, data in files_data])
    dictionary_index = {atom: index for index, atom in enumerate(dictionary)}
    dictionary_blob = b"".join(dictionary)
    dictionary_archive = compress_bytes(dictionary_blob)
    dictionary_path = target_dir / "dictionary.molm"
    dictionary_path.write_bytes(dictionary_archive.compressed_bytes)

    dictionary_entries: list[CorpusDictionaryEntry] = []
    cursor = 0
    for index, atom in enumerate(dictionary):
        dictionary_entries.append(
            CorpusDictionaryEntry(
                index=index,
                length=len(atom),
                sha256=_sha256(atom),
                stored_size=len(atom),
            )
        )
        cursor += len(atom)

    files: list[CorpusFileRecord] = []
    for rel, data in files_data:
        best = None
        for mode, atom_size in _candidate_modes(data):
            token_stream, literal_bytes, ref_count = _encode_tokens_for_mode(data, dictionary_index, mode)
            archive = compress_bytes(token_stream)
            stored = archive.compressed_bytes
            if best is None or len(stored) < best[0]:
                best = (
                    len(stored),
                    mode,
                    atom_size,
                    stored,
                    literal_bytes,
                    ref_count,
                )
        if best is None:
            continue
        stored_size, mode, atom_size, stored_blob, literal_bytes, ref_count = best
        raw_size = len(data)
        if stored_size >= raw_size:
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            files.append(
                CorpusFileRecord(
                    path=str(rel),
                    mode="raw",
                    atom_mode=mode,
                    atom_size=atom_size,
                    original_bytes=raw_size,
                    stored_bytes=raw_size,
                    sha256=_sha256(data),
                    storage_path=str(rel),
                )
            )
        else:
            dest = target_dir / f"{rel}.corpus"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(stored_blob)
            files.append(
                CorpusFileRecord(
                    path=str(rel),
                    mode="dictionary",
                    atom_mode=mode,
                    atom_size=atom_size,
                    original_bytes=raw_size,
                    stored_bytes=stored_size,
                    sha256=_sha256(data),
                    storage_path=f"{rel}.corpus",
                )
            )

    manifest = CorpusManifest(
        version=1,
        root=str(source_dir),
        dictionary_path="dictionary.molm",
        dictionary_entries=dictionary_entries,
        files=files,
    )
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": manifest.version,
                "root": manifest.root,
                "dictionary_path": manifest.dictionary_path,
                "dictionary_entries": [asdict(entry) for entry in manifest.dictionary_entries],
                "files": [asdict(record) for record in manifest.files],
            },
            indent=2,
        )
    )
    return manifest_path


def decompress_corpus(manifest_path: Path, target_dir: Path) -> Path:
    manifest = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    dict_blob = decompress_bytes((base_dir / manifest["dictionary_path"]).read_bytes())
    dictionary: list[bytes] = []
    cursor = 0
    for entry in manifest["dictionary_entries"]:
        length = int(entry["length"])
        chunk = dict_blob[cursor : cursor + length]
        cursor += length
        if _sha256(chunk) != entry["sha256"]:
            raise ValueError("dictionary checksum mismatch")
        dictionary.append(chunk)
    if cursor != len(dict_blob):
        raise ValueError("dictionary size mismatch")

    for entry in manifest["files"]:
        rel = Path(entry["path"])
        out = target_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if entry["mode"] == "raw":
            data = (base_dir / entry["storage_path"]).read_bytes()
        else:
            token_stream = decompress_bytes((base_dir / entry["storage_path"]).read_bytes())
            data = _decode_token_stream(token_stream, dictionary, entry["atom_mode"], int(entry["atom_size"]))
        if _sha256(data) != entry["sha256"]:
            raise ValueError(f"checksum mismatch for {rel}")
        out.write_bytes(data)
    return target_dir

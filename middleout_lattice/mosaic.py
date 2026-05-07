from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass
class MosaicMeta:
    word_size: int
    segment_size: int
    plane_order: list[int]
    order_mode: str
    residual_policy: str
    segment_transforms: list[list[str]]
    segment_lengths: list[list[int]]
    pad_len: int
    original_size: int
    word_count: int


def _xor_prefix(data: bytes) -> bytes:
    out = bytearray()
    prev = 0
    for value in data:
        out.append(value ^ prev)
        prev = value
    return bytes(out)


def _xor_restore(data: bytes) -> bytes:
    out = bytearray()
    prev = 0
    for value in data:
        original = value ^ prev
        out.append(original)
        prev = original
    return bytes(out)


def _delta_prefix(data: bytes) -> bytes:
    out = bytearray()
    prev = 0
    for value in data:
        out.append((value - prev) & 0xFF)
        prev = value
    return bytes(out)


def _delta_restore(data: bytes) -> bytes:
    out = bytearray()
    prev = 0
    for value in data:
        original = (prev + value) & 0xFF
        out.append(original)
        prev = original
    return bytes(out)


def _rle_encode(data: bytes) -> bytes:
    out = bytearray()
    literal = bytearray()
    i = 0

    def flush_literal() -> None:
        if not literal:
            return
        out.append(0)
        out.extend(len(literal).to_bytes(2, "little"))
        out.extend(literal)
        literal.clear()

    while i < len(data):
        value = data[i]
        run_len = 1
        while i + run_len < len(data) and data[i + run_len] == value and run_len < 65535:
            run_len += 1
        if run_len >= 4:
            flush_literal()
            out.append(1)
            out.extend(run_len.to_bytes(2, "little"))
            out.append(value)
            i += run_len
        else:
            literal.append(value)
            i += 1
            if len(literal) == 65535:
                flush_literal()

    flush_literal()
    return bytes(out)


def _rle_restore(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        marker = data[i]
        if i + 3 > len(data):
            raise ValueError("invalid rle stream")
        length = int.from_bytes(data[i + 1 : i + 3], "little")
        i += 3
        if marker == 0:
            out.extend(data[i : i + length])
            i += length
        elif marker == 1:
            if i >= len(data):
                raise ValueError("invalid rle stream")
            out.extend([data[i]] * length)
            i += 1
        else:
            raise ValueError("invalid rle marker")
    return bytes(out)


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for value in data:
        counts[value] += 1
    total = len(data)
    entropy = 0.0
    for count in counts:
        if count:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


def _build_words(data: bytes, word_size: int) -> tuple[list[bytes], int]:
    pad_len = (-len(data)) % word_size
    padded = data + (b"\x00" * pad_len)
    word_count = len(padded) // word_size
    words = [padded[i * word_size : (i + 1) * word_size] for i in range(word_count)]
    return words, pad_len


def _resolve_plane_order(words: list[bytes], word_size: int, order_mode: str) -> list[int]:
    if order_mode == "natural":
        return list(range(word_size))
    if order_mode == "reversed":
        return list(reversed(range(word_size)))

    plane_scores: list[tuple[float, int]] = []
    for plane_index in range(word_size):
        plane = bytes(word[plane_index] for word in words)
        plane_scores.append((_entropy(plane), plane_index))

    if order_mode == "entropy":
        plane_scores.sort(key=lambda item: (item[0], item[1]))
    elif order_mode == "reverse_entropy":
        plane_scores.sort(key=lambda item: (item[0], item[1]), reverse=True)
    else:
        raise ValueError("order_mode must be one of natural, reversed, entropy, reverse_entropy")
    return [plane_index for _, plane_index in plane_scores]


def _apply_residual(data: bytes, residual: str) -> bytes:
    if residual == "none":
        return data
    if residual == "xor":
        return _xor_prefix(data)
    if residual == "delta":
        return _delta_prefix(data)
    if residual == "rle":
        return _rle_encode(data)
    raise ValueError("residual must be 'none', 'xor', 'delta', or 'rle'")


def _restore_residual(data: bytes, residual: str) -> bytes:
    if residual == "none":
        return data
    if residual == "xor":
        return _xor_restore(data)
    if residual == "delta":
        return _delta_restore(data)
    if residual == "rle":
        return _rle_restore(data)
    raise ValueError("residual must be 'none', 'xor', 'delta', or 'rle'")


def _choose_segment_transform(segment: bytes, residual_policy: str) -> tuple[bytes, str]:
    if residual_policy in {"none", "xor", "delta", "rle"}:
        return _apply_residual(segment, residual_policy), residual_policy

    candidates = [
        (segment, "none"),
        (_xor_prefix(segment), "xor"),
        (_delta_prefix(segment), "delta"),
        (_rle_encode(segment), "rle"),
    ]
    priority = {"rle": 0, "delta": 1, "xor": 2, "none": 3}
    return min(candidates, key=lambda item: (len(item[0]), priority[item[1]]))


def mosaic_encode(
    data: bytes,
    word_size: int,
    plane_order: Iterable[int] | None = None,
    residual: str = "auto",
    segment_size: int = 128,
    order_mode: str = "entropy",
) -> tuple[bytes, MosaicMeta]:
    if word_size < 2:
        raise ValueError("word_size must be at least 2")
    if segment_size < 1:
        raise ValueError("segment_size must be at least 1")

    words, pad_len = _build_words(data, word_size)
    if plane_order is None:
        plane_order = _resolve_plane_order(words, word_size, order_mode)
    else:
        plane_order = list(plane_order)
        if sorted(plane_order) != list(range(word_size)):
            raise ValueError("plane_order must be a permutation of word positions")
        order_mode = "custom"

    stream = bytearray()
    segment_transforms: list[list[str]] = []
    segment_lengths: list[list[int]] = []

    for plane_index in plane_order:
        plane = bytes(word[plane_index] for word in words)
        transforms_for_plane: list[str] = []
        lengths_for_plane: list[int] = []
        for offset in range(0, len(plane), segment_size):
            segment = plane[offset : offset + segment_size]
            encoded, transform_name = _choose_segment_transform(segment, residual)
            transforms_for_plane.append(transform_name)
            lengths_for_plane.append(len(encoded))
            stream.extend(encoded)
        segment_transforms.append(transforms_for_plane)
        segment_lengths.append(lengths_for_plane)

    meta = MosaicMeta(
        word_size=word_size,
        segment_size=segment_size,
        plane_order=plane_order,
        order_mode=order_mode,
        residual_policy=residual,
        segment_transforms=segment_transforms,
        segment_lengths=segment_lengths,
        pad_len=pad_len,
        original_size=len(data),
        word_count=len(words),
    )
    return bytes(stream), meta


def mosaic_decode(stream: bytes, meta: MosaicMeta | dict[str, Any]) -> bytes:
    if isinstance(meta, dict):
        meta = MosaicMeta(
            word_size=int(meta["word_size"]),
            segment_size=int(meta.get("segment_size", 128)),
            plane_order=[int(x) for x in meta["plane_order"]],
            order_mode=str(meta.get("order_mode", "custom")),
            residual_policy=str(meta.get("residual_policy", meta.get("residual", "auto"))),
            segment_transforms=[[str(x) for x in plane] for plane in meta.get("segment_transforms", [])],
            segment_lengths=[[int(x) for x in plane] for plane in meta.get("segment_lengths", [])],
            pad_len=int(meta["pad_len"]),
            original_size=int(meta["original_size"]),
            word_count=int(meta["word_count"]),
        )

    if meta.word_size < 2:
        raise ValueError("word_size must be at least 2")
    if len(meta.plane_order) != len(meta.segment_transforms) or len(meta.plane_order) != len(meta.segment_lengths):
        raise ValueError("mosaic metadata is inconsistent")

    offset = 0
    planes: dict[int, bytes] = {}
    for plane_index, transforms, lengths in zip(meta.plane_order, meta.segment_transforms, meta.segment_lengths):
        if len(transforms) != len(lengths):
            raise ValueError("mosaic segment metadata is inconsistent")
        parts: list[bytes] = []
        for transform_name, length in zip(transforms, lengths):
            chunk = bytes(stream[offset : offset + length])
            offset += length
            parts.append(_restore_residual(chunk, transform_name))
        plane = b"".join(parts)
        if len(plane) != meta.word_count:
            raise ValueError("mosaic plane length mismatch")
        planes[plane_index] = plane

    if offset != len(stream):
        raise ValueError("mosaic stream length mismatch")

    words = [bytearray(meta.word_size) for _ in range(meta.word_count)]
    for plane_index, plane in planes.items():
        for i, value in enumerate(plane):
            words[i][plane_index] = value

    padded = b"".join(bytes(word) for word in words)
    return padded[: meta.original_size]


def mosaic_candidates(data: bytes) -> list[tuple[bytes, MosaicMeta]]:
    candidates: list[tuple[bytes, MosaicMeta]] = []
    if len(data) < 4:
        return candidates

    word_sizes = (2, 4, 8, 16)
    segment_sizes = (32, 64, 128, 256)
    order_modes = ("entropy", "reversed", "natural")

    for word_size in word_sizes:
        if len(data) < word_size * 2:
            continue
        for segment_size in segment_sizes:
            if segment_size < 1:
                continue
            for order_mode in order_modes:
                encoded, meta = mosaic_encode(
                    data,
                    word_size=word_size,
                    plane_order=None,
                    residual="auto",
                    segment_size=segment_size,
                    order_mode=order_mode,
                )
                candidates.append((encoded, meta))
    return candidates

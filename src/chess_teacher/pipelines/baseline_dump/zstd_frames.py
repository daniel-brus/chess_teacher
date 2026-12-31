"""Split a concatenated zstd stream into complete frames.

Lichess monthly dumps are a sequence of skippable and data frames. Each complete
frame can be decompressed on its own, so a dropped HTTP range can resume at the
next unread frame without saving the dump.
"""

from __future__ import annotations

_ZSTD_MAGIC = 0xFD2FB528
_SKIPPABLE_MAGIC_MIN = 0x184D2A50
_SKIPPABLE_MAGIC_MAX = 0x184D2A5F


def next_zstd_frame_end(data: bytes | bytearray, offset: int = 0) -> int | None:
    """Return the end offset of the frame starting at ``offset``.

    ``None`` means the buffer does not yet contain a complete frame.
    """
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if offset + 4 > len(data):
        return None
    magic = int.from_bytes(data[offset : offset + 4], "little")
    if _SKIPPABLE_MAGIC_MIN <= magic <= _SKIPPABLE_MAGIC_MAX:
        if offset + 8 > len(data):
            return None
        size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        end = offset + 8 + size
        if end > len(data):
            return None
        return end
    if magic != _ZSTD_MAGIC:
        raise ValueError(f"invalid zstd frame magic at offset {offset}")
    return _data_frame_end(data, offset)


def pop_complete_zstd_frame(buffer: bytearray) -> bytes | None:
    """Remove and return the next complete frame, or ``None`` if it is incomplete."""
    end = next_zstd_frame_end(buffer, 0)
    if end is None:
        return None
    frame = bytes(buffer[:end])
    del buffer[:end]
    return frame


def pop_complete_zstd_frames(buffer: bytearray) -> list[bytes]:
    """Remove and return every complete frame at the front of ``buffer``."""
    frames: list[bytes] = []
    while True:
        frame = pop_complete_zstd_frame(buffer)
        if frame is None:
            return frames
        frames.append(frame)


def _data_frame_end(data: bytes | bytearray, offset: int) -> int | None:
    cursor = offset + 4
    if cursor >= len(data):
        return None
    descriptor = data[cursor]
    cursor += 1
    dict_id_flag = descriptor & 0b11
    checksum_flag = (descriptor >> 2) & 0b1
    single_segment = (descriptor >> 5) & 0b1
    content_size_flag = descriptor >> 6
    if not single_segment:
        cursor += 1
    cursor += (0, 1, 2, 4)[dict_id_flag]
    if content_size_flag == 0:
        cursor += 1 if single_segment else 0
    else:
        cursor += (0, 2, 4, 8)[content_size_flag]
    if cursor > len(data):
        return None
    while True:
        if cursor + 3 > len(data):
            return None
        block_header = int.from_bytes(data[cursor : cursor + 3], "little")
        cursor += 3
        last_block = block_header & 1
        block_type = (block_header >> 1) & 0b11
        block_size = block_header >> 3
        if block_type == 1:
            cursor += 1
        elif block_type in {0, 2}:
            cursor += block_size
        else:
            raise ValueError(f"reserved zstd block type at offset {cursor}")
        if cursor > len(data):
            return None
        if last_block:
            break
    if checksum_flag:
        cursor += 4
    if cursor > len(data):
        return None
    return cursor

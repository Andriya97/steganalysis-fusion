"""Framed UTF-8 messages for the project's sequential spatial-LSB demo."""
from __future__ import annotations

import numpy as np

_MAGIC = b"STEGTXT1"
_HEADER_SIZE = len(_MAGIC) + 4


def encode_text_message(image: np.ndarray, message: str) -> np.ndarray:
    """Embed a UTF-8 message in sequential pixel LSBs; returns a grayscale copy."""
    gray = np.asarray(image, dtype=np.uint8)
    if gray.ndim != 2:
        raise ValueError("Expected a two-dimensional grayscale image")
    payload = message.encode("utf-8")
    frame = _MAGIC + len(payload).to_bytes(4, "big") + payload
    bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8), bitorder="big")
    if bits.size > gray.size:
        max_bytes = max(0, (gray.size // 8) - _HEADER_SIZE)
        raise ValueError(f"Message is too long for this image. Approximate maximum: {max_bytes} UTF-8 bytes.")
    flat = gray.ravel().copy()
    flat[:bits.size] = (flat[:bits.size] & np.uint8(0xFE)) | bits
    return flat.reshape(gray.shape)


def decode_text_message(image: np.ndarray) -> str:
    """Recover a framed UTF-8 message from a compatible sequential-LSB image."""
    gray = np.asarray(image, dtype=np.uint8)
    if gray.ndim != 2:
        raise ValueError("Expected a two-dimensional grayscale image")
    if gray.size < _HEADER_SIZE * 8:
        raise ValueError("Image is too small to contain a project message")
    flat = gray.ravel()
    header_bits = (flat[:_HEADER_SIZE * 8] & 1).astype(np.uint8)
    header = np.packbits(header_bits, bitorder="big").tobytes()
    if header[:len(_MAGIC)] != _MAGIC:
        raise ValueError("No compatible text message found. Use a PNG created by this project's Hide message tool.")
    length = int.from_bytes(header[len(_MAGIC):_HEADER_SIZE], "big")
    end = (_HEADER_SIZE + length) * 8
    if end > flat.size:
        raise ValueError("Message frame is incomplete or the image was modified")
    data_bits = (flat[_HEADER_SIZE * 8:end] & 1).astype(np.uint8)
    try:
        return np.packbits(data_bits, bitorder="big").tobytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Recovered payload is not valid UTF-8; the image may have been modified") from exc

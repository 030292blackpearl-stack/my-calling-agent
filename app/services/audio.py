"""Pure-Python G.711 u-law <-> PCM16 audio conversion and resampling for Twilio <-> Gemini Live."""

import struct


def _build_ulaw_decode_table() -> list[int]:
    table: list[int] = []
    for byte in range(256):
        u = (~byte) & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        table.append(-sample if sign else sample)
    return table


_ULAW_DECODE_TABLE = _build_ulaw_decode_table()


def ulaw_to_pcm16(ulaw_bytes: bytes) -> bytes:
    """Decode 8-bit G.711 u-law bytes into signed 16-bit little-endian PCM."""
    samples = [_ULAW_DECODE_TABLE[b] for b in ulaw_bytes]
    return struct.pack(f"<{len(samples)}h", *samples)


def _encode_ulaw_sample(sample: int) -> int:
    bias = 0x84
    clip = 32635
    sign = 0x80 if sample < 0 else 0
    if sample < 0:
        sample = -sample
    if sample > clip:
        sample = clip
    sample += bias

    exponent = 7
    mask = 0x4000
    while exponent > 0 and not (sample & mask):
        exponent -= 1
        mask >>= 1

    mantissa = (sample >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa)) & 0xFF


def pcm16_to_ulaw(pcm_bytes: bytes) -> bytes:
    """Encode signed 16-bit little-endian PCM into 8-bit G.711 u-law bytes."""
    count = len(pcm_bytes) // 2
    if count == 0:
        return b""
    samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
    return bytes(_encode_ulaw_sample(s) for s in samples)


def upsample_8k_to_16k(pcm_8k: bytes) -> bytes:
    """Upsample 8kHz PCM16 to 16kHz PCM16 using linear interpolation (2x)."""
    count = len(pcm_8k) // 2
    if count == 0:
        return b""
    samples = struct.unpack(f"<{count}h", pcm_8k[: count * 2])
    out: list[int] = []
    for i in range(count - 1):
        s0 = samples[i]
        s1 = samples[i + 1]
        out.append(s0)
        out.append((s0 + s1) // 2)
    out.append(samples[-1])
    out.append(samples[-1])
    return struct.pack(f"<{len(out)}h", *out)


def downsample_24k_to_8k(pcm_24k: bytes) -> bytes:
    """Downsample 24kHz PCM16 to 8kHz PCM16 by averaging 3-sample windows (3x)."""
    count = len(pcm_24k) // 2
    usable = (count // 3) * 3
    if usable == 0:
        return b""
    samples = struct.unpack(f"<{usable}h", pcm_24k[: usable * 2])
    out = [(samples[i] + samples[i + 1] + samples[i + 2]) // 3 for i in range(0, usable, 3)]
    return struct.pack(f"<{len(out)}h", *out)

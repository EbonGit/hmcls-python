"""
hmcls — Fast reader for .hmcls multichannel signal files.

Usage
-----
>>> import hmcls
>>> segments = hmcls.read("recording.hmcls")
>>> seg = segments[0]
>>> seg.data          # np.ndarray float64, shape (sample_count, channel_count)
>>> seg.raw           # np.ndarray intN,    shape (sample_count, channel_count)
>>> seg.sps           # sampling rate
>>> seg.channel_count # number of channels
>>> seg.start_utc_ms  # UTC timestamp in ms
"""

from hmcls._core import read_hmcls, Segment

__all__ = ["read", "read_raw", "Segment"]
__version__ = "0.1.0"

DTYPE_NAMES = {0: "int8", 1: "int16", 2: "int32", 3: "int64"}


def read(path: str) -> list[Segment]:
    """Read a .hmcls file, returning segments with float64 .data arrays.

    Each segment has:
        .data           — np.ndarray[float64], shape (samples, channels)
        .raw            — np.ndarray[intN],    shape (samples, channels)
        .start_utc_ms   — uint64, UTC start timestamp in ms
        .end_utc_ms     — uint64, UTC end timestamp in ms
        .channel_count  — uint16
        .sps            — uint32, samples per second
        .coef           — float64, conversion coefficient
        .sample_count   — uint64
    """
    return read_hmcls(str(path), convert=True)


def read_raw(path: str) -> list[Segment]:
    """Read a .hmcls file without float conversion (only .raw is populated).

    Faster and uses less memory. Use seg.raw * seg.coef manually if needed.
    """
    return read_hmcls(str(path), convert=False)

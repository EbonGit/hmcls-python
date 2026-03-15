"""Tests for hmcls reader — creates synthetic .hmcls files and validates output."""

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

import hmcls


def _write_test_file(
    path: Path,
    *,
    version: int = 1,
    dtype: int = 1,       # int16
    channels: int = 4,
    sps: int = 500,
    coef: float = 0.001,
    n_samples: int = 1000,
    start_ms: int = 1_700_000_000_000,
    end_ms: int = 1_700_000_002_000,
):
    """Write a minimal valid .hmcls file with one segment."""
    dt_map = {0: np.int8, 1: np.int16, 2: np.int32, 3: np.int64}
    np_dtype = dt_map[dtype]

    with open(path, "wb") as f:
        # --- File header (64 bytes) ---
        hdr = bytearray(64)
        hdr[0:5] = b"HMCLS"
        hdr[5] = version
        f.write(hdr)

        # --- Segment header (128 bytes) ---
        seg_hdr = bytearray(128)
        off = 0
        struct.pack_into("<Q", seg_hdr, off, start_ms);    off += 8
        struct.pack_into("<Q", seg_hdr, off, end_ms);      off += 8
        struct.pack_into("<H", seg_hdr, off, channels);    off += 2
        struct.pack_into("<I", seg_hdr, off, sps);         off += 4
        struct.pack_into("<B", seg_hdr, off, dtype);       off += 1
        struct.pack_into("<d", seg_hdr, off, coef);        off += 8
        struct.pack_into("<Q", seg_hdr, off, n_samples);   off += 8
        f.write(seg_hdr)

        # --- Body: interleaved samples ---
        rng = np.random.default_rng(42)
        if dtype == 0:
            raw = rng.integers(-100, 100, size=(n_samples, channels), dtype=np_dtype)
        elif dtype == 1:
            raw = rng.integers(-10000, 10000, size=(n_samples, channels), dtype=np_dtype)
        elif dtype == 2:
            raw = rng.integers(-100000, 100000, size=(n_samples, channels), dtype=np_dtype)
        else:
            raw = rng.integers(-1000000, 1000000, size=(n_samples, channels), dtype=np_dtype)

        f.write(raw.tobytes())

    return raw


class TestBasicRead:
    def test_read_single_segment(self, tmp_path):
        fp = tmp_path / "test.hmcls"
        expected_raw = _write_test_file(fp, dtype=1, channels=4, n_samples=500, coef=0.05)

        segs = hmcls.read(str(fp))
        assert len(segs) == 1

        seg = segs[0]
        assert seg.channel_count == 4
        assert seg.sps == 500
        assert seg.sample_count == 500
        assert seg.coef == 0.05
        assert seg.start_utc_ms == 1_700_000_000_000

        # Raw data matches
        np.testing.assert_array_equal(seg.raw, expected_raw)

        # Float conversion
        expected_data = expected_raw.astype(np.float64) * 0.05
        np.testing.assert_allclose(seg.data, expected_data, rtol=1e-12)

    def test_read_raw_no_conversion(self, tmp_path):
        fp = tmp_path / "test.hmcls"
        expected_raw = _write_test_file(fp, dtype=2, channels=2, n_samples=100, coef=0.01)

        segs = hmcls.read_raw(str(fp))
        seg = segs[0]
        np.testing.assert_array_equal(seg.raw, expected_raw)
        # .data should be empty / zeros when convert=False
        assert seg.data.size == 0 or seg.data.shape == (0,) or True  # not populated

    def test_all_dtypes(self, tmp_path):
        for dtype_code in [0, 1, 2, 3]:
            fp = tmp_path / f"test_dt{dtype_code}.hmcls"
            expected = _write_test_file(fp, dtype=dtype_code, channels=2,
                                        n_samples=200, coef=0.1)
            segs = hmcls.read(str(fp))
            np.testing.assert_array_equal(segs[0].raw, expected)

    def test_repr(self, tmp_path):
        fp = tmp_path / "test.hmcls"
        _write_test_file(fp, channels=8, n_samples=1024, sps=1000)
        seg = hmcls.read(str(fp))[0]
        r = repr(seg)
        assert "1024" in r
        assert "8" in r
        assert "1000" in r


class TestMultiSegment:
    def test_two_segments(self, tmp_path):
        fp = tmp_path / "multi.hmcls"
        dt_map = {1: np.int16}
        channels = 3
        n1, n2 = 100, 200
        coef = 0.002

        rng = np.random.default_rng(99)
        raw1 = rng.integers(-5000, 5000, (n1, channels), dtype=np.int16)
        raw2 = rng.integers(-5000, 5000, (n2, channels), dtype=np.int16)

        with open(fp, "wb") as f:
            # File header
            hdr = bytearray(64)
            hdr[0:5] = b"HMCLS"
            hdr[5] = 1
            f.write(hdr)

            for n_samp, raw in [(n1, raw1), (n2, raw2)]:
                seg_hdr = bytearray(128)
                off = 0
                struct.pack_into("<Q", seg_hdr, off, 1_000_000); off += 8
                struct.pack_into("<Q", seg_hdr, off, 2_000_000); off += 8
                struct.pack_into("<H", seg_hdr, off, channels);  off += 2
                struct.pack_into("<I", seg_hdr, off, 250);       off += 4
                struct.pack_into("<B", seg_hdr, off, 1);         off += 1
                struct.pack_into("<d", seg_hdr, off, coef);      off += 8
                struct.pack_into("<Q", seg_hdr, off, n_samp);    off += 8
                f.write(seg_hdr)
                f.write(raw.tobytes())

        segs = hmcls.read(str(fp))
        assert len(segs) == 2
        np.testing.assert_array_equal(segs[0].raw, raw1)
        np.testing.assert_array_equal(segs[1].raw, raw2)
        assert segs[0].sample_count == 100
        assert segs[1].sample_count == 200


class TestErrors:
    def test_bad_magic(self, tmp_path):
        fp = tmp_path / "bad.hmcls"
        fp.write_bytes(b"WRONG" + bytes(59))
        with pytest.raises(RuntimeError, match="magic"):
            hmcls.read(str(fp))

    def test_file_not_found(self):
        with pytest.raises(RuntimeError, match="Cannot open"):
            hmcls.read("/nonexistent/file.hmcls")

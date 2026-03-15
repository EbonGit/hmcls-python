# hmcls

Fast C++ reader for `.hmcls` multichannel signal files, with zero-copy NumPy integration.

## Install

```bash
pip install .
```

Requires: Python ≥ 3.9, NumPy ≥ 1.24, a C++17 compiler.

## Usage

```python
import hmcls

# Read with automatic float64 conversion
segments = hmcls.read("recording.hmcls")
seg = segments[0]

seg.data            # np.ndarray float64, shape (sample_count, channel_count)
seg.raw             # np.ndarray intN,    shape (sample_count, channel_count)
seg.sps             # sampling rate (Hz)
seg.channel_count   # number of channels
seg.coef            # float = raw * coef
seg.start_utc_ms    # UTC start timestamp (ms)
seg.end_utc_ms      # UTC end timestamp (ms)
seg.sample_count    # samples per channel

# Read without float conversion (faster, less RAM)
segments = hmcls.read_raw("recording.hmcls")
data = segments[0].raw * segments[0].coef   # manual conversion
```

## File format

| Section | Size | Content |
|---|---|---|
| File header | 64 B | `HMCLS` magic + version + padding |
| Segment header | 128 B | timestamps, channels, SPS, dtype, coef, sample_count |
| Segment body | variable | interleaved frames `[f0_ch0, f0_ch1, ..., f1_ch0, ...]` |

Multiple segments per file are supported (sequential recording blocks).

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```

/**
 * hmcls._core — C++ reader for .hmcls multichannel signal files.
 *
 * File layout:
 *   [File Header: 64 bytes]
 *     - magic    : 5 bytes "HMCLS"
 *     - version  : 1 byte  (u8)
 *     - padding  : 58 bytes (reserved)
 *
 *   [Segment Header: 128 bytes]  (repeated per segment)
 *     - start_utc_ms   : u64
 *     - end_utc_ms     : u64
 *     - channel_count  : u16
 *     - sps            : u32
 *     - dtype          : u8   (0=i8, 1=i16, 2=i32, 3=i64)
 *     - coef           : f64
 *     - sample_count   : u64
 *     - padding        : rest up to 128 bytes
 *
 *   [Segment Body]
 *     - interleaved frames: [f0_ch0, f0_ch1, ..., f1_ch0, ...]
 *     - element type determined by dtype field
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

static constexpr size_t FILE_HEADER_SIZE = 64;
static constexpr size_t SEGMENT_HEADER_SIZE = 128;
static constexpr char   MAGIC[5] = {'H', 'M', 'C', 'L', 'S'};
static constexpr uint8_t SUPPORTED_VERSION = 1;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static size_t dtype_byte_size(uint8_t dtype) {
    switch (dtype) {
        case 0: return 1;  // int8
        case 1: return 2;  // int16
        case 2: return 4;  // int32
        case 3: return 8;  // int64
        default:
            throw std::runtime_error("Unknown dtype: " + std::to_string(dtype));
    }
}

static py::dtype dtype_to_numpy(uint8_t dtype) {
    switch (dtype) {
        case 0: return py::dtype::of<int8_t>();
        case 1: return py::dtype::of<int16_t>();
        case 2: return py::dtype::of<int32_t>();
        case 3: return py::dtype::of<int64_t>();
        default:
            throw std::runtime_error("Unknown dtype: " + std::to_string(dtype));
    }
}

// ---------------------------------------------------------------------------
// SegmentHeader
// ---------------------------------------------------------------------------

struct SegmentHeader {
    uint64_t start_utc_ms;
    uint64_t end_utc_ms;
    uint16_t channel_count;
    uint32_t sps;
    uint8_t  dtype;
    double   coef;
    uint64_t sample_count;
};

static SegmentHeader read_segment_header(std::ifstream& f) {
    char buf[SEGMENT_HEADER_SIZE];
    f.read(buf, SEGMENT_HEADER_SIZE);
    if (!f) throw std::runtime_error("Unexpected EOF reading segment header");

    SegmentHeader h{};
    size_t off = 0;

    std::memcpy(&h.start_utc_ms,  buf + off, 8); off += 8;
    std::memcpy(&h.end_utc_ms,    buf + off, 8); off += 8;
    std::memcpy(&h.channel_count, buf + off, 2); off += 2;
    std::memcpy(&h.sps,           buf + off, 4); off += 4;
    std::memcpy(&h.dtype,         buf + off, 1); off += 1;
    std::memcpy(&h.coef,          buf + off, 8); off += 8;
    std::memcpy(&h.sample_count,  buf + off, 8); off += 8;
    // rest is padding — ignored

    return h;
}

// ---------------------------------------------------------------------------
// Segment (Python-visible object)
// ---------------------------------------------------------------------------

struct Segment {
    uint64_t start_utc_ms;
    uint64_t end_utc_ms;
    uint16_t channel_count;
    uint32_t sps;
    uint8_t  dtype;
    double   coef;
    uint64_t sample_count;

    // Raw integer data as numpy array, shape (sample_count, channel_count)
    py::array raw;
    // Float64 data = raw * coef, same shape
    py::array_t<double> data;
};

// ---------------------------------------------------------------------------
// Core read function
// ---------------------------------------------------------------------------

static std::vector<Segment> read_hmcls(const std::string& path, bool convert) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);

    // --- File header ---
    char file_hdr[FILE_HEADER_SIZE];
    f.read(file_hdr, FILE_HEADER_SIZE);
    if (!f) throw std::runtime_error("File too short for header");

    if (std::memcmp(file_hdr, MAGIC, 5) != 0)
        throw std::runtime_error("Invalid magic bytes — not a .hmcls file");

    uint8_t version = static_cast<uint8_t>(file_hdr[5]);
    if (version > SUPPORTED_VERSION)
        throw std::runtime_error(
            "Unsupported version " + std::to_string(version) +
            " (max supported: " + std::to_string(SUPPORTED_VERSION) + ")");

    // --- Read segments ---
    std::vector<Segment> segments;

    while (f.peek() != EOF) {
        SegmentHeader h = read_segment_header(f);

        size_t elem_size = dtype_byte_size(h.dtype);
        size_t total_elems = static_cast<size_t>(h.sample_count) *
                             static_cast<size_t>(h.channel_count);
        size_t body_bytes = total_elems * elem_size;

        // Allocate raw numpy array
        py::dtype np_dtype = dtype_to_numpy(h.dtype);
        py::array raw(np_dtype,
                      {static_cast<py::ssize_t>(h.sample_count),
                       static_cast<py::ssize_t>(h.channel_count)});

        // Read body directly into numpy buffer
        f.read(static_cast<char*>(raw.mutable_data()), body_bytes);
        if (!f)
            throw std::runtime_error("Unexpected EOF reading segment body");

        // Build segment
        Segment seg;
        seg.start_utc_ms  = h.start_utc_ms;
        seg.end_utc_ms    = h.end_utc_ms;
        seg.channel_count  = h.channel_count;
        seg.sps            = h.sps;
        seg.dtype          = h.dtype;
        seg.coef           = h.coef;
        seg.sample_count   = h.sample_count;
        seg.raw            = raw;

        if (convert) {
            // Compute float64 data = raw * coef
            py::ssize_t rows = static_cast<py::ssize_t>(h.sample_count);
            py::ssize_t cols = static_cast<py::ssize_t>(h.channel_count);
            py::array_t<double> data({rows, cols});
            auto d = data.mutable_unchecked<2>();

            // Generic conversion via casting to int64
            switch (h.dtype) {
                case 0: {
                    auto r = py::array_t<int8_t>(raw).unchecked<2>();
                    for (py::ssize_t i = 0; i < rows; ++i)
                        for (py::ssize_t j = 0; j < cols; ++j)
                            d(i, j) = static_cast<double>(r(i, j)) * h.coef;
                    break;
                }
                case 1: {
                    auto r = py::array_t<int16_t>(raw).unchecked<2>();
                    for (py::ssize_t i = 0; i < rows; ++i)
                        for (py::ssize_t j = 0; j < cols; ++j)
                            d(i, j) = static_cast<double>(r(i, j)) * h.coef;
                    break;
                }
                case 2: {
                    auto r = py::array_t<int32_t>(raw).unchecked<2>();
                    for (py::ssize_t i = 0; i < rows; ++i)
                        for (py::ssize_t j = 0; j < cols; ++j)
                            d(i, j) = static_cast<double>(r(i, j)) * h.coef;
                    break;
                }
                case 3: {
                    auto r = py::array_t<int64_t>(raw).unchecked<2>();
                    for (py::ssize_t i = 0; i < rows; ++i)
                        for (py::ssize_t j = 0; j < cols; ++j)
                            d(i, j) = static_cast<double>(r(i, j)) * h.coef;
                    break;
                }
            }
            seg.data = data;
        }

        segments.push_back(std::move(seg));
    }

    return segments;
}

// ---------------------------------------------------------------------------
// pybind11 module
// ---------------------------------------------------------------------------

PYBIND11_MODULE(_core, m) {
    m.doc() = "Fast C++ reader for .hmcls multichannel signal files";

    py::class_<Segment>(m, "Segment")
        .def_readonly("start_utc_ms",  &Segment::start_utc_ms)
        .def_readonly("end_utc_ms",    &Segment::end_utc_ms)
        .def_readonly("channel_count", &Segment::channel_count)
        .def_readonly("sps",           &Segment::sps)
        .def_readonly("dtype",         &Segment::dtype)
        .def_readonly("coef",          &Segment::coef)
        .def_readonly("sample_count",  &Segment::sample_count)
        .def_readonly("raw",           &Segment::raw,
                      "Raw integer samples, shape (sample_count, channel_count)")
        .def_readonly("data",          &Segment::data,
                      "Float64 samples = raw * coef, shape (sample_count, channel_count)")
        .def("__repr__", [](const Segment& s) {
            return "<Segment " +
                   std::to_string(s.sample_count) + " samples x " +
                   std::to_string(s.channel_count) + " ch @ " +
                   std::to_string(s.sps) + " SPS>";
        });

    m.def("read_hmcls", &read_hmcls,
          py::arg("path"),
          py::arg("convert") = true,
          R"doc(
Read a .hmcls file and return a list of Segment objects.

Parameters
----------
path : str
    Path to the .hmcls file.
convert : bool, default True
    If True, compute .data (float64 = raw * coef).
    If False, only .raw is populated (saves time/memory).

Returns
-------
list[Segment]
    One Segment per recording segment in the file.
)doc");
}

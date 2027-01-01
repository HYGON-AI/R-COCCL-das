// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef COCCL_TOOLS_PROBE_COMMON_H_
#define COCCL_TOOLS_PROBE_COMMON_H_

#include <mpi.h>
#include <rccl/rccl.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define HIP_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)e_, \
               hipGetErrorString(e_), __FILE__, __LINE__); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
#define NCCL_CK(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { \
  std::fprintf(stderr, "NCCL error %d (%s) at %s:%d\n", (int)r_, \
               ncclGetErrorString(r_), __FILE__, __LINE__); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)
#define MPI_CK(x) do { int r_ = (x); if (r_ != MPI_SUCCESS) { \
  std::fprintf(stderr, "MPI error %d at %s:%d\n", r_, __FILE__, __LINE__); \
  MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

inline size_t parseSize(const char* s) {
  char* end = nullptr;
  const double value = std::strtod(s, &end);
  size_t multiplier = 1;
  if (*end == 'K' || *end == 'k') multiplier = 1024ull;
  if (*end == 'M' || *end == 'm') multiplier = 1024ull << 10;
  if (*end == 'G' || *end == 'g') multiplier = 1024ull << 20;
  return value > 0.0 ? (size_t)(value * (double)multiplier) : 0;
}

inline uint16_t fp32ToBf16Rne(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)0x7fc0u;
  const uint32_t rounding = ((bits >> 16) & 1u) + 0x7fffu;
  return (uint16_t)((bits + rounding) >> 16);
}

inline bool readExactAt(int fd, void* dst, size_t bytes, uint64_t offset) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < bytes) {
    const ssize_t n = pread(fd, p + done, bytes - done, (off_t)(offset + done));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    done += (size_t)n;
  }
  return true;
}

struct ProbeSample {
  // "cli" | "env" | "sample_dir" | "synthetic"
  std::string source;
  std::string path;
  uint64_t fileBytes = 0;
  bool synthetic = false;
};

inline bool statSampleFile(const std::string& path, uint64_t* size) {
  struct stat st = {};
  if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  if (st.st_size < (off_t)sizeof(float) || access(path.c_str(), R_OK) != 0) return false;
  if (size) *size = (uint64_t)st.st_size;
  return true;
}

inline bool findFirstF32InDir(const std::string& dir, std::string* out) {
  DIR* d = opendir(dir.c_str());
  if (!d) return false;
  std::vector<std::string> names;
  while (struct dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".f32") == 0)
      names.push_back(name);
  }
  closedir(d);
  std::sort(names.begin(), names.end());
  for (const auto& name : names) {
    const std::string full = dir + "/" + name;
    if (statSampleFile(full, nullptr)) { *out = full; return true; }
  }
  return false;
}

inline std::string probeExecutableDir() {
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return "";
  buf[n] = '\0';
  std::string path(buf);
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? "" : path.substr(0, slash);
}

// Look for tools/tuner/data_sample either relative to the executable (binary
// in tools/probe or a staged /tmp/.../bin + /tmp/.../tuner layout) or relative
// to the current working directory / repository root.
inline bool findAutoSampleFile(std::string* out) {
  std::vector<std::string> dirs;
  const std::string exeDir = probeExecutableDir();
  if (!exeDir.empty()) {
    dirs.push_back(exeDir + "/data_sample");
    dirs.push_back(exeDir + "/../data_sample");
    dirs.push_back(exeDir + "/../tuner/data_sample");
    dirs.push_back(exeDir + "/../../tuner/data_sample");
    std::string up = exeDir;
    for (int level = 0; level < 6; ++level) {
      up += "/..";
      dirs.push_back(up + "/tools/tuner/data_sample");
      dirs.push_back(up + "/tuner/data_sample");
    }
  }
  char cwd[4096];
  if (getcwd(cwd, sizeof(cwd))) {
    const std::string c(cwd);
    dirs.push_back(c + "/tools/tuner/data_sample");
    dirs.push_back(c + "/../tools/tuner/data_sample");
    dirs.push_back(c + "/tuner/data_sample");
    dirs.push_back(c + "/data_sample");
  }
  for (const auto& dir : dirs) {
    if (findFirstF32InDir(dir, out)) return true;
  }
  return false;
}

// Priority: explicit --grad-file > COCCL_TUNER_SAMPLE_FILE > first .f32 under
// tools/tuner/data_sample > calibrated synthetic fallback. A missing explicit
// path (or the literal "none"/"synthetic") goes straight to the synthetic
// fallback so callers can force it deterministically.
inline ProbeSample resolveProbeSample(const std::string& requested) {
  ProbeSample sample;
  auto tryFile = [&](const std::string& path) -> bool {
    uint64_t size = 0;
    if (!statSampleFile(path, &size)) return false;
    sample.path = path;
    sample.fileBytes = size;
    return true;
  };
  if (!requested.empty()) {
    if (requested == "none" || requested == "synthetic") {
      sample.source = "synthetic";
      sample.synthetic = true;
      return sample;
    }
    if (tryFile(requested)) { sample.source = "cli"; return sample; }
    std::fprintf(stderr, "warning: gradient file '%s' unavailable; using synthetic fallback\n",
                 requested.c_str());
    sample.source = "synthetic";
    sample.synthetic = true;
    return sample;
  }
  const char* configuredPath = std::getenv("COCCL_TUNER_SAMPLE_FILE");
  if (configuredPath != nullptr && configuredPath[0] != '\0') {
    if (tryFile(configuredPath)) { sample.source = "env"; return sample; }
    std::fprintf(stderr, "warning: configured COCCL_TUNER_SAMPLE_FILE is unavailable; "
                         "trying bundled sample\n");
  }
  std::string autoPath;
  if (findAutoSampleFile(&autoPath)) {
    sample.source = "sample_dir";
    tryFile(autoPath);
    return sample;
  }
  sample.source = "synthetic";
  sample.synthetic = true;
  return sample;
}

// Calibrated gradient-like synthetic distribution: a two-component log-magnitude
// mixture (float exponent ~103.7 sigma 2.0 and ~116.8 sigma 1.6, matching the
// measured exponent histogram of dp_grad_512mb.f32) with uniform random sign
// and mantissa. dietgpu yields ~1.28x bf16 / ~1.12x fp32 on it.
inline void synthesizePayload(int rank, bool bf16, size_t rawBytes,
                              std::vector<uint8_t>* raw) {
  const size_t elemBytes = bf16 ? 2 : 4;
  const size_t elements = rawBytes / elemBytes;
  raw->resize(rawBytes);
  uint64_t state = 0x9e3779b97f4a7c15ull ^
                   ((uint64_t)(rank + 1) * 0xd1b54a32d192ed03ull);
  auto next = [&]() -> uint64_t {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  auto uni = [&]() -> double {
    return (double)(next() >> 11) * (1.0 / 9007199254740992.0);
  };
  auto normal = [&]() -> double {
    double u1 = uni();
    if (u1 < 1e-12) u1 = 1e-12;
    const double u2 = uni();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  };
  auto drawExp = [&]() -> int {
    const double u = uni();
    const double x = u < 0.57 ? (103.7 + 2.0 * normal())
                              : (116.8 + 1.6 * normal());
    int exp = (int)std::llround(x);
    if (exp < 80) exp = 80;
    if (exp > 125) exp = 125;
    return exp;
  };
  if (bf16) {
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw->data());
    for (size_t i = 0; i < elements; ++i) {
      const int exp = drawExp();
      const uint16_t sign = (uint16_t)((next() >> 63) & 1u);
      const uint16_t mant = (uint16_t)(next() & 0x7fu);
      dst[i] = (uint16_t)((sign << 15) | ((uint16_t)exp << 7) | mant);
    }
  } else {
    uint32_t* dst = reinterpret_cast<uint32_t*>(raw->data());
    for (size_t i = 0; i < elements; ++i) {
      const int exp = drawExp();
      const uint32_t sign = (uint32_t)((next() >> 63) & 1u);
      const uint32_t mant = (uint32_t)(next() & 0x7fffffu);
      dst[i] = (sign << 31) | ((uint32_t)exp << 23) | mant;
    }
  }
}

// Ranks start at distinct 4 MiB-aligned offsets and wrap cyclically around the
// whole file, so arbitrary payload sizes work even on the 16 MiB sample.
inline bool loadRankRawPayloadFromSample(const ProbeSample& sample, int rank,
                                         bool bf16, size_t rawBytes,
                                         std::vector<uint8_t>* raw,
                                         std::string* error) {
  const size_t elemBytes = bf16 ? 2 : 4;
  if (rawBytes % elemBytes != 0) {
    *error = "payload is not dtype-aligned";
    return false;
  }
  if (sample.synthetic) {
    synthesizePayload(rank, bf16, rawBytes, raw);
    return true;
  }
  int fd = open(sample.path.c_str(), O_RDONLY);
  if (fd < 0) {
    *error = "cannot open gradient file " + sample.path + ": " +
             std::string(std::strerror(errno));
    return false;
  }
  struct stat st = {};
  if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(float)) {
    close(fd);
    *error = "gradient file is empty or cannot be stat'ed";
    return false;
  }
  const uint64_t fileBytes = (uint64_t)st.st_size;
  const uint64_t fileFloats = fileBytes / sizeof(float);
  const uint64_t elements = rawBytes / elemBytes;
  const uint64_t startBytes = ((uint64_t)rank * (4ull << 20)) % fileBytes;
  const uint64_t start = (startBytes / sizeof(float)) % fileFloats;
  std::vector<float> values((size_t)elements);
  uint64_t done = 0;
  while (done < elements) {
    const uint64_t pos = (start + done) % fileFloats;
    const size_t take = (size_t)std::min(elements - done, fileFloats - pos);
    if (!readExactAt(fd, values.data() + done, take * sizeof(float), pos * sizeof(float))) {
      close(fd);
      *error = "short read from " + sample.path;
      return false;
    }
    done += take;
  }
  close(fd);
  raw->resize(rawBytes);
  if (bf16) {
    uint16_t* dst = reinterpret_cast<uint16_t*>(raw->data());
    for (uint64_t i = 0; i < elements; ++i) dst[i] = fp32ToBf16Rne(values[i]);
  } else {
    std::memcpy(raw->data(), values.data(), rawBytes);
  }
  return true;
}

// Compatibility wrapper that resolves the sample source on its own.
inline bool loadRankRawPayload(const std::string& requested, int rank, bool bf16,
                               size_t rawBytes, std::vector<uint8_t>* raw,
                               std::string* error) {
  const ProbeSample sample = resolveProbeSample(requested);
  return loadRankRawPayloadFromSample(sample, rank, bf16, rawBytes, raw, error);
}

struct VerifyStats {
  unsigned long long bitErrors;
  unsigned int maxRelBits;
};

__global__ static void probeVerifyKernel(const uint32_t* got, const uint32_t* ref,
                                         size_t words, int fp32Relative,
                                         VerifyStats* stats) {
  unsigned long long bad = 0;
  float maxRel = 0.0f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t a = got[i], b = ref[i];
    if (a != b) ++bad;
    if (fp32Relative) {
      float av = 0.0f, bv = 0.0f;
      std::memcpy(&av, &a, sizeof(av));
      std::memcpy(&bv, &b, sizeof(bv));
      if (std::isfinite(av) && std::isfinite(bv)) {
        const float rel = fabsf(av - bv) / fmaxf(fabsf(bv), 1e-30f);
        maxRel = fmaxf(maxRel, rel);
      } else if (a != b) {
        maxRel = INFINITY;
      }
    }
  }
  if (bad) atomicAdd(&stats->bitErrors, bad);
  if (maxRel > 0.0f) atomicMax(&stats->maxRelBits, __float_as_uint(maxRel));
}

inline bool verifyDeviceBuffers(const void* got, const void* ref, size_t bytes,
                                bool fp32Relative, VerifyStats* deviceStats,
                                hipStream_t stream, VerifyStats* hostStats) {
  if (bytes % 4 != 0) return false;
  HIP_CK(hipMemsetAsync(deviceStats, 0, sizeof(VerifyStats), stream));
  const size_t words = bytes / 4;
  const int blocks = (int)std::min<size_t>(4096, std::max<size_t>(1, (words + 255) / 256));
  probeVerifyKernel<<<blocks, 256, 0, stream>>>(
      (const uint32_t*)got, (const uint32_t*)ref, words, fp32Relative ? 1 : 0, deviceStats);
  HIP_CK(hipMemcpyAsync(hostStats, deviceStats, sizeof(*hostStats), hipMemcpyDeviceToHost, stream));
  HIP_CK(hipStreamSynchronize(stream));
  uint32_t bits = hostStats->maxRelBits;
  float maxRel = 0.0f;
  std::memcpy(&maxRel, &bits, sizeof(maxRel));
  hostStats->maxRelBits = bits;
  // Preserve the float separately without changing the compact device layout.
  hostStats->bitErrors += 0;
  return true;
}

inline float verifyMaxRel(const VerifyStats& stats) {
  float value = 0.0f;
  std::memcpy(&value, &stats.maxRelBits, sizeof(value));
  return value;
}

inline double median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

// Minimal single-line JSON extraction: numbers or quoted strings, no nesting.
inline bool jsonField(const std::string& line, const std::string& key,
                      size_t* begin, size_t* end, bool* quoted = nullptr) {
  const std::string needle = "\"" + key + "\"";
  size_t p = line.find(needle);
  if (p == std::string::npos) return false;
  p = line.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
  if (p < line.size() && line[p] == '"') {
    const size_t first = ++p;
    while (p < line.size() && line[p] != '"') ++p;
    if (p == line.size()) return false;
    *begin = first; *end = p;
    if (quoted) *quoted = true;
  } else {
    const size_t first = p;
    while (p < line.size() && line[p] != ',' && line[p] != '}' &&
           line[p] != ' ' && line[p] != '\t') ++p;
    *begin = first; *end = p;
    if (quoted) *quoted = false;
  }
  return true;
}

inline std::string jsonString(const std::string& line, const std::string& key,
                              const std::string& fallback = "") {
  size_t b = 0, e = 0;
  return jsonField(line, key, &b, &e) ? line.substr(b, e - b) : fallback;
}
inline long long jsonInt(const std::string& line, const std::string& key, long long fallback) {
  size_t b = 0, e = 0;
  return jsonField(line, key, &b, &e) ? std::strtoll(line.c_str() + b, nullptr, 10) : fallback;
}
inline double jsonDouble(const std::string& line, const std::string& key, double fallback) {
  size_t b = 0, e = 0;
  return jsonField(line, key, &b, &e) ? std::strtod(line.c_str() + b, nullptr) : fallback;
}
inline size_t jsonSize(const std::string& line, const std::string& key, size_t fallback) {
  size_t b = 0, e = 0;
  return jsonField(line, key, &b, &e) ? (size_t)std::strtoull(line.c_str() + b, nullptr, 0) : fallback;
}
inline std::string jsonEscape(const std::string& value) {
  std::string out;
  for (char c : value) {
    if (c == '"' || c == '\\') out += '\\';
    if (c == '\n' || c == '\r') out += ' ';
    else out += c;
  }
  return out;
}

#endif

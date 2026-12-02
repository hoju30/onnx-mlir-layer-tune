/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ PositLut.cpp - posit<N,ES> rounding LUT -----------===//
//
// Posit rounding is NOT "nearest representable value" in arithmetic terms --
// it rounds on the encoded bit string (regime/exponent/fraction), a nonzero
// input never underflows to 0 (it lands on minpos), anything past maxpos
// saturates, and NaN/+-Inf become NaR. Confirmed by direct comparison against
// sw::universal::posit<N,ES>: a nearest-value search over the decoded table
// disagrees with it on ~30% of probed inputs.
//
// What IS true, and what this LUT exploits, is that Universal's conversion
// from float is a monotone step function (verified: 0 violations over 2M
// sorted random finite float bit patterns per format). So for the sorted
// list of finite representable values v[0..M-1], there is, for each adjacent
// pair (v[i], v[i+1]), one exact decision boundary in float space: every
// float below it rounds to v[i] or lower, every float at or above it rounds
// to v[i+1] or higher. Those M-1 boundaries are found once per (nbits,es) by
// bisecting over the ordered float bit patterns with Universal itself as the
// oracle -- so the table reproduces Universal exactly (ties, underflow,
// saturation and all) by construction rather than by re-deriving posit
// rounding rules -- and then each element costs one binary search over at
// most 2^N-2 boundaries instead of a general posit encode. Tables are built
// for N <= kPositLutMaxBits (every es of the native format list); wider
// formats (9-16 and 32 bits) are converted element by element with Universal
// itself (fakeQuantPositDirect), which needs no table.
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/Posit/PositLut.hpp"

#include <universal/number/posit/posit.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace onnx_mlir {

uint32_t floatOrderKey(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

float floatFromOrderKey(uint32_t k) {
  uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

namespace {

// Builds the LUT for posit<N,ES>. Returns false if Universal ever behaves
// contrary to what the construction relies on (a finite input converting to
// something not in the value table, e.g. NaR) -- the caller then treats the
// format as unsupported rather than producing a wrong table.
template <int N, int ES>
bool buildPositLutT(PositLut &lut) {
  using sw::universal::posit;
  int64_t count = int64_t(1) << N;
  int64_t half = count / 2;

  // sVal == -half (raw bit pattern 1000...0: sign bit set, everything else
  // zero) is posit's single reserved NaR (Not-a-Real) encoding, not an
  // ordinary value -- it decodes to NaN and must not be in the table.
  // Every other bit pattern is an ordinary finite value, and interpreted as a
  // signed integer they are already in ascending numeric order (posit's
  // monotone-encoding property).
  lut.values.resize(static_cast<size_t>(count - 1));
  for (int64_t sVal = -half + 1; sVal < half; ++sVal) {
    uint64_t raw = static_cast<uint64_t>(sVal) & static_cast<uint64_t>(count - 1);
    posit<N, ES> p;
    p.setbits(raw);
    lut.values[static_cast<size_t>(sVal + half - 1)] = static_cast<float>(p);
  }

  auto indexOf = [&](float f, size_t &idx) -> bool {
    posit<N, ES> p;
    p = f;
    float d = static_cast<float>(p);
    auto it = std::lower_bound(lut.values.begin(), lut.values.end(), d);
    if (it == lut.values.end() || *it != d)
      return false; // NaN (NaR) or a value outside the table
    idx = static_cast<size_t>(it - lut.values.begin());
    return true;
  };

  const uint32_t kMin = floatOrderKey(-std::numeric_limits<float>::max());
  const uint32_t kMax = floatOrderKey(std::numeric_limits<float>::max());
  size_t M = lut.values.size();
  lut.thresholds.resize(M - 1);
  for (size_t i = 0; i + 1 < M; ++i) {
    // Smallest key whose Universal-rounded index is >= i+1 (index is
    // monotone non-decreasing in the key).
    uint32_t lo = kMin, hi = kMax;
    size_t idxHi;
    if (!indexOf(floatFromOrderKey(hi), idxHi) || idxHi < i + 1)
      return false;
    while (lo < hi) {
      uint32_t mid = lo + (hi - lo) / 2;
      size_t idx;
      if (!indexOf(floatFromOrderKey(mid), idx))
        return false;
      if (idx >= i + 1)
        hi = mid;
      else
        lo = mid + 1;
    }
    lut.thresholds[i] = lo;
  }
  return true;
}

// Every (nbits, es) pair the native posit runtime is built for
// (src/bash/build_model11_sos.sh's runtime_format_define_for and
// src/posit_runtime.cpp's POSIT_RUNTIME_FMT_*): 4-7 and 9 bits with es 0-3;
// 8, 10-16 and 32 bits with es 0-2. sw::universal::posit<N,ES> takes N/ES as
// template parameters, so the dispatch is this finite list.
#define ONNX_MLIR_NATIVE_POSIT_FORMATS(X)                                      \
  X(4, 0) X(4, 1) X(4, 2) X(4, 3) X(5, 0) X(5, 1) X(5, 2) X(5, 3) X(6, 0)      \
  X(6, 1) X(6, 2) X(6, 3) X(7, 0) X(7, 1) X(7, 2) X(7, 3) X(8, 0) X(8, 1)      \
  X(8, 2) X(9, 0) X(9, 1) X(9, 2) X(9, 3) X(10, 0) X(10, 1) X(10, 2) X(11, 0)  \
  X(11, 1) X(11, 2) X(12, 0) X(12, 1) X(12, 2) X(13, 0) X(13, 1) X(13, 2)     \
  X(14, 0) X(14, 1) X(14, 2) X(15, 0) X(15, 1) X(15, 2) X(16, 0) X(16, 1)     \
  X(16, 2) X(32, 0) X(32, 1) X(32, 2)

// A table only for N <= kPositLutMaxBits: its size grows as 2^N (and the
// activation lowering inlines it), so wider formats use fakeQuantPositDirect.
// (A template, so the wide formats' table builder is never instantiated.)
template <int N, int ES>
bool buildPositLutIfSmall(PositLut &lut) {
  if constexpr (N <= static_cast<int>(kPositLutMaxBits))
    return buildPositLutT<N, ES>(lut);
  else
    return false;
}

bool buildPositLut(unsigned nbits, unsigned es, PositLut &lut) {
#define ONNX_MLIR_POSIT_LUT_CASE(N, ES)                                        \
  if (nbits == N && es == ES)                                                  \
    return buildPositLutIfSmall<N, ES>(lut);
  ONNX_MLIR_NATIVE_POSIT_FORMATS(ONNX_MLIR_POSIT_LUT_CASE)
#undef ONNX_MLIR_POSIT_LUT_CASE
  return false;
}

// Universal's own float -> posit<N,ES> -> float conversion, element by
// element; non-finite inputs become NaN as in fakeQuantPositViaLut.
template <int N, int ES>
void roundPositDirectT(const float *in, float *out, size_t n) {
  using sw::universal::posit;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(in[i])) {
      out[i] = std::numeric_limits<float>::quiet_NaN();
      continue;
    }
    posit<N, ES> p;
    p = in[i];
    out[i] = static_cast<float>(p);
  }
}

} // namespace

const PositLut *getPositLutCached(unsigned nbits, unsigned es) {
  static std::mutex mutex;
  static std::map<std::pair<unsigned, unsigned>, PositLut> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto key = std::make_pair(nbits, es);
  auto it = cache.find(key);
  if (it != cache.end())
    return &it->second;
  PositLut lut;
  if (!buildPositLut(nbits, es, lut))
    return nullptr;
  return &cache.emplace(key, std::move(lut)).first->second;
}

// (Different from the INT weight path of --convert-onnx-to-mixed-precision,
// which passes non-finite elements through unchanged: an INT format is
// simulated by arithmetic on the value, whereas a posit conversion has a
// defined result for them.)
float fakeQuantPositViaLut(float f, const PositLut &lut) {
  if (!std::isfinite(f))
    return std::numeric_limits<float>::quiet_NaN();
  uint32_t k = floatOrderKey(f);
  size_t idx = static_cast<size_t>(
      std::upper_bound(lut.thresholds.begin(), lut.thresholds.end(), k) -
      lut.thresholds.begin());
  return lut.values[idx];
}

bool isNativePositFormat(unsigned nbits, unsigned es) {
#define ONNX_MLIR_POSIT_KNOWN(N, ES)                                           \
  if (nbits == N && es == ES)                                                  \
    return true;
  ONNX_MLIR_NATIVE_POSIT_FORMATS(ONNX_MLIR_POSIT_KNOWN)
#undef ONNX_MLIR_POSIT_KNOWN
  return false;
}

bool fakeQuantPositDirect(
    const float *in, float *out, size_t n, unsigned nbits, unsigned es) {
#define ONNX_MLIR_POSIT_DIRECT_CASE(N, ES)                                     \
  if (nbits == N && es == ES) {                                                \
    roundPositDirectT<N, ES>(in, out, n);                                      \
    return true;                                                               \
  }
  ONNX_MLIR_NATIVE_POSIT_FORMATS(ONNX_MLIR_POSIT_DIRECT_CASE)
#undef ONNX_MLIR_POSIT_DIRECT_CASE
  return false;
}

} // namespace onnx_mlir

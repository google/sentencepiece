// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "sentencepiece_lite.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef SENTENCEPIECE_LITE_USE_ABSL
#include "absl/container/inlined_vector.h"
#endif

#ifdef SENTENCEPIECE_LITE_USE_UTF8_RANGE
#include "utf8_validity.h"
#endif

#include "flatbuffers/base.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/string.h"
#include "flatbuffers/vector.h"
#include "flatbuffers/verifier.h"
#include "sentencepiece_lite_generated.h"

#define LITE_RETURN_IF_ERROR(expr)                  \
  do {                                              \
    const StatusCode _status = (expr);              \
    if (_status != StatusCode::kOk) return _status; \
  } while (0)

#if defined(_MSC_VER)
#define SPM_LITE_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define SPM_LITE_RESTRICT __restrict__
#else
#define SPM_LITE_RESTRICT
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SPM_LITE_ALWAYS_INLINE __attribute__((always_inline))
#else
#define SPM_LITE_ALWAYS_INLINE
#endif

namespace sentencepiece::lite {
namespace {

#ifdef SENTENCEPIECE_LITE_USE_ABSL
template <typename T, size_t N>
using InlineVector = absl::InlinedVector<T, N>;
#else
template <typename T, size_t N>
using InlineVector = std::vector<T>;
#endif

// Maximum permitted input length (in bytes) for single-pass text normalization,
// pre-tokenization, and encoding operations.
// Set to std::numeric_limits<int>::max() - 1 (2,147,483,646 bytes) to strictly
// prevent 32-bit signed integer overflow in Viterbi DP table and BPE index
// calculations.
constexpr size_t kMaxInputLength =
    static_cast<size_t>(std::numeric_limits<int>::max()) - 1;

// Pre-tokenized BPE chunks are typically short (1..16 symbols). Up to this
// many initial symbols, a linear scan over current adjacent pairs is cheaper
// than maintaining a binary heap with lazy invalidation. Tune with
// sentencepiece_lite_benchmark.
constexpr size_t kLinearMergeMaxSymbols = 16;

constexpr size_t kModelBufferAlignment = 4;

// Double-Array Trie (Darts) flat 32-bit integer array representation.
// Encodes a prefix tree into a 1D array where child transitions are computed
// via O(1) XOR arithmetic (`node ^ offset ^ byte`) without pointer indirection.
//
// Unit Bit Layout (32-bit integer):
//  - Bits [0..7]:   label (character byte that transitioned here)
//  - Bit 8:         has_leaf (true if a symbol ends at this node)
//  - Bits [10..30]: offset (XOR base jump offset to child nodes; scaled << 8 if
//                   Bit 9 is set)
//  - Bit 31:        leaf flag (0 = internal transition node, 1 = leaf value
//                   node storing symbol ID in bits [0..30])
class DoubleArray {
 private:
  class DoubleArrayUnit {
   public:
    explicit DoubleArrayUnit(uint32_t unit) : unit_(unit) {}

    bool has_leaf() const { return ((unit_ >> 8) & 1) == 1; }
    int value() const { return static_cast<int>(unit_ & ((1U << 31) - 1)); }
    uint32_t label() const { return unit_ & ((1U << 31) | 0xFF); }
    uint32_t offset() const {
      // Branchless selection (`cmov`/`csel`) avoids variable shift stalls.
      const uint32_t base = unit_ >> 10;
      const uint32_t scaled = (unit_ >> 2) & ~0xFFU;
      return (unit_ & (1U << 9)) ? scaled : base;
    }

   private:
    uint32_t unit_;
  };

 public:
  void set_array(const void* ptr, size_t size = 0) {
    array_ = static_cast<const uint32_t*>(ptr);
    size_ = size;
  }

  bool has_array() const { return array_ != nullptr; }

  // Returns the value associated with `key`, or -1 if not found.
  int exact_lookup(std::string_view key) const {
    if (array_ == nullptr || key.empty()) return -1;
    uint32_t node_pos = 0;
    DoubleArrayUnit unit(array_[node_pos]);
    for (size_t i = 0; i < key.size(); ++i) {
      node_pos ^= unit.offset() ^ static_cast<unsigned char>(key[i]);
      unit = DoubleArrayUnit(array_[node_pos]);
      if (unit.label() != static_cast<unsigned char>(key[i])) {
        return -1;
      }
    }
    if (!unit.has_leaf()) {
      return -1;
    }
    unit = DoubleArrayUnit(array_[node_pos ^ unit.offset()]);
    return unit.value();
  }

  // Returns a pair of {value, length} representing the longest matching prefix
  // of `key`. Returns {-1, 0} if no match is found.
  std::pair<int, size_t> longest_prefix_lookup(std::string_view key) const {
    int matched_id = -1;
    size_t longest_len = 0;
    common_prefix_lookup(key, [&](int value, size_t length) {
      matched_id = value;
      longest_len = length;
    });
    return {matched_id, longest_len};
  }

  // Performs a common prefix search. `callback(value, length)` is called
  // for all prefixes of `key`.
  template <typename Callback>
  void common_prefix_lookup(std::string_view key, Callback&& callback) const {
    if (array_ == nullptr || key.empty()) return;
    uint32_t node_pos = 0;
    DoubleArrayUnit unit(array_[node_pos]);
    for (size_t i = 0; i < key.size(); ++i) {
      node_pos ^= unit.offset() ^ static_cast<unsigned char>(key[i]);
      unit = DoubleArrayUnit(array_[node_pos]);
      if (unit.label() != static_cast<unsigned char>(key[i])) {
        break;
      }
      if (unit.has_leaf()) {
        DoubleArrayUnit leaf(array_[node_pos ^ unit.offset()]);
        callback(leaf.value(), i + 1);
      }
    }
  }

  // Non-owning Trie view with __restrict__ pointer for hot loops.
  struct View {
    const uint32_t* SPM_LITE_RESTRICT array;
    static constexpr uint32_t kInvalidNodePos = ~0U;

    uint32_t transition(uint32_t node_pos, std::string_view key) const {
      if (node_pos == kInvalidNodePos) return kInvalidNodePos;
      uint32_t id = node_pos;
      for (char c : key) {
        id ^=
            DoubleArrayUnit(array[id]).offset() ^ static_cast<unsigned char>(c);
        if (DoubleArrayUnit(array[id]).label() !=
            static_cast<unsigned char>(c)) {
          return kInvalidNodePos;
        }
      }
      return id;
    }

    int leaf_value(uint32_t node_pos) const {
      if (node_pos == kInvalidNodePos) return -1;
      const DoubleArrayUnit unit(array[node_pos]);
      if (!unit.has_leaf()) return -1;
      return DoubleArrayUnit(array[node_pos ^ unit.offset()]).value();
    }
  };

  View view() const { return View{array_}; }

  // SECURITY CRITICAL: Runtime trie traversals omit per-step bounds checks for
  // performance. This method guarantees memory safety by verifying ahead of
  // time that for every node `i`, all 256 byte transitions `(i ^ offset) ^ c`,
  // leaf transitions, symbol IDs (`< max_value_limit`), and failure links
  // strictly reside within `[0, size_)`. Do NOT weaken these checks.
  bool validate(int max_value_limit = -1,
                bool check_suffix_links = false) const {
    if (size_ == 0 || array_ == nullptr) return false;
    DoubleArrayUnit root(array_[0]);
    // The next trie node transition ID is calculated as `id ^= offset ^ c`.
    // Verifying that the max index `(id ^ offset) | 0xFF` for any byte `c`
    // stays below `size_` mathematically guarantees that input strings
    // cannot trigger out-of-bounds reads during trie traversal.
    if (root.label() != 0 || root.has_leaf() || root.offset() == 0 ||
        ((0 ^ root.offset()) | 0xFF) >= size_) {
      return false;
    }
    for (size_t i = 1; i < size_; ++i) {
      DoubleArrayUnit unit(array_[i]);
      if (unit.label() <= 0xFF) {
        // Pre-validate OOB transition bound for all internal nodes.
        if (((i ^ unit.offset()) | 0xFF) >= size_) {
          return false;
        }
        // A node with a leaf must point at a value unit (Bit 31 set).
        if (unit.has_leaf() &&
            DoubleArrayUnit(array_[i ^ unit.offset()]).label() <= 0xFF) {
          return false;
        }
      } else {
        if (max_value_limit >= 0 && unit.value() >= max_value_limit) {
          return false;
        }
        if (check_suffix_links) {
          // Suffix links point to valid transition nodes in the same trie.
          // We verify that the target node is within the trie bounds, and is a
          // valid transition state (its label is a single-byte char <= 0xFF).
          const int link = unit.value();
          if (link < 0 || link >= static_cast<int>(size_)) {
            return false;
          }
          DoubleArrayUnit target(array_[link]);
          if (target.label() > 0xFF) {
            return false;
          }
        }
      }
    }
    return true;
  }

  const uint32_t* array_ = nullptr;
  size_t size_ = 0;
};

StatusCode InitializeTrie(const uint8_t* data, size_t size, int max_value_limit,
                          bool check_suffix_links, bool is_optional,
                          DoubleArray* trie) {
  if (data == nullptr || size == 0) {
    return is_optional ? StatusCode::kOk : StatusCode::kInternal;
  }
  if (size < 1024 || (size & 0x3FF) != 0 ||
      (reinterpret_cast<uintptr_t>(data) % alignof(uint32_t)) != 0) {
    return StatusCode::kInternal;
  }
  trie->set_array(data, size / sizeof(uint32_t));
  if (!trie->validate(max_value_limit, check_suffix_links)) {
    return StatusCode::kInternal;
  }
  return StatusCode::kOk;
}

StatusCode InitializeTrie(const flatbuffers::Vector<uint8_t>* blob,
                          int max_value_limit, bool check_suffix_links,
                          bool is_optional, DoubleArray* trie) {
  return InitializeTrie(blob ? blob->data() : nullptr, blob ? blob->size() : 0,
                        max_value_limit, check_suffix_links, is_optional, trie);
}

constexpr float kUnkPenalty = 10.0;
constexpr std::string_view kSpaceSymbol = "\xe2\x96\x81";
constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";
constexpr size_t kMaxPieceLength = 4096;

inline float GetUserDefinedScore(int length) { return 0.1f * (length - 1); }

inline size_t OneCharLen(const char* src) {
  // Fast-path for ASCII bytes (< 0x80). When cast to signed char, non-ASCII
  // leading bytes (0x80 to 0xFF) are negative, falling through cleanly with
  // zero regression. Speeds up pretokenization chunking by ~4.4%.
  if (static_cast<signed char>(*src) >= 0) return 1;
  return "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4"[(*src & 0xFF) >> 4];
}

// Loads an unaligned 64-bit integer in little-endian byte order.
inline uint64_t LoadLe64(const void* ptr) {
  uint64_t val;
  std::memcpy(&val, ptr, sizeof(uint64_t));
  return flatbuffers::EndianScalar(val);
}

// Returns the byte offset of the first matched byte within a little-endian
// 8-byte SWAR word.
inline size_t FirstMatchedByteOffset(uint64_t match_mask) {
  return std::countr_zero(match_mask) >> 3;
}

// Register-friendly UTF-8 string scanner that holds `ptr_` and `end_` in
// registers and uses `ptr_ + 4 <= end_` to avoid per-character `substr()` and
// `std::min` bounds checks in hot tokenization loops.
class StringScanner {
 public:
  explicit StringScanner(std::string_view str)
      : ptr_(str.data()), end_(str.data() + str.size()) {}

  bool empty() const { return ptr_ >= end_; }
  size_t remaining() const { return end_ - ptr_; }
  const char* data() const { return ptr_; }
  std::string_view remaining_view() const {
    return std::string_view(ptr_, end_ - ptr_);
  }

  // Returns the length of the next UTF-8 character without redundant
  // std::min boundary checking when remaining buffer is >= 4 bytes.
  size_t NextLen() const {
    if (empty()) return 0;
    const size_t len = OneCharLen(ptr_);
    return ptr_ + 4 <= end_ ? len : std::min<size_t>(len, end_ - ptr_);
  }

  void Advance(size_t n) { ptr_ += n; }

  // Consumes and returns the substring up to the next occurrence of `c`.
  std::string_view ConsumeUntil(char c) {
    if (empty()) return {};
    const char* target = nullptr;
    // Fast-path: 64-bit SWAR scans for ' ' within the next 8 bytes.
    if (c == ' ' && ptr_ + sizeof(uint64_t) <= end_) {
      const uint64_t word = LoadLe64(ptr_);
      const uint64_t space_xor = word ^ 0x2020202020202020ULL;
      const uint64_t space_match = (space_xor - 0x0101010101010101ULL) &
                                   ~space_xor & 0x8080808080808080ULL;
      if (space_match != 0) {
        target = ptr_ + FirstMatchedByteOffset(space_match);
      }
    }
    if (target == nullptr) {
      const void* p =
          std::memchr(ptr_, static_cast<unsigned char>(c), remaining());
      target = (p != nullptr) ? static_cast<const char*>(p) : end_;
    }
    const std::string_view result(ptr_, target - ptr_);
    ptr_ = target;
    return result;
  }

  size_t SkipAll(char c) {
    const char* start = ptr_;
    while (ptr_ < end_ && *ptr_ == c) ++ptr_;
    return ptr_ - start;
  }

  std::string_view ConsumeNext() {
    if (empty()) return {};
    const size_t len = NextLen();
    std::string_view piece(ptr_, len);
    ptr_ += len;
    return piece;
  }

 private:
  const char* ptr_ = nullptr;
  const char* end_ = nullptr;
};

namespace utf8 {
#if defined(SENTENCEPIECE_LITE_USE_UTF8_RANGE)
inline bool IsStructurallyValid(std::string_view s) {
  return utf8_range::IsStructurallyValid(s);
}
inline size_t SpanStructurallyValid(std::string_view s) {
  return utf8_range::SpanStructurallyValid(s);
}
#else
// Self-contained fast UTF-8 validator with 64-bit SWAR ASCII skip.
inline size_t SpanStructurallyValid(std::string_view s) {
  const char* ptr = s.data();
  const char* const end = s.data() + s.size();
  while (ptr < end) {
    // 64-bit SWAR fast path for ASCII runs (~20 GB/s)
    while (ptr + sizeof(uint64_t) <= end) {
      uint64_t word;
      std::memcpy(&word, ptr, sizeof(uint64_t));
      if ((word & 0x8080808080808080ULL) != 0) break;
      ptr += sizeof(uint64_t);
    }
    while (ptr < end && static_cast<unsigned char>(*ptr) < 0x80) ++ptr;
    if (ptr >= end) break;

    // Validate multibyte UTF-8 (2..4 bytes), continuation bits, and codepoint
    // range.
    const size_t len = OneCharLen(ptr);
    if (len < 2 || ptr + len > end) return ptr - s.data();
    uint32_t cp = static_cast<unsigned char>(*ptr++) & (0xFF >> len);
    for (size_t i = 1; i < len; ++i) {
      const unsigned char b = static_cast<unsigned char>(*ptr++);
      if ((b & 0xC0) != 0x80) return (ptr - 1 - i) - s.data();
      cp = (cp << 6) | (b & 0x3F);
    }
    const uint32_t min_cp = (len == 2) ? 0x80 : (len == 3) ? 0x800 : 0x10000;
    if (cp < min_cp || (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
      return (ptr - len) - s.data();
    }
  }
  return s.size();
}

inline bool IsStructurallyValid(std::string_view s) {
  return SpanStructurallyValid(s) == s.size();
}
#endif

// Validates a single UTF-8 character at the beginning of `input`.
// Returns true if valid, setting `*mblen` to the character byte length (1..4).
// Returns false if invalid, setting `*mblen` to 1.
inline bool IsValidUTF8(std::string_view input, size_t* mblen) {
  if (input.empty()) {
    *mblen = 0;
    return false;
  }
  const size_t len = OneCharLen(input.data());
  if (len <= input.size() &&
      IsStructurallyValid(std::string_view(input.data(), len))) {
    *mblen = len;
    return true;
  }
  *mblen = 1;
  return false;
}
}  // namespace utf8

// Formats a raw byte into its SentencePiece byte-fallback token "<0xXX>".
std::string ByteToPiece(unsigned char c) {
  static constexpr char kHexDigits[] = "0123456789ABCDEF";
  std::string s = "<0x00>";
  s[3] = kHexDigits[(c >> 4) & 0xF];
  s[4] = kHexDigits[c & 0xF];
  return s;
}

class Normalizer {
 public:
  StatusCode Initialize(const NormalizerSpec* spec) {
    spec_ = spec;
    if (spec_ == nullptr) return StatusCode::kOk;

    add_dummy_prefix_ = spec_->add_dummy_prefix();
    remove_extra_whitespaces_ = spec_->remove_extra_whitespaces();
    escape_whitespaces_ = spec_->escape_whitespaces();
    treat_whitespace_as_suffix_ = spec_->treat_whitespace_as_suffix();

    if (spec_->precompiled_charsmap() != nullptr &&
        !spec_->precompiled_charsmap()->empty()) {
      const uint8_t* data = spec_->precompiled_charsmap()->data();
      const size_t size = spec_->precompiled_charsmap()->size();

      if (size <= sizeof(uint32_t)) return StatusCode::kInternal;
      uint32_t normalizer_trie_blob_size = 0;
      std::memcpy(&normalizer_trie_blob_size, data, sizeof(uint32_t));
      if (normalizer_trie_blob_size >= size - sizeof(uint32_t)) {
        return StatusCode::kInternal;
      }

      const uint8_t* normalizer_trie_ptr = data + sizeof(uint32_t);
      normalized_ =
          std::string_view(reinterpret_cast<const char*>(
                               normalizer_trie_ptr + normalizer_trie_blob_size),
                           size - sizeof(uint32_t) - normalizer_trie_blob_size);

      if (normalized_.empty() || normalized_.back() != '\0') {
        return StatusCode::kInternal;
      }

      LITE_RETURN_IF_ERROR(InitializeTrie(
          normalizer_trie_ptr, normalizer_trie_blob_size, normalized_.size(),
          /*check_suffix_links=*/false, /*is_optional=*/false, &trie_));
    }
    return StatusCode::kOk;
  }

  void SetPrefixMatcher(const DoubleArray* prefix_matcher) {
    prefix_matcher_ = prefix_matcher;
  }

  bool CanSkipNormalization(std::string_view input) const {
    if (input.empty() || spec_ == nullptr) {
      return true;
    }
    if (trie_.has_array() || add_dummy_prefix_ || remove_extra_whitespaces_) {
      return false;
    }
    if (escape_whitespaces_ && input.find(' ') != std::string_view::npos) {
      return false;
    }
    return utf8::IsStructurallyValid(input);
  }

  StatusCode Normalize(std::string_view input, std::string* normalized,
                       std::vector<size_t>* offset = nullptr) const {
    if (offset != nullptr) offset->clear();
    normalized->clear();
    if (input.empty()) return StatusCode::kOk;

    if (spec_ == nullptr) {
      normalized->assign(input.data(), input.size());
      if (offset != nullptr) {
        offset->resize(input.size() + 1);
        std::iota(offset->begin(), offset->end(), 0);
      }
      return StatusCode::kOk;
    }

    size_t consumed = 0;

    if (remove_extra_whitespaces_) {
      while (!input.empty()) {
        const auto p = NormalizePrefix(input);
        if (p.first != " ") {
          break;
        }
        input.remove_prefix(p.second);
        if (offset != nullptr) consumed += p.second;
      }
    }
    if (input.empty()) return StatusCode::kOk;

    const size_t kReservedSize = input.size() * 3 / 2;
    normalized->reserve(kReservedSize);
    if (offset != nullptr) offset->reserve(kReservedSize);

    const std::string_view space_symbol =
        escape_whitespaces_ ? kSpaceSymbol : " ";
    auto append_space_symbol = [&] {
      normalized->append(space_symbol.data(), space_symbol.size());
      if (offset != nullptr) {
        offset->insert(offset->end(), space_symbol.size(), consumed);
      }
    };

    if (!treat_whitespace_as_suffix_ && add_dummy_prefix_) {
      append_space_symbol();
    }

    if (!trie_.has_array() && offset == nullptr) {
      if (utf8::IsStructurallyValid(input)) {
        NormalizeIdentityFast(input, space_symbol, normalized);
      } else {
        NormalizeGeneralCore(input, space_symbol, &consumed, normalized,
                             /*offset=*/nullptr);
      }
    } else {
      NormalizeGeneralCore(input, space_symbol, &consumed, normalized, offset);
    }

    if (remove_extra_whitespaces_) {
      while (normalized->size() >= space_symbol.size() &&
             std::string_view(*normalized).ends_with(space_symbol)) {
        const size_t length = normalized->size() - space_symbol.size();
        normalized->resize(length);
        if (offset != nullptr) {
          consumed = (*offset)[length];
          offset->resize(length);
        }
      }
    }

    if (treat_whitespace_as_suffix_ && add_dummy_prefix_) {
      append_space_symbol();
    }

    if (offset != nullptr) {
      offset->push_back(consumed);
    }

    return StatusCode::kOk;
  }

  bool remove_extra_whitespaces() const { return remove_extra_whitespaces_; }

 private:
  // Fast path for identity normalization without offsets (empty compiled map),
  // using 64-bit SWAR / SIMD memchr and batched appends.
  void NormalizeIdentityFast(std::string_view input,
                             std::string_view space_symbol,
                             std::string* normalized) const {
    bool is_prev_space = remove_extra_whitespaces_;
    StringScanner scanner(input);
    while (!scanner.empty()) {
      const std::string_view chunk = scanner.ConsumeUntil(' ');
      if (!chunk.empty()) {
        normalized->append(chunk.data(), chunk.size());
        is_prev_space = false;
      }

      if (scanner.empty()) break;

      const size_t space_count = scanner.SkipAll(' ');
      if (remove_extra_whitespaces_) {
        if (!is_prev_space) {
          normalized->append(space_symbol.data(), space_symbol.size());
          is_prev_space = true;
        }
      } else {
        for (size_t i = 0; i < space_count; ++i) {
          normalized->append(space_symbol.data(), space_symbol.size());
        }
        is_prev_space = false;
      }
    }
  }

  // General core using NormalizePrefix for models with DoubleArray Trie
  // or when character offset tracking is requested.
  void NormalizeGeneralCore(std::string_view input,
                            std::string_view space_symbol, size_t* consumed,
                            std::string* normalized,
                            std::vector<size_t>* offset) const {
    bool is_prev_space = remove_extra_whitespaces_;
    while (!input.empty()) {
      auto p = NormalizePrefix(input);
      std::string_view sp = p.first;

      while (is_prev_space && sp.starts_with(' ')) {
        sp.remove_prefix(1);
      }

      if (!sp.empty()) {
        if (sp.find(' ') == std::string_view::npos) {  // NOLINT
          normalized->append(sp.data(), sp.size());
          if (offset != nullptr) {
            offset->insert(offset->end(), sp.size(), *consumed);
          }
        } else {
          for (size_t n = 0; n < sp.size(); ++n) {
            if (sp[n] == ' ') {
              normalized->append(space_symbol.data(), space_symbol.size());
              if (offset != nullptr) {
                offset->insert(offset->end(), space_symbol.size(), *consumed);
              }
            } else {
              *normalized += sp[n];  // NOLINT
              if (offset != nullptr) {
                offset->push_back(*consumed);
              }
            }
          }
        }
        is_prev_space = sp.ends_with(' ');
      }

      if (offset != nullptr) {
        *consumed += p.second;
      }
      input.remove_prefix(p.second);
      if (!remove_extra_whitespaces_) {
        is_prev_space = false;
      }
    }
  }

 private:
  // Normalizes the longest matching prefix of `input`.
  // Returns a pair {normalized_piece, consumed_bytes}.
  std::pair<std::string_view, int> NormalizePrefix(
      std::string_view input) const {
    std::pair<std::string_view, int> result;
    if (input.empty()) return result;

    if (prefix_matcher_ != nullptr && prefix_matcher_->has_array()) {
      const auto [id, len] = prefix_matcher_->longest_prefix_lookup(input);
      if (len > 0) {
        return {input.substr(0, len), static_cast<int>(len)};
      }
    }

    size_t longest_length = 0;
    int longest_value = 0;

    if (trie_.has_array()) {
      std::tie(longest_value, longest_length) =
          trie_.longest_prefix_lookup(input);
    }

    if (longest_length == 0 || longest_length > input.size() ||
        static_cast<size_t>(longest_value) >= normalized_.size()) {
      if (static_cast<unsigned char>(input[0]) < 0x80) {
        result.second = 1;
        result.first = std::string_view(input.data(), 1);
      } else {
        size_t length = 0;
        if (!utf8::IsValidUTF8(input, &length)) {
          result.second = 1;
          result.first = kReplacementChar;
        } else {
          result.second = length;
          result.first = std::string_view(input.data(), result.second);
        }
      }
    } else {
      result.second = longest_length;
      result.first = std::string_view(normalized_.data() + longest_value);
    }

    return result;
  }

  const NormalizerSpec* spec_ = nullptr;
  const DoubleArray* prefix_matcher_ = nullptr;
  DoubleArray trie_;
  std::string_view normalized_;

  bool add_dummy_prefix_ = true;
  bool remove_extra_whitespaces_ = true;
  bool escape_whitespaces_ = true;
  bool treat_whitespace_as_suffix_ = false;
};

uint64_t NextModelInstanceId() {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

class Model {
 public:
  using PieceVector =
      flatbuffers::Vector<flatbuffers::Offset<flatbuffers::String>>;

  explicit Model(std::string_view model_buffer);

  StatusCode status() const { return status_; }
  uint64_t instance_id() const { return instance_id_; }

  void Encode(std::string_view normalized, std::vector<int>* ids,
              std::vector<std::string_view>* pieces = nullptr,
              float alpha = 0.0f,
              const FunctionRef<float()>* uniform_sampler = nullptr) const;

  int PieceToId(std::string_view piece) const;
  std::string_view IdToPiece(int id) const {
    assert(id >= 0 && id < vocab_size());
    const auto* s = pieces_->Get(id);
    return std::string_view(s->c_str(), s->size());
  }
  // FlatBuffers stores scalar values in little-endian wire format. When reading
  // through raw pointers (scores_ / int_scores_), EndianScalar byte-swaps the
  // values on big-endian hosts while remaining a no-op on little-endian hosts.
  float GetScore(int id) const {
    return flatbuffers::EndianScalar(scores_[id]);
  }
  int32_t GetIntScore(int id) const {
    return flatbuffers::EndianScalar(int_scores_[id]);
  }
  bool IsUnknown(int id) const { return types_[id] == PieceType_UNKNOWN; }
  bool IsControl(int id) const { return types_[id] == PieceType_CONTROL; }
  bool IsByte(int id) const { return types_[id] == PieceType_BYTE; }

  bool IsUserDefined(int id) const {
    return types_[id] == PieceType_USER_DEFINED;
  }

  bool IsUnused(int id) const { return types_[id] == PieceType_UNUSED; }

  // Returns true if `id` is a non-surface token (`UNKNOWN`, `CONTROL`,
  // `UNUSED`, or `BYTE`) that should be excluded from the Unigram lattice and
  // direct-mapping shortcuts.
  bool IsInvisible(int id) const {
    if (id < 0) return true;
    const auto type = types_[id];
    return type != PieceType_NORMAL && type != PieceType_USER_DEFINED;
  }

  // Returns true if `id` is a reserved token (`UNKNOWN`, `CONTROL`, or `BYTE`)
  // that must not participate in BPE merges. `UNUSED` tokens are allowed to
  // merge as intermediate transition states and are resegmented afterward.
  bool IsReservedId(int id) const {
    if (id < 0) return true;
    return IsInvisible(id) && !IsUnused(id);
  }

  int piece_type(int id) const { return static_cast<int>(types_[id]); }
  int vocab_size() const { return pieces_->size(); }
  const PieceVector* pieces() const { return pieces_; }
  const int8_t* types() const { return types_; }
  int model_type() const { return static_cast<int>(model_type_); }
  int unk_id() const { return unk_id_; }
  int bos_id() const { return bos_id_; }
  int eos_id() const { return eos_id_; }
  int pad_id() const { return pad_id_; }
  float unk_score() const { return unk_score_; }

  std::string_view unk_piece() const {
    return unk_id_ < 0 ? "<unk>" : IdToPiece(unk_id_);
  }
  std::string_view unk_surface() const;

  bool add_dummy_prefix() const { return add_dummy_prefix_; }

  bool has_normalizer_spec() const {
    return model_proto_->normalizer_spec() != nullptr;
  }

  bool remove_extra_whitespaces() const {
    return normalizer_.remove_extra_whitespaces();
  }

  bool has_non_leading_space_symbol() const {
    return has_non_leading_space_symbol_;
  }

  // Returns true if `id` is guaranteed to encode as a single standalone token
  // when appearing as an isolated pre-split chunk, bypassing BPE merges.
  //
  // Note: `is_direct_mapping` is precomputed during `ToFlatbuffer()`
  // conversion by running `SentencePieceLiteProcessor`. Pre-converted BPE
  // `.spm.fb` models containing `UNUSED` pieces generated before `UNUSED` BPE
  // merge support was added must be re-converted so their direct-mapping flags
  // reflect intermediate `UNUSED` merges.
  bool IsDirectMapping(int id) const {
    if (id >= vocab_size() || IsInvisible(id)) return false;
    if (!model_proto_->has_direct_mappings()) return false;
    const auto* vector = model_proto_->is_direct_mapping();
    if (vector == nullptr) {
      return true;
    }
    return vector->Get(id) != 0;
  }

  // Lowers the symbol-count threshold below which BPE uses the linear-scan
  // agenda (0 forces the heap agenda for every chunk). Cannot exceed the
  // compile-time capacity `kLinearMergeMaxSymbols`.
  void SetLinearMergeMaxSymbolsForTesting(size_t max_symbols) {
    linear_merge_max_symbols_ = std::min(max_symbols, kLinearMergeMaxSymbols);
  }

  int ByteToId(unsigned char b) const { return byte_to_id_[b]; }

  int IdToByte(int id) const {
    if (!IsByte(id) || byte_fallback_start_id_ == -1) return -1;
    const int byte = id - byte_fallback_start_id_;
    return (byte >= 0 && byte < 256) ? byte : -1;
  }

  StatusCode PretokenizeAtSafeBoundaries(
      std::string_view normalized,
      FunctionRef<void(std::string_view)> receiver) const;
  StatusCode Normalize(std::string_view input, std::string* normalized,
                       std::vector<size_t>* offset = nullptr) const;
  bool CanSkipNormalization(std::string_view input) const {
    if (status_ != StatusCode::kOk) return false;
    if (!has_normalizer_spec()) return true;
    return normalizer_.CanSkipNormalization(input);
  }
  void EncodeChunk(std::string_view chunk, std::vector<int>* ids,
                   std::vector<std::string_view>* pieces = nullptr,
                   float alpha = 0.0f,
                   const FunctionRef<float()>* uniform_sampler = nullptr) const;

 private:
  template <typename Callback>
  void ForEachUnigramEdge(std::string_view rem, int mblen,
                          double unk_penalty_score, Callback&& callback) const {
    bool has_single_node = false;
    pieces_trie_.common_prefix_lookup(
        rem.substr(0, max_piece_len_), [&](int ret, size_t length) {
          if (IsInvisible(ret)) return;
          const double score =
              IsUserDefined(ret) ? GetUserDefinedScore(length) : GetScore(ret);
          callback(ret, static_cast<int>(length), score);
          if (!has_single_node && length == static_cast<size_t>(mblen)) {
            has_single_node = true;
          }
        });
    if (!has_single_node) {
      callback(unk_id_, mblen, unk_penalty_score);
    }
  }
  // Isolates `USER_DEFINED` symbols via left-to-right longest-prefix matching,
  // invoking `encode_span` on intervening spans and emitting each matched
  // `USER_DEFINED` symbol verbatim in between.
  template <typename EncodeSpan>
  void EncodeAroundUserDefined(std::string_view normalized,
                               std::vector<int>* ids,
                               std::vector<std::string_view>* pieces,
                               EncodeSpan&& encode_span) const {
    if (!prefix_matcher_trie_.has_array()) {
      encode_span(normalized);
      return;
    }
    StringScanner scanner(normalized);
    const char* span_start = scanner.data();
    while (!scanner.empty()) {
      const auto [ud_id, ud_len] = prefix_matcher_trie_.longest_prefix_lookup(
          scanner.remaining_view().substr(0, max_piece_len_));
      if (ud_len > 0 && IsUserDefined(ud_id)) {
        encode_span(std::string_view(span_start, scanner.data() - span_start));
        EmitPiece(ud_id, std::string_view(scanner.data(), ud_len), ids, pieces);
        scanner.Advance(ud_len);
        span_start = scanner.data();
      } else {
        scanner.Advance(scanner.NextLen());
      }
    }
    encode_span(std::string_view(span_start, scanner.data() - span_start));
  }
  void EncodeUnigram(
      std::string_view normalized, std::vector<int>* ids,
      std::vector<std::string_view>* pieces = nullptr, float alpha = 0.0f,
      const FunctionRef<float()>* uniform_sampler = nullptr) const;
  void SampleUnigram(std::string_view normalized, std::vector<int>* ids,
                     std::vector<std::string_view>* pieces, float alpha,
                     const FunctionRef<float()>& uniform_sampler) const;
  void EncodeBPE(std::string_view normalized, std::vector<int>* ids,
                 std::vector<std::string_view>* pieces = nullptr,
                 float alpha = 0.0f,
                 const FunctionRef<float()>* uniform_sampler = nullptr) const;
  void EncodeMaxMatch(
      std::string_view normalized, std::vector<int>* ids,
      std::vector<std::string_view>* pieces = nullptr, float alpha = 0.0f,
      const FunctionRef<float()>* uniform_sampler = nullptr) const;
  template <bool kReverse = false>
  void EmitPiece(int id, std::string_view piece, std::vector<int>* ids,
                 std::vector<std::string_view>* pieces = nullptr) const {
    if (id == unk_id_ && byte_fallback_start_id_ != -1) {
      const size_t len = piece.size();
      for (size_t i = 0; i < len; ++i) {
        const size_t byte_idx = kReverse ? (len - 1 - i) : i;
        ids->push_back(ByteToId(piece[byte_idx]));
        if (pieces != nullptr) {
          pieces->push_back(byte_idx == len - 1 ? piece : piece.substr(0, 0));
        }
      }
      return;
    }

    if (id != unk_id_ || ids->empty() || ids->back() != unk_id_) {
      ids->push_back(id);
      if (pieces != nullptr) pieces->push_back(piece);
      return;
    }

    if (pieces != nullptr && !pieces->empty()) {
      auto& back = pieces->back();
      back = kReverse
                 ? std::string_view(piece.data(), piece.size() + back.size())
                 : std::string_view(back.data(), back.size() + piece.size());
    }
  }

  StatusCode Initialize(std::string_view model_buffer);

  Normalizer normalizer_;
  const ModelProto* model_proto_ = nullptr;
  const PieceVector* pieces_ = nullptr;
  StatusCode status_ = StatusCode::kFailedPrecondition;
  DoubleArray pieces_trie_;
  DoubleArray prefix_matcher_trie_;
  DoubleArray char_bigram_trie_;

  int unk_id_ = 0;
  int bos_id_ = -1;
  int eos_id_ = -1;
  int pad_id_ = -1;
  bool add_dummy_prefix_ = true;
  bool has_non_leading_space_symbol_ = false;
  bool has_unused_ = false;
  float unk_score_ = 0.0;
  ModelType model_type_ = ModelType_UNIGRAM;
  const float* scores_ = nullptr;
  const int32_t* int_scores_ = nullptr;
  const int8_t* types_ = nullptr;
  size_t max_piece_len_ = 0;

  // `byte_to_id_[x]` (which equals `byte_fallback_start_id_ + x`) stores the
  // actual vocabulary symbol ID for raw byte `x` (0 <= x < 256).
  // If byte fallback is not enabled or not found in the vocabulary,
  // `byte_fallback_start_id_` is set to -1.
  int byte_to_id_[256];
  uint32_t root_ascii_table_[256];  // char_bigram_trie_ root transitions.
  int byte_fallback_start_id_ = -1;
  size_t linear_merge_max_symbols_ = kLinearMergeMaxSymbols;
  uint64_t instance_id_ = 0;
};

Model::Model(std::string_view model_buffer)
    : status_(StatusCode::kFailedPrecondition),
      instance_id_(NextModelInstanceId()) {
  status_ = Initialize(model_buffer);
}

StatusCode Model::Initialize(std::string_view model_buffer) {
  if (model_buffer.empty() ||
      model_buffer.size() >= static_cast<size_t>(FLATBUFFERS_MAX_BUFFER_SIZE) ||
      (reinterpret_cast<uintptr_t>(model_buffer.data()) %
       kModelBufferAlignment) != 0) {
    return StatusCode::kInvalidArgument;
  }

  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(model_buffer.data()),
      model_buffer.size());
  if (!VerifyModelProtoBuffer(verifier)) {
    return StatusCode::kInvalidArgument;
  }

  model_proto_ = GetModelProto(model_buffer.data());
  if (model_proto_ == nullptr || model_proto_->pieces() == nullptr) {
    return StatusCode::kInvalidArgument;
  }

  pieces_ = model_proto_->pieces();
  const size_t vocab_size = pieces_->size();

  unk_id_ = model_proto_->unk_id();
  bos_id_ = model_proto_->bos_id();
  eos_id_ = model_proto_->eos_id();
  pad_id_ = model_proto_->pad_id();
  const auto is_valid_special_id = [&](int id) {
    return id >= -1 && id < static_cast<int>(vocab_size);
  };
  if (!is_valid_special_id(unk_id_) || !is_valid_special_id(bos_id_) ||
      !is_valid_special_id(eos_id_) || !is_valid_special_id(pad_id_)) {
    return StatusCode::kInternal;
  }

  if (has_normalizer_spec()) {
    add_dummy_prefix_ = model_proto_->normalizer_spec()->add_dummy_prefix();
    LITE_RETURN_IF_ERROR(
        normalizer_.Initialize(model_proto_->normalizer_spec()));
  } else {
    add_dummy_prefix_ = true;
  }

  model_type_ = model_proto_->model_type();

  LITE_RETURN_IF_ERROR(InitializeTrie(
      model_proto_->pieces_trie_blob(), vocab_size,
      /*check_suffix_links=*/false, /*is_optional=*/false, &pieces_trie_));
  LITE_RETURN_IF_ERROR(
      InitializeTrie(model_proto_->prefix_matcher_trie_blob(), vocab_size,
                     /*check_suffix_links=*/false, /*is_optional=*/true,
                     &prefix_matcher_trie_));
  normalizer_.SetPrefixMatcher(&prefix_matcher_trie_);
  LITE_RETURN_IF_ERROR(InitializeTrie(
      model_proto_->char_bigram_trie_blob(), -1,
      /*check_suffix_links=*/true, /*is_optional=*/true, &char_bigram_trie_));

  const bool has_bigrams = char_bigram_trie_.has_array();
  const auto bigram_view = char_bigram_trie_.view();
  for (int i = 0; i < 256; ++i) {
    const char c = static_cast<char>(i);
    root_ascii_table_[i] =
        has_bigrams ? bigram_view.transition(0U, std::string_view(&c, 1))
                    : DoubleArray::View::kInvalidNodePos;
  }

  const auto has_vocab_size = [&](const auto* vector) {
    return vector != nullptr && vector->size() == vocab_size;
  };
  if (model_type_ == ModelType_BPE) {
    if (!has_vocab_size(model_proto_->int_scores())) {
      return StatusCode::kInternal;
    }
    int_scores_ = model_proto_->int_scores()->data();
  } else {
    if (!has_vocab_size(model_proto_->scores())) return StatusCode::kInternal;
    scores_ = model_proto_->scores()->data();
  }
  if (!has_vocab_size(model_proto_->types())) return StatusCode::kInternal;
  types_ = model_proto_->types()->data();
  if (model_proto_->is_direct_mapping() != nullptr &&
      !has_vocab_size(model_proto_->is_direct_mapping())) {
    return StatusCode::kInternal;
  }

  // `pieces` and `pieces_trie_` must agree 1-to-1.
  max_piece_len_ = 0;
  for (size_t i = 0; i < vocab_size; ++i) {
    const auto* piece_obj = pieces_->Get(i);
    if (piece_obj == nullptr || piece_obj->size() > kMaxPieceLength) {
      return StatusCode::kInternal;
    }
    const std::string_view piece(piece_obj->c_str(), piece_obj->size());
    const int id = pieces_trie_.exact_lookup(piece);
    if (id < 0 || id >= static_cast<int>(vocab_size) ||
        id != static_cast<int>(i)) {
      return StatusCode::kInternal;
    }
    max_piece_len_ = std::max(max_piece_len_, piece.size());
    if (IsUnused(i)) {
      has_unused_ = true;
    }
    if (!has_non_leading_space_symbol_ && !IsControl(i) && !IsUnknown(i)) {
      std::string_view rem = piece;
      if (rem.starts_with(kSpaceSymbol)) {
        rem.remove_prefix(kSpaceSymbol.size());
      }
      if (rem.find(kSpaceSymbol) != std::string_view::npos) {
        has_non_leading_space_symbol_ = true;
      }
    }
  }

  if (model_proto_->unk_surface() != nullptr &&
      model_proto_->unk_surface()->size() > kMaxPieceLength) {
    return StatusCode::kInternal;
  }

  // unk_score = min normal score - penalty; reject NaN/Inf for the Viterbi DP.
  float min_score = FLT_MAX;
  if (model_type_ != ModelType_BPE) {
    for (int i = 0; i < static_cast<int>(vocab_size); ++i) {
      float score = model_proto_->scores()->Get(i);
      if (std::isnan(score) || std::isinf(score)) {
        return StatusCode::kInternal;
      }
      const auto type = model_proto_->types()->Get(i);
      if (type == PieceType_DEFAULT || type == PieceType_NORMAL) {
        min_score = std::min(min_score, score);
      }
    }
  }
  unk_score_ = min_score - kUnkPenalty;

  // Byte fallback ("<0x00>".."<0xFF>") requires 256 contiguous BYTE ids.
  std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);
  const int first_byte_id = pieces_trie_.exact_lookup(ByteToPiece(0));
  if (first_byte_id >= 0 && first_byte_id < static_cast<int>(vocab_size) &&
      IsByte(first_byte_id)) {
    byte_fallback_start_id_ = first_byte_id;
    for (int i = 0; i < 256; ++i) {
      const int id = pieces_trie_.exact_lookup(ByteToPiece(i));
      if (id == -1 || id != byte_fallback_start_id_ + i || !IsByte(id)) {
        return StatusCode::kInternal;
      }
      byte_to_id_[i] = id;
    }
  } else {
    byte_fallback_start_id_ = -1;
  }

  if (unk_id_ == -1 && byte_fallback_start_id_ == -1) {
    return StatusCode::kInternal;
  }

  return StatusCode::kOk;
}

std::string_view Model::unk_surface() const {
  if (model_proto_ == nullptr || model_proto_->unk_surface() == nullptr) {
    return " \xe2\x81\x87 ";
  }
  const auto* s = model_proto_->unk_surface();
  return std::string_view(s->c_str(), s->size());
}

int Model::PieceToId(std::string_view piece) const {
  const int id = pieces_trie_.exact_lookup(piece);
  return id == -1 ? unk_id_ : id;
}

void Model::EncodeChunk(std::string_view chunk, std::vector<int>* ids,
                        std::vector<std::string_view>* pieces, float alpha,
                        const FunctionRef<float()>* uniform_sampler) const {
  if (model_type_ == ModelType_BPE) {
    // Direct-mapping shortcut: the chunk is known to encode as one token.
    if (uniform_sampler == nullptr) {
      if (const int id = pieces_trie_.exact_lookup(chunk);
          IsDirectMapping(id)) {
        ids->push_back(id);
        if (pieces != nullptr) pieces->push_back(chunk);
        return;
      }
    }
    EncodeBPE(chunk, ids, pieces, alpha, uniform_sampler);
  } else if (model_type_ == ModelType_MAXMATCH) {
    EncodeMaxMatch(chunk, ids, pieces, alpha, uniform_sampler);
  } else {
    EncodeUnigram(chunk, ids, pieces, alpha, uniform_sampler);
  }
}

void Model::Encode(std::string_view normalized, std::vector<int>* ids,
                   std::vector<std::string_view>* pieces, float alpha,
                   const FunctionRef<float()>* uniform_sampler) const {
  if (status_ != StatusCode::kOk || normalized.empty()) return;
  // Char-bigram pre-tokenization bounds BPE heap merges and keeps Unigram
  // sampling's backward DP buffer small (typically stack-allocated) while
  // preserving the exact full-sequence distribution; deterministic Unigram
  // Viterbi is already single-pass linear with a fixed-window ring buffer.
  const bool use_pretokenization =
      char_bigram_trie_.has_array() &&
      (model_type_ == ModelType_BPE ||
       (model_type_ != ModelType_MAXMATCH && uniform_sampler != nullptr &&
        alpha > 0.0f));
  if (!use_pretokenization) {
    EncodeChunk(normalized, ids, pieces, alpha, uniform_sampler);
    return;
  }
  PretokenizeAtSafeBoundaries(normalized, [&](std::string_view chunk) {
    if (!chunk.empty()) EncodeChunk(chunk, ids, pieces, alpha, uniform_sampler);
  });
}

StatusCode Model::Normalize(std::string_view input, std::string* normalized,
                            std::vector<size_t>* offset) const {
  if (status_ != StatusCode::kOk) return status_;
  return normalizer_.Normalize(input, normalized, offset);
}

StatusCode Model::PretokenizeAtSafeBoundaries(
    std::string_view normalized,
    FunctionRef<void(std::string_view)> receiver) const {
  if (normalized.empty()) return StatusCode::kOk;
  if (!char_bigram_trie_.has_array()) {
    receiver(normalized);
    return StatusCode::kOk;
  }
  auto trie = char_bigram_trie_.view();

  auto get_root_node_pos = [this, &trie](std::string_view piece) -> uint32_t {
    if (piece.size() == 1) {
      return root_ascii_table_[static_cast<unsigned char>(piece[0])];
    }
    return trie.transition(0U, piece);
  };

  StringScanner scanner(normalized);
  const char* chunk_start = scanner.data();
  std::string_view prev_char = scanner.ConsumeNext();
  uint32_t prev_node_pos = get_root_node_pos(prev_char);
  bool prev_is_ascii_alpha =
      prev_char.size() == 1 &&
      static_cast<unsigned>((prev_char[0] | 0x20) - 'a') <= ('z' - 'a');

  while (!scanner.empty()) {
    if (static_cast<unsigned char>(*scanner.data()) < 0x80 &&
        scanner.remaining_view().size() >= 8) {
      // 64-bit SWAR fast-forward for 8 contiguous ASCII letters ('a'-'z',
      // 'A'-'Z').
      const uint64_t val = LoadLe64(scanner.data());
      const uint64_t lower = val | 0x2020202020202020ULL;
      const uint64_t sub = lower - 0x6161616161616161ULL;
      const uint64_t bad_mask =
          (val | sub | (0x7A7A7A7A7A7A7A7AULL - lower)) & 0x8080808080808080ULL;
      const int count =
          (bad_mask == 0) ? 8
                          : static_cast<int>(FirstMatchedByteOffset(bad_mask));
      if (count > 0) {
        if (!prev_is_ascii_alpha &&
            (prev_node_pos == DoubleArray::View::kInvalidNodePos ||
             trie.leaf_value(trie.transition(
                 prev_node_pos, std::string_view(scanner.data(), 1))) < 0)) {
          receiver(std::string_view(chunk_start, scanner.data() - chunk_start));
          chunk_start = scanner.data();
        }
        prev_is_ascii_alpha = true;
        scanner.Advance(count);
        prev_node_pos =
            root_ascii_table_[static_cast<unsigned char>(scanner.data()[-1])];
        continue;
      }
    }

    const char* curr_pos = scanner.data();
    std::string_view curr_char = scanner.ConsumeNext();

    int next_node_pos = -1;
    if (prev_node_pos != DoubleArray::View::kInvalidNodePos) {
      uint32_t curr_node = trie.transition(prev_node_pos, curr_char);
      next_node_pos = trie.leaf_value(curr_node);
    }

    if (next_node_pos >= 0) {
      prev_node_pos = static_cast<uint32_t>(next_node_pos);
    } else {
      receiver(std::string_view(chunk_start, curr_pos - chunk_start));
      chunk_start = curr_pos;
      prev_node_pos = get_root_node_pos(curr_char);
    }
    prev_is_ascii_alpha = false;
  }

  if (chunk_start < scanner.data()) {
    receiver(std::string_view(chunk_start, scanner.data() - chunk_start));
  }

  return StatusCode::kOk;
}

void Model::EncodeUnigram(std::string_view normalized, std::vector<int>* ids,
                          std::vector<std::string_view>* pieces, float alpha,
                          const FunctionRef<float()>* uniform_sampler) const {
  if (uniform_sampler != nullptr && alpha > 0.0f) {
    SampleUnigram(normalized, ids, pieces, alpha, *uniform_sampler);
    return;
  }

  struct BackPtr {
    int id = -1;
    int starts_at = -1;
  };

  const int size = normalized.size();
  const double unk_penalty_score = unk_score();
  InlineVector<BackPtr, 128> backptrs(size + 1);
  const size_t max_len = std::max<size_t>(max_piece_len_, 4);
  const size_t window = std::bit_ceil(max_len + 1);
  const size_t mask = window - 1;
  // Sliding ring buffer of active Viterbi scores, indexed by `pos & mask`.
  // Scores are accumulated in `double` (53-bit significand) so typical float32
  // log-probabilities sum without precision loss on long inputs or tie-break
  // drift across chunk boundaries, eliminating score re-centering.
  // - Active window: every match is at most `max_len` bytes long, so we only
  //   ever read or write `[starts_at, starts_at + max_len]`. Since
  //   `window > max_len`, those positions map to distinct slots.
  // - Slot reuse: `backptrs` has one entry per byte initialized to
  //   `starts_at == -1`, so the first visit to any position overwrites its
  //   reused score slot without reading the old value.
  // - Short inputs: `window` is sized for the model's longest piece, so when
  //   the input (`size + 1` positions) is shorter than `window`, capping
  //   `scores` at `size + 1` avoids allocating or zeroing unused slots. Every
  //   position satisfies `pos <= size < window`, so `pos & mask` is unchanged
  //   and stays within `scores.size()`.
  InlineVector<double, 128> scores(
      std::min<size_t>(window, static_cast<size_t>(size) + 1), 0.0);
  int starts_at = 0;
  StringScanner scanner(normalized);
  while (starts_at < size) {
    const double best_score = scores[static_cast<size_t>(starts_at) & mask];
    const int mblen = static_cast<int>(scanner.NextLen());
    ForEachUnigramEdge(scanner.remaining_view(), mblen, unk_penalty_score,
                       [&](int id, int length, double score) {
                         const int end_pos = starts_at + length;
                         BackPtr& dst = backptrs[end_pos];
                         double& dst_score =
                             scores[static_cast<size_t>(end_pos) & mask];
                         const double candidate = score + best_score;
                         if (dst.starts_at == -1 || candidate > dst_score) {
                           dst_score = candidate;
                           dst.starts_at = starts_at;
                           dst.id = id;
                         }
                       });
    starts_at += mblen;
    scanner.Advance(mblen);
  }

  const size_t start_ids_index = ids->size();
  const size_t start_pieces_index = pieces != nullptr ? pieces->size() : 0;
  int ends_at = size;
  while (ends_at > 0) {
    const BackPtr& node = backptrs[ends_at];
    EmitPiece<true>(node.id,
                    normalized.substr(node.starts_at, ends_at - node.starts_at),
                    ids, pieces);
    ends_at = node.starts_at;
  }
  std::reverse(ids->begin() + start_ids_index, ids->end());
  if (pieces != nullptr) {
    std::reverse(pieces->begin() + start_pieces_index, pieces->end());
  }
}

// Draws a segmentation `S` with probability proportional to `P(S)^alpha`
// (Kudo, 2018) using lattice-free Backward-Filtering, Forward-Sampling in
// O(N) memory. Both passes query `pieces_trie_` forward for outgoing edges.
// `USER_DEFINED` symbols are isolated via `EncodeAroundUserDefined` so they
// are never split during sampling.
void Model::SampleUnigram(std::string_view normalized, std::vector<int>* ids,
                          std::vector<std::string_view>* pieces, float alpha,
                          const FunctionRef<float()>& uniform_sampler) const {
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  auto log_add = [](double a, double b) {
    if (a < b) std::swap(a, b);
    if (b == kNegInf || !std::isfinite(a) || a - b > 40.0) return a;
    return a + std::log1p(std::exp(b - a));
  };

  const double alpha_d = static_cast<double>(alpha);
  const double unk_penalty_score = unk_score();

  EncodeAroundUserDefined(normalized, ids, pieces, [&](std::string_view span) {
    if (span.empty()) return;
    const int size = static_cast<int>(span.size());

    // `backward[pos]` = log sum_{paths pos -> size} exp(alpha * score(path)).
    // Non-boundary interior bytes of multi-byte UTF-8 characters stay `-inf`.
    InlineVector<double, 128> backward(static_cast<size_t>(size) + 1, kNegInf);
    for (StringScanner s(span); !s.empty(); s.Advance(s.NextLen())) {
      backward[s.data() - span.data()] = 0.0;
    }
    backward[size] = 0.0;

    // Pass 1 (Backward-Filtering): fill `backward` right-to-left.
    for (int pos = size - 1, next_pos = size; pos >= 0; --pos) {
      if (backward[pos] == kNegInf) continue;
      const int mblen = next_pos - pos;
      next_pos = pos;
      double acc = kNegInf;
      ForEachUnigramEdge(span.substr(pos), mblen, unk_penalty_score,
                         [&](int /*id*/, int length, double score) {
                           const double tail = backward[pos + length];
                           if (tail != kNegInf) {
                             acc = log_add(acc, alpha_d * score + tail);
                           }
                         });
      backward[pos] = acc;
    }

    // Pass 2 (Forward-Sampling): draw one outgoing edge per step.
    for (StringScanner scanner(span); !scanner.empty();) {
      const int pos = static_cast<int>(scanner.data() - span.data());
      const int mblen = static_cast<int>(scanner.NextLen());
      const double z = backward[pos];
      const float raw_u = uniform_sampler();
      double r = (raw_u > 0.0f) ? std::min<double>(raw_u, 1.0) : 0.0;
      int chosen_id = unk_id_;
      int chosen_len = mblen;
      ForEachUnigramEdge(scanner.remaining_view(), mblen, unk_penalty_score,
                         [&](int id, int length, double score) {
                           const double tail = backward[pos + length];
                           if (tail == kNegInf || r < 0.0) return;
                           const double p =
                               std::exp(alpha_d * score + tail - z);
                           if (p > 0.0) {
                             chosen_id = id;
                             chosen_len = length;
                             r -= p;
                           }
                         });
      EmitPiece<false>(chosen_id, span.substr(pos, chosen_len), ids, pieces);
      scanner.Advance(chosen_len);
    }
  });
}

namespace {

// Merge candidate for the adjacent pair (symbols[left], symbols[left].next).
struct MergeCandidate {
  int32_t int_score = 0;  // BPE rank score. large is better.
  int id = -1;            // vocabulary token ID of the merged piece, or -1.
  // Cached Trie node position for the merged symbol piece.
  uint32_t trie_node_pos = DoubleArray::View::kInvalidNodePos;

  bool valid() const { return id != -1; }
};

struct Symbol {
  std::string_view piece;
  int prev;             // prev index of this symbol. -1 for BOS.
  int next;             // next index of this symbol. -1 for EOS.
  int32_t id : 31;      // vocab id of this symbol.
  uint32_t freeze : 1;  // Use 32-bit integer type so MSVC packs with `id`.
  // Cached Trie node position for `piece`, enabling direct 1-step Trie
  // transitions from the left symbol's node when merging adjacent symbols.
  uint32_t trie_node_pos = DoubleArray::View::kInvalidNodePos;
};

// Agenda for short chunks: one candidate slot per left symbol, best found by a
// linear scan over live symbols (ties: leftmost, via scan order and strict
// `>`).
class LinearAgenda {
 public:
  explicit LinearAgenda(const Symbol* symbols) : symbols_(symbols) {}

  // Replaces the candidate for `left`. An invalid candidate removes it.
  void Update(int left, const MergeCandidate& candidate) {
    candidates_[left] = candidate;
  }

  // Pops the best candidate into (`left`, `candidate`). False if empty.
  bool PopBest(int* left, MergeCandidate* candidate) {
    // Symbol 0 is never removed, so walking `next` from 0 visits exactly the
    // live symbols in order.
    int best = -1;
    for (int i = 0; i != -1; i = symbols_[i].next) {
      if (candidates_[i].valid() &&
          (best == -1 ||
           candidates_[i].int_score > candidates_[best].int_score)) {
        best = i;
      }
    }
    if (best == -1) return false;
    *left = best;
    *candidate = candidates_[best];
    candidates_[best].id = -1;
    return true;
  }

 private:
  const Symbol* symbols_;
  MergeCandidate candidates_[kLinearMergeMaxSymbols];
};

// Agenda for long chunks: a binary max-heap with lazy invalidation. Entries
// whose symbols were modified by a prior merge are skipped on pop.
class HeapAgenda {
 private:
  struct SymbolPair {
    MergeCandidate candidate;
    uint32_t left;      // left index of this pair
    int right;          // right index of this pair
    unsigned int size;  // length of this piece
  };
  static_assert(sizeof(SymbolPair) <= 24,
                "SymbolPair size should not exceed 24 bytes without padding.");

  struct SymbolPairComparator {
    bool operator()(const SymbolPair& h1, const SymbolPair& h2) const {
      if (h1.candidate.int_score != h2.candidate.int_score) {
        return h1.candidate.int_score < h2.candidate.int_score;
      }
      return h1.left > h2.left;
    }
  };

 public:
  HeapAgenda(const Symbol* symbols, size_t size) : symbols_(symbols) {
    agenda_.reserve(size);
  }

  void Update(int left, const MergeCandidate& candidate) {
    if (!candidate.valid()) return;
    const int right = symbols_[left].next;
    agenda_.push_back(
        SymbolPair{candidate, static_cast<uint32_t>(left), right,
                   static_cast<unsigned int>(symbols_[left].piece.size() +
                                             symbols_[right].piece.size())});
    if (heapified_) {
      std::push_heap(agenda_.begin(), agenda_.end(),  // NOLINT
                     SymbolPairComparator());
    }
  }

  bool PopBest(int* left, MergeCandidate* candidate) {
    if (!heapified_) {
      // Initial candidates are pushed in bulk; heapify once in O(N).
      std::make_heap(agenda_.begin(), agenda_.end(),  // NOLINT
                     SymbolPairComparator());
      heapified_ = true;
    }
    while (!agenda_.empty()) {
      std::pop_heap(agenda_.begin(), agenda_.end(),  // NOLINT
                    SymbolPairComparator());
      const SymbolPair top = agenda_.back();
      agenda_.pop_back();
      // O(1) lazy invalidation: a size mismatch means one of the symbols was
      // modified by a prior merge.
      const Symbol& l = symbols_[top.left];
      const Symbol& r = symbols_[top.right];
      if (l.piece.empty() || r.piece.empty() ||
          l.piece.size() + r.piece.size() != top.size) {
        continue;
      }
      *left = top.left;
      *candidate = top.candidate;
      return true;
    }
    return false;
  }

 private:
  const Symbol* symbols_;
  InlineVector<SymbolPair, 64> agenda_;
  bool heapified_ = false;
};

static_assert(sizeof(Symbol) <= 32, "Symbol size should not exceed 32 bytes.");
}  // namespace

void Model::EncodeBPE(std::string_view normalized, std::vector<int>* ids,
                      std::vector<std::string_view>* pieces, float alpha,
                      const FunctionRef<float()>* uniform_sampler) const {
  if (normalized.empty()) {
    return;
  }

  InlineVector<Symbol, 64> symbols;
  symbols.reserve(normalized.size());

  const auto trie_view = pieces_trie_.view();

  StringScanner scanner(normalized);
  int index = 0;
  while (!scanner.empty()) {
    Symbol s;
    size_t mblen = 0;
    int matched_id = -1;
    if (prefix_matcher_trie_.has_array()) {
      std::tie(matched_id, mblen) =
          prefix_matcher_trie_.longest_prefix_lookup(scanner.remaining_view());
    }
    if (mblen > 0 && IsUserDefined(matched_id)) {
      s.piece = std::string_view(scanner.data(), mblen);
      s.id = matched_id;
      s.freeze = true;
      s.trie_node_pos = DoubleArray::View::kInvalidNodePos;
    } else {
      mblen = scanner.NextLen();
      s.piece = std::string_view(scanner.data(), mblen);
      s.trie_node_pos = trie_view.transition(0U, s.piece);
      const int id = trie_view.leaf_value(s.trie_node_pos);
      s.id = (id == -1 || IsInvisible(id)) ? unk_id_ : id;
      s.freeze = false;
    }
    s.prev = index == 0 ? -1 : index - 1;
    scanner.Advance(mblen);
    s.next = scanner.empty() ? -1 : index + 1;
    ++index;
    symbols.emplace_back(s);
  }

  if (symbols.empty()) {
    return;
  }

  // Reverse merge rules, lazily allocated only when an UNUSED piece is queued.
  // key: merged UNUSED piece, value: byte length of its left child.
  // Recorded when a pair is queued (not when merged) to match canonical
  // SentencePiece, where later entries overwrite earlier ones.
  std::unique_ptr<std::unordered_map<std::string_view, size_t>> rev_merge;

  const bool has_unused = has_unused_;
  // Hot loops use a raw pointer so the compiler can keep symbol loads in
  // registers across agenda updates (no InlinedVector indirection).
  Symbol* SPM_LITE_RESTRICT syms = symbols.data();
  const size_t num_symbols = symbols.size();

  // Computes the merge candidate for (syms[left], syms[left].next).
  // `UNUSED` pieces may merge as intermediate states; their reverse rule is
  // recorded here (i.e. when the pair is queued, not when it is merged) to
  // match canonical SentencePiece, where later entries overwrite earlier ones.
  auto make_candidate = [this, &trie_view, syms, &rev_merge,
                         has_unused](int left) SPM_LITE_ALWAYS_INLINE {
    MergeCandidate candidate;
    const int right = syms[left].next;
    if (right == -1) return candidate;
    const Symbol& left_symbol = syms[left];
    const Symbol& right_symbol = syms[right];
    if (left_symbol.freeze || right_symbol.freeze) return candidate;
    const uint32_t node_pos =
        trie_view.transition(left_symbol.trie_node_pos, right_symbol.piece);
    if (node_pos == DoubleArray::View::kInvalidNodePos) return candidate;
    const int id = trie_view.leaf_value(node_pos);
    if (id == -1 || (has_unused ? IsReservedId(id) : IsInvisible(id))) {
      return candidate;
    }
    if (has_unused && IsUnused(id)) {
      if (rev_merge == nullptr) {
        rev_merge =
            std::make_unique<std::unordered_map<std::string_view, size_t>>();
      }
      const std::string_view piece(
          left_symbol.piece.data(),
          left_symbol.piece.size() + right_symbol.piece.size());
      (*rev_merge)[piece] = left_symbol.piece.size();
    }
    candidate.id = id;
    candidate.int_score = GetIntScore(id);
    candidate.trie_node_pos = node_pos;
    return candidate;
  };

  // Greedy merge loop shared by both agenda types: repeatedly merge the
  // adjacent pair with the largest `int_score` (ties broken by the leftmost
  // position) until no mergeable pair remains.
  auto run_merges = [&](auto& agenda) {
    for (size_t left = 0; left + 1 < num_symbols; ++left) {
      agenda.Update(left, make_candidate(left));
    }

    const bool has_sampler = (uniform_sampler != nullptr);
    int left;
    MergeCandidate candidate;
    while (agenda.PopBest(&left, &candidate)) {
      // BPE-Dropout: a dropped pair stays out of the agenda until one of its
      // symbols is modified by a neighboring merge.
      if (has_sampler && (*uniform_sampler)() < alpha) continue;

      Symbol& left_symbol = syms[left];
      const int right = left_symbol.next;
      Symbol& right_symbol = syms[right];
      left_symbol.piece = std::string_view(
          left_symbol.piece.data(),
          left_symbol.piece.size() + right_symbol.piece.size());
      left_symbol.id = candidate.id;
      left_symbol.trie_node_pos = candidate.trie_node_pos;
      right_symbol.piece = std::string_view();

      left_symbol.next = right_symbol.next;
      if (left_symbol.next != -1) {
        syms[left_symbol.next].prev = left;
      }

      // Only the merged symbol and its left neighbor have new right-hand pairs.
      if (left_symbol.prev != -1) {
        agenda.Update(left_symbol.prev, make_candidate(left_symbol.prev));
      }
      agenda.Update(left, make_candidate(left));
    }
  };

  // BPE-Dropout (Provilkov et al., ACL 2020): `alpha` is the probability (p in
  // [0, 1]) of dropping a merge. When alpha >= 1.0f, 100% of merges are
  // skipped, so we bypass agenda creation and directly output initial symbols.
  if (alpha < 1.0f) {
    if (num_symbols <= linear_merge_max_symbols_) {
      LinearAgenda agenda(syms);
      run_merges(agenda);
    } else {
      HeapAgenda agenda(syms, num_symbols);
      run_merges(agenda);
    }
  }

  if (rev_merge == nullptr) {
    for (int index = 0; index != -1; index = syms[index].next) {
      if (!syms[index].piece.empty()) {
        EmitPiece(syms[index].id, syms[index].piece, ids, pieces);
      }
    }
    return;
  }

  // Limit recursion depth to prevent stack overflow on malicious models
  // with extremely deep BPE merge chains.
  constexpr int kMaxBpeResegmentDepth = 100;

  auto resegment = [this, &rev_merge, ids, pieces](auto& self,
                                                   std::string_view w, int id,
                                                   int depth) -> void {
    if (id >= 0 && IsUnused(id) && depth <= kMaxBpeResegmentDepth) {
      if (const auto it = rev_merge->find(w); it != rev_merge->end()) {
        const std::string_view l = w.substr(0, it->second);
        const std::string_view r = w.substr(it->second);
        self(self, l, pieces_trie_.exact_lookup(l), depth + 1);
        self(self, r, pieces_trie_.exact_lookup(r), depth + 1);
        return;
      }
    }
    EmitPiece((id < 0 || IsInvisible(id)) ? unk_id_ : id, w, ids, pieces);
  };

  for (int index = 0; index != -1; index = syms[index].next) {
    if (!syms[index].piece.empty()) {
      resegment(resegment, syms[index].piece, syms[index].id, 0);
    }
  }
}

void Model::EncodeMaxMatch(std::string_view normalized, std::vector<int>* ids,
                           std::vector<std::string_view>* pieces, float alpha,
                           const FunctionRef<float()>* uniform_sampler) const {
  if (normalized.empty()) return;

  const bool has_sampler = (uniform_sampler != nullptr && alpha > 0.0f);

  auto encode_span = [&](std::string_view span) {
    StringScanner scanner(span);
    while (!scanner.empty()) {
      int id = -1;
      size_t len = 0;
      const std::string_view rem =
          scanner.remaining_view().substr(0, max_piece_len_);
      if (has_sampler) {
        // MaxMatch-Dropout: always accept the shortest match (`id == -1`) and
        // accept each longer match independently with probability `1 - alpha`,
        // yielding P(m_k) = (1 - alpha) * alpha^(n - 1 - k) for k >= 1.
        pieces_trie_.common_prefix_lookup(rem, [&](int ret, size_t l) {
          if (IsInvisible(ret)) return;
          if (id == -1 || (alpha < 1.0f && (*uniform_sampler)() >= alpha)) {
            id = ret;
            len = l;
          }
        });
      } else {
        pieces_trie_.common_prefix_lookup(rem, [&](int ret, size_t l) {
          if (!IsInvisible(ret)) {
            id = ret;
            len = l;
          }
        });
      }
      if (id == -1) {
        id = unk_id_;
        len = scanner.NextLen();
      }
      EmitPiece(id, std::string_view(scanner.data(), len), ids, pieces);
      scanner.Advance(len);
    }
  };

  EncodeAroundUserDefined(normalized, ids, pieces, encode_span);
}

SentencePieceLiteProcessor::SentencePieceLiteProcessor(
    std::string_view buffer) {
  model_ = std::make_unique<Model>(buffer);
  status_ = model_->status();
  if (status_ != StatusCode::kOk) model_.reset();
}

SentencePieceLiteProcessor::SentencePieceLiteProcessor(
    std::shared_ptr<std::string> shared_buffer)
    : shared_buffer_(std::move(shared_buffer)) {
  if (shared_buffer_ == nullptr) {
    status_ = StatusCode::kInvalidArgument;
    return;
  }
  model_ = std::make_unique<Model>(*shared_buffer_);
  status_ = model_->status();
  if (status_ != StatusCode::kOk) model_.reset();
}

SentencePieceLiteProcessor::~SentencePieceLiteProcessor() = default;

StatusCode SentencePieceLiteProcessor::status() const { return status_; }

uint64_t SentencePieceLiteProcessor::instance_id() const {
  return model_ ? model_->instance_id() : 0;
}

namespace {
// Common argument validation for the public entry points: a loaded model, a
// non-null output, and an input within `kMaxInputLength`.
StatusCode CheckArgs(const Model* model, bool has_output, size_t input_size) {
  if (model == nullptr) return StatusCode::kFailedPrecondition;
  if (!has_output || input_size > kMaxInputLength) {
    return StatusCode::kInvalidArgument;
  }
  return StatusCode::kOk;
}

template <typename EncodeFunc>
StatusCode EncodeNormalizedHelper(const Model* model,
                                  std::string_view normalized,
                                  std::vector<int>* ids,
                                  std::vector<std::string_view>* pieces,
                                  EncodeFunc&& encode_func) {
  LITE_RETURN_IF_ERROR(CheckArgs(model, ids != nullptr, normalized.size()));
  ids->clear();
  if (pieces != nullptr) pieces->clear();
  if (normalized.empty()) return StatusCode::kOk;

  encode_func();
  return StatusCode::kOk;
}
}  // namespace

StatusCode SentencePieceLiteProcessor::Normalize(
    std::string_view input, std::string* output,
    std::vector<size_t>* offset) const {
  LITE_RETURN_IF_ERROR(
      CheckArgs(model_.get(), output != nullptr, input.size()));
  return model_->Normalize(input, output, offset);
}

bool SentencePieceLiteProcessor::CanSkipNormalization(
    std::string_view input) const {
  return model_ != nullptr && input.size() <= kMaxInputLength &&
         model_->CanSkipNormalization(input);
}

StatusCode SentencePieceLiteProcessor::Encode(std::string_view input,
                                              std::vector<int>* ids) const {
  if (CanSkipNormalization(input)) {
    return EncodeNormalized(input, ids);
  }
  std::string normalized;
  LITE_RETURN_IF_ERROR(Normalize(input, &normalized));
  return EncodeNormalized(normalized, ids);
}

StatusCode SentencePieceLiteProcessor::EncodeNormalized(
    std::string_view normalized, std::vector<int>* ids,
    std::vector<std::string_view>* pieces) const {
  return EncodeNormalizedHelper(model_.get(), normalized, ids, pieces, [&] {
    model_->Encode(normalized, ids, pieces);
  });
}

StatusCode SentencePieceLiteProcessor::EncodeNormalizedChunk(
    std::string_view normalized_chunk, std::vector<int>* ids,
    std::vector<std::string_view>* pieces) const {
  return EncodeNormalizedHelper(
      model_.get(), normalized_chunk, ids, pieces,
      [&] { model_->EncodeChunk(normalized_chunk, ids, pieces); });
}

StatusCode SentencePieceLiteProcessor::SampleNormalized(
    std::string_view normalized, float alpha,
    FunctionRef<float()> uniform_sampler, std::vector<int>* ids,
    std::vector<std::string_view>* pieces) const {
  if (alpha < 0.0f || !std::isfinite(alpha)) {
    return StatusCode::kInvalidArgument;
  }
  const FunctionRef<float()>* sampler_ptr =
      (alpha == 0.0f) ? nullptr : &uniform_sampler;
  return EncodeNormalizedHelper(model_.get(), normalized, ids, pieces, [&] {
    model_->Encode(normalized, ids, pieces, alpha, sampler_ptr);
  });
}

StatusCode SentencePieceLiteProcessor::PretokenizeAtSafeBoundaries(
    std::string_view normalized,
    FunctionRef<void(std::string_view)> receiver) const {
  LITE_RETURN_IF_ERROR(CheckArgs(model_.get(), true, normalized.size()));
  return model_->PretokenizeAtSafeBoundaries(normalized, receiver);
}

StatusCode SentencePieceLiteProcessor::Decode(
    Span<const int> ids, std::string* output,
    std::vector<std::string_view>* pieces) const {
  LITE_RETURN_IF_ERROR(CheckArgs(model_.get(), output != nullptr, ids.size()));
  const int* const ids_data = ids.data();
  const size_t ids_size = ids.size();
  output->clear();
  output->reserve(ids_size);
  if (pieces != nullptr) pieces->assign(ids_size, std::string_view());

  // Store temporary byte offsets in pieces->data() via reinterpret_cast to
  // avoid heap allocations and resolve them to string_views after decoding.
  // +1/-1 offset prevents 0x0 nullptr assertions in libc++ std::string_view
  // hardening.
  auto set_offset = [pieces](size_t idx, size_t begin, size_t end) {
    if (pieces != nullptr) {
      (*pieces)[idx] = std::string_view(
          reinterpret_cast<const char*>(static_cast<uintptr_t>(begin + 1)),
          end - begin);
    }
  };

  InlineVector<unsigned char, 64> accumulated_bytes;
  size_t first_byte_index = 0;

  // Keep the !accumulated_bytes.empty() guard at each call site. Clang emits
  // flush_bytes out of line, so checking inline skips a call on normal tokens.
  // Capture output and pieces by value to avoid pinning them to stack slots.
  auto flush_bytes = [&accumulated_bytes, &first_byte_index, output, pieces,
                      set_offset]() {
    if (accumulated_bytes.empty()) return;
    size_t offset = 0;
    while (offset < accumulated_bytes.size()) {
      std::string_view bytes_view(
          reinterpret_cast<const char*>(accumulated_bytes.data() + offset),
          accumulated_bytes.size() - offset);
      size_t consumed = 0;
      if (pieces == nullptr) {
        consumed = utf8::SpanStructurallyValid(bytes_view);
        if (consumed > 0) {
          output->append(bytes_view.data(), consumed);
        } else {
          output->append(kReplacementChar);
          consumed = 1;
        }
      } else {
        const bool is_valid = utf8::IsValidUTF8(bytes_view, &consumed);
        const size_t char_begin = output->size();
        if (!is_valid) {
          output->append(kReplacementChar);
        } else {
          output->append(bytes_view.data(), consumed);
        }
        const size_t char_end = output->size();
        for (size_t j = 0; j < consumed; ++j) {
          set_offset(first_byte_index + offset + j, char_begin,
                     (j == consumed - 1) ? char_end : char_begin);
        }
      }
      offset += consumed;
    }
    accumulated_bytes.clear();
  };

  const Model& model = *model_;
  const Model::PieceVector* const pieces_vec = model.pieces();
  const int8_t* const types = model.types();
  const uint32_t vocab_size = static_cast<uint32_t>(pieces_vec->size());
  const bool remove_extra_ws = model.remove_extra_whitespaces();
  bool strip_bos_ws = model.add_dummy_prefix() || remove_extra_ws;
  const bool has_internal_space_symbol = model.has_non_leading_space_symbol();

  // Batch piece lookups to overlap cache misses; use a plain struct rather
  // than string_view to avoid zero-initializing on short calls.
  struct Piece {
    const char* data;
    size_t size;
  };
  Piece block[16];
  for (size_t base = 0; base < ids_size; base += std::size(block)) {
    const size_t block_size = std::min(std::size(block), ids_size - base);
    for (size_t j = 0; j < block_size; ++j) {
      const uint32_t uid = static_cast<uint32_t>(ids_data[base + j]);
      if (uid >= vocab_size) [[unlikely]] {
        output->clear();
        if (pieces != nullptr) pieces->clear();
        return StatusCode::kOutOfRange;
      }
      const auto* s = pieces_vec->Get(uid);
      block[j] = {s->c_str(), s->size()};
    }
    for (size_t j = 0; j < block_size; ++j) {
      const size_t i = base + j;
      const uint32_t uid = static_cast<uint32_t>(ids_data[i]);
      const int8_t type = types[uid];
      if (type != PieceType_NORMAL) {
        if (type == PieceType_BYTE) {
          if (const int byte = model.IdToByte(static_cast<int>(uid));
              byte >= 0) {
            if (accumulated_bytes.empty()) {
              first_byte_index = i;
            }
            accumulated_bytes.push_back(static_cast<unsigned char>(byte));
            continue;
          }
        } else if (type == PieceType_CONTROL) {
          if (!accumulated_bytes.empty()) flush_bytes();
          set_offset(i, output->size(), output->size());
          continue;
        } else if (type == PieceType_UNKNOWN) {
          if (!accumulated_bytes.empty()) flush_bytes();
          const size_t begin_pos = output->size();
          output->append(model.unk_surface());
          set_offset(i, begin_pos, output->size());
          strip_bos_ws = false;
          continue;
        }
      }

      if (!accumulated_bytes.empty()) flush_bytes();

      std::string_view piece_view(block[j].data, block[j].size);
      if (strip_bos_ws) {
        // Match canonical: stop stripping once any output is emitted, and keep
        // stripping consecutive leading space tokens only when
        // remove_extra_whitespaces is enabled.
        if (!output->empty()) {
          strip_bos_ws = false;
        } else if (piece_view.starts_with(kSpaceSymbol)) {
          piece_view.remove_prefix(kSpaceSymbol.size());
          if (!remove_extra_ws) strip_bos_ws = false;
        }
      }

      const size_t begin_pos = output->size();
      if (piece_view.starts_with(kSpaceSymbol)) {
        output->push_back(' ');
        piece_view.remove_prefix(kSpaceSymbol.size());
      }
      if (has_internal_space_symbol) {
        // Replace internal U+2581 with ' '.
        size_t pos;
        while ((pos = piece_view.find(kSpaceSymbol)) != piece_view.npos) {
          output->append(piece_view.data(), pos);
          output->push_back(' ');
          piece_view.remove_prefix(pos + kSpaceSymbol.size());
        }
      }
      output->append(piece_view.data(), piece_view.size());
      set_offset(i, begin_pos, output->size());
    }
  }

  if (!accumulated_bytes.empty()) flush_bytes();

  if (pieces != nullptr) {
    // TRICKY: In-place convert stored integer byte offsets to valid memory
    // addresses by subtracting the +1 dummy offset and adding base_data.
    const char* base_data = output->data();
    for (auto& piece : *pieces) {
      const size_t begin_offset =
          static_cast<size_t>(reinterpret_cast<uintptr_t>(piece.data())) - 1;
      piece = std::string_view(base_data + begin_offset, piece.size());
    }
  }

  return StatusCode::kOk;
}

size_t SentencePieceLiteProcessor::vocab_size() const {
  return model_ ? model_->vocab_size() : 0;
}

int SentencePieceLiteProcessor::PieceToId(std::string_view piece) const {
  return model_ ? model_->PieceToId(piece) : -1;
}

std::string_view SentencePieceLiteProcessor::IdToPiece(int id) const {
  if (model_ == nullptr) return "<unk>";
  if (id < 0 || id >= model_->vocab_size()) return model_->unk_piece();
  return model_->IdToPiece(id);
}

float SentencePieceLiteProcessor::GetScore(int id) const {
  if (model_ == nullptr || id < 0 || id >= model_->vocab_size()) return 0.0f;
  return (model_->model_type() == ModelType_BPE)
             ? static_cast<float>(model_->GetIntScore(id))
             : model_->GetScore(id);
}

int SentencePieceLiteProcessor::unk_id() const {
  return model_ ? model_->unk_id() : -1;
}

int SentencePieceLiteProcessor::bos_id() const {
  return model_ ? model_->bos_id() : -1;
}

int SentencePieceLiteProcessor::eos_id() const {
  return model_ ? model_->eos_id() : -1;
}

int SentencePieceLiteProcessor::pad_id() const {
  return model_ ? model_->pad_id() : -1;
}

int SentencePieceLiteProcessor::piece_type(int id) const {
  if (model_ == nullptr || id < 0 || id >= model_->vocab_size()) return -1;
  return model_->piece_type(id);
}

void SentencePieceLiteProcessor::SetLinearMergeMaxSymbolsForTesting(
    size_t max_symbols) {
  if (model_) model_->SetLinearMergeMaxSymbolsForTesting(max_symbols);
}

}  // namespace sentencepiece::lite

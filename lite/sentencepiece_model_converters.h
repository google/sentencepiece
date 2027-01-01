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

#ifndef SENTENCEPIECE_LITE_SENTENCEPIECE_MODEL_CONVERTERS_H_
#define SENTENCEPIECE_LITE_SENTENCEPIECE_MODEL_CONVERTERS_H_

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>

#include "absl/numeric/bits.h"
#include "absl/status/statusor.h"
#include "sentencepiece_lite.h"
#include "sentencepiece_model.pb.h"

namespace sentencepiece::lite {

// Options for converting ModelProto to FlatBuffers.
struct ConverterOptions {
  // If true, skips building the character bigram trie during conversion.
  // - In BPE mode: This option is ignored (bigrams are always built).
  // - In Unigram and MaxMatch modes: Setting this to true speeds up model
  //   conversion and reduces model size. However, pre-tokenization
  //   (PretokenizeAtSafeBoundaries) and CachedSentencePieceLite chunking
  //   become unavailable because they rely on the character bigram trie.
  bool skip_char_bigrams = false;

  // If true, automatically converts pieces containing null bytes ('\0') into
  // UNUSED pieces with dummy names (<unused_ID>), instead of failing with an
  // InvalidArgument error.
  // Note: This option is only valid when byte fallback is enabled
  // (byte_fallback = true) in the model. If byte fallback is disabled,
  // conversion will fail with an error because null bytes cannot be safely
  // delegated to byte tokens (<0x00>).
  bool treat_null_byte_as_unused = false;

  // WORD and CHAR models are not natively supported in FlatBuffers (.spm.fb)
  // and cause conversion to fail with an InvalidArgument error by default.
  // If true, allows converting models with unsupported model types (such as
  // WORD and CHAR) without error; however, even when enabled, these models
  // fall back to and operate as UNIGRAM at runtime in
  // SentencePieceLiteProcessor.
  bool allow_unsupported_model_type = false;

  // TEMPORARY: If true, enables MAXMATCH model conversion.
  // Official support for MAXMATCH will be introduced in 0.3.0.
  // Since MaxMatch is agnostic to the training algorithm, trained models from
  // either Unigram or BPE can work with MaxMatch.
  // TODO(taku): Decide how to configure/reconcile the training-time model type
  // and the tokenization-time model type.
  // - If set to true, converts the model to ModelType_MAXMATCH in the output
  //   FlatBuffers.
  bool temporary_enable_maxmatch = false;
};

// Converts a standard SentencePiece ModelProto into a serialized FlatBuffers
// binary blob (std::string) suitable for SentencePieceLiteProcessor.
//
// Performance note:
// 1. Initialization / Load Time:
//    On-the-fly conversion is fast enough for production initialization and is
//    significantly faster than standard OSS
//    SentencePieceProcessor::LoadFromSerializedProto(proto) for Unigram models.
//    For BPE models, conversion includes precomputing direct mapping shortcuts
//    across all pieces.
//    - For large 256k Unigram models (e.g., ulm_spm.256k):
//      OSS Load: ~647 ms vs Lite Fast Init: ~136 ms (~4.8x faster than OSS!).
//    - For large 262k BPE models (e.g., Gemma 3 262k):
//      OSS Load: ~211 ms vs Lite Fast Init: ~334 ms (includes shortcut
//      precomp).
//
// 2. Memory / Heap Consumption:
//    Although the serialized FlatBuffers blob (*fb_model_or) is larger than the
//    raw ModelProto file (due to precomputed Darts tries and direct mappings),
//    the actual runtime heap size in SentencePieceLiteProcessor is roughly
//    equal to the FlatBuffers blob size because it operates in zero-copy mode.
//    This is significantly smaller (nearly 3x to 4x smaller) than the normal
//    OSS runtime heap!
//    - For 256k Unigram models (ulm_spm.256k):
//      Raw Proto: 4.5 MB | Lite FB Heap: 9.6 MB | OSS Runtime Heap: 27.7 MB
//      (65% reduction!).
//    - For 262k BPE models (Gemma 3 262k):
//      Raw Proto: 4.6 MB | Lite FB Heap: 10.3 MB | OSS Runtime Heap: 39.8 MB
//      (74% reduction!).
//
// Sample usage (On-the-Fly Conversion):
// ```cpp
//   #include <memory>
//   #include "sentencepiece_lite.h"
//   #include "sentencepiece_model_converters.h"
//
//   // 1. Load or receive standard ModelProto
//   ::sentencepiece::ModelProto proto;
//   CHECK(proto.ParseFromString(model_bytes));
//
//   // 2. Convert on-the-fly to FlatBuffers (using default options)
//   auto fb_model_or = ::sentencepiece::lite::ToFlatbuffer(proto);
//   CHECK_OK(fb_model_or.status());
//
//   // 3. Initialize processor.
//   // Note: Since SentencePieceLiteProcessor operates in zero-copy mode
//   without
//   // copying the underlying buffer, the FlatBuffers string must remain
//   // persistent and outlive the processor. Moving the buffer into a
//   // std::shared_ptr is recommended for safe lifecycle management.
//   auto shared_fb_model = std::make_shared<std::string>(
//       std::move(*fb_model_or));
//   ::sentencepiece::lite::SentencePieceLiteProcessor processor(
//       shared_fb_model);
//   CHECK_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kOk);
//
//   // 4. Tokenize
//   std::vector<int> ids;
//   CHECK_EQ(processor.Encode("Hello world", &ids),
//            ::sentencepiece::lite::StatusCode::kOk);
// ```
absl::StatusOr<std::string> ToFlatbuffer(
    const ::sentencepiece::ModelProto& proto,
    const ConverterOptions& options = {});

// Converts `proto` to FlatBuffers on the fly via `ToFlatbuffer` and constructs
// a `SentencePieceLiteProcessor` owning the converted buffer.
absl::StatusOr<std::unique_ptr<SentencePieceLiteProcessor>>
CreateProcessorFromModelProto(const ::sentencepiece::ModelProto& proto,
                              const ConverterOptions& options = {});

// Creates a `SentencePieceLiteProcessor` owning its backing FlatBuffers buffer
// from `serialized_model`, which may be either a pre-converted FlatBuffers
// model (`.spm.fb`) or a serialized `ModelProto` (`.model`).
//
// Tries FlatBuffers loading first and falls back to parsing and converting a
// `ModelProto`. `options` applies only on the `ModelProto` path and is ignored
// for pre-converted FlatBuffers models.
//
// Note: `.spm.fb` inputs are copied into an owned, aligned buffer (not
// zero-copy). Callers that have fully migrated to `.spm.fb` should construct
// `SentencePieceLiteProcessor` directly via `:sentencepiece_lite` for zero-copy
// loading and minimal dependencies.
absl::StatusOr<std::unique_ptr<SentencePieceLiteProcessor>>
CreateProcessorFromSerializedModel(std::string_view serialized_model,
                                   const ConverterOptions& options = {});

// Swaps the 32-bit Darts trie words in `precompiled_charsmap` in-place between
// little-endian (ModelProto wire format) and big-endian (FlatBuffer format on
// big-endian hosts). Set `from_little_endian = true` when converting LE -> BE,
// and `from_little_endian = false` when converting BE -> LE.
template <typename ByteContainer>
inline void SwapPrecompiledCharsmapEndian(ByteContainer* charsmap,
                                          bool from_little_endian = true) {
  if (charsmap == nullptr || charsmap->size() < sizeof(uint32_t)) {
    return;
  }
  auto* raw = reinterpret_cast<char*>(charsmap->data());
  uint32_t first_word = 0;
  std::memcpy(&first_word, raw, sizeof(uint32_t));
  const bool need_swap_size =
      (std::endian::native == std::endian::big) == from_little_endian;
  const uint32_t trie_blob_size =
      need_swap_size ? absl::byteswap(first_word) : first_word;
  if (trie_blob_size <= charsmap->size() - sizeof(uint32_t) &&
      (trie_blob_size % sizeof(uint32_t)) == 0) {
    const size_t num_words = 1 + (trie_blob_size / sizeof(uint32_t));
    for (size_t i = 0; i < num_words; ++i) {
      uint32_t word = 0;
      std::memcpy(&word, raw + i * sizeof(uint32_t), sizeof(uint32_t));
      word = absl::byteswap(word);
      std::memcpy(raw + i * sizeof(uint32_t), &word, sizeof(uint32_t));
    }
  }
}

}  // namespace sentencepiece::lite

#endif  // SENTENCEPIECE_LITE_SENTENCEPIECE_MODEL_CONVERTERS_H_

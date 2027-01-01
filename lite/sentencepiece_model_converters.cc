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

#include "sentencepiece_model_converters.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "darts.h"
#include "flatbuffers/base.h"
#include "flatbuffers/flatbuffers.h"
#include "sentencepiece_lite.h"
#include "sentencepiece_lite_generated.h"
#include "sentencepiece_model.pb.h"

namespace sentencepiece::lite {
namespace {

bool IsInvisiblePiece(::sentencepiece::lite::PieceType type) {
  return type == ::sentencepiece::lite::PieceType_UNKNOWN ||
         type == ::sentencepiece::lite::PieceType_CONTROL ||
         type == ::sentencepiece::lite::PieceType_UNUSED ||
         type == ::sentencepiece::lite::PieceType_BYTE;
}

absl::StatusOr<std::vector<uint8_t>> BuildDoubleArrayBlob(
    std::vector<std::pair<std::string_view, int>> elements) {
  if (elements.empty()) {
    return std::vector<uint8_t>();
  }
  std::sort(elements.begin(), elements.end());
  for (size_t i = 0; i < elements.size(); ++i) {
    if (elements[i].first.find('\0') != std::string_view::npos) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Key contains invalid embedded null byte: ", elements[i].first));
    }
    if (i > 0 && elements[i].first == elements[i - 1].first) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate key for trie building: ", elements[i].first));
    }
  }

  std::vector<const char*> keys(elements.size());
  std::vector<size_t> lengths(elements.size());
  std::vector<int> values(elements.size());
  for (size_t i = 0; i < elements.size(); ++i) {
    keys[i] = elements[i].first.data();
    lengths[i] = elements[i].first.size();
    values[i] = elements[i].second;
  }

  Darts::DoubleArray trie;
  if (trie.build(keys.size(), const_cast<char**>(keys.data()), lengths.data(),
                 values.data()) != 0) {
    return absl::InternalError("Failed to build double-array trie");
  }

  const uint8_t* trie_ptr = reinterpret_cast<const uint8_t*>(trie.array());
  size_t trie_size_bytes = trie.total_size();
  return std::vector<uint8_t>(trie_ptr, trie_ptr + trie_size_bytes);
}

inline size_t OneCharLen(std::string_view s) {
  if (s.empty()) return 0;
  size_t len =
      "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4"[(static_cast<unsigned char>(s[0])) >>
                                         4];
  return (len <= s.size()) ? len : s.size();
}

// Builds the bigram Double-Array Trie and compiles suffix links into its
// leaves.
//
// DESIGN NOTE: Why we use a build-and-patch approach instead of a 2-pass
// rebuild: Darts-clone minimizes the trie into a DAWG when values are passed.
// Because DAWG minimization merges states based on leaf values, changing values
// between passes (e.g. from dummy 0s to real suffix links) changes the DAWG
// structure and shifts node offsets. This makes it impossible to rebuild the
// trie with suffix link values while keeping the node positions calculated in
// the first pass.
//
// To resolve this, we build the trie ONCE without values (keyset mode), which
// generates a standard trie with a deterministic, invariant layout. We then
// traverse this trie to locate the leaf node of each bigram (prev, curr) and
// manually patch its value in memory with the node position of its second
// character (curr).
absl::StatusOr<std::vector<uint8_t>> BuildBigramTrieBlob(
    std::vector<std::string_view> sorted_bigrams) {
  if (sorted_bigrams.empty()) {
    return std::vector<uint8_t>();
  }

  std::vector<const char*> bigram_keys(sorted_bigrams.size());
  std::vector<size_t> bigram_lengths(sorted_bigrams.size());
  for (size_t i = 0; i < sorted_bigrams.size(); ++i) {
    if (sorted_bigrams[i].find('\0') != std::string_view::npos) {
      return absl::InvalidArgumentError(
          absl::StrCat("Bigram key contains invalid embedded null byte: ",
                       sorted_bigrams[i]));
    }
    bigram_keys[i] = sorted_bigrams[i].data();
    bigram_lengths[i] = sorted_bigrams[i].size();
  }

  Darts::DoubleArray bigram_trie;
  if (bigram_trie.build(bigram_keys.size(),
                        const_cast<char**>(bigram_keys.data()),
                        bigram_lengths.data(), nullptr) != 0) {
    return absl::InternalError("Failed to build base bigram trie");
  }

  const size_t array_size_units =
      bigram_trie.total_size() / sizeof(Darts::Details::DoubleArrayUnit);
  if (array_size_units == 0) {
    return absl::InternalError("Bigram trie array size is zero.");
  }

  auto get_node_pos = [&bigram_trie,
                       array_size_units](std::string_view key) -> int64_t {
    const auto* array =
        reinterpret_cast<const Darts::Details::DoubleArrayUnit*>(
            bigram_trie.array());
    size_t node_pos = 0;
    for (size_t i = 0; i < key.size(); ++i) {
      if (node_pos >= array_size_units) return -1;
      const auto& unit = array[node_pos];
      size_t next_pos =
          node_pos ^ unit.offset() ^ static_cast<unsigned char>(key[i]);
      if (next_pos >= array_size_units) return -1;
      const auto& next_unit = array[next_pos];
      if (next_unit.label() != static_cast<unsigned char>(key[i])) {
        return -1;
      }
      node_pos = next_pos;
    }
    return static_cast<int64_t>(node_pos);
  };

  auto get_leaf_pos = [&bigram_trie,
                       array_size_units](std::string_view key) -> int64_t {
    const auto* array =
        reinterpret_cast<const Darts::Details::DoubleArrayUnit*>(
            bigram_trie.array());
    size_t node_pos = 0;
    for (size_t i = 0; i < key.size(); ++i) {
      if (node_pos >= array_size_units) return -1;
      const auto& unit = array[node_pos];
      node_pos ^= unit.offset() ^ static_cast<unsigned char>(key[i]);
    }
    if (node_pos >= array_size_units) return -1;
    const auto& unit = array[node_pos];
    size_t leaf_pos = node_pos ^ unit.offset();
    if (leaf_pos >= array_size_units) return -1;
    return static_cast<int64_t>(leaf_pos);
  };

  uint32_t* mutable_array = const_cast<uint32_t*>(
      reinterpret_cast<const uint32_t*>(bigram_trie.array()));

  for (size_t i = 0; i < sorted_bigrams.size(); ++i) {
    const std::string_view bigram = sorted_bigrams[i];
    const size_t prev_len = OneCharLen(bigram);
    std::string_view curr = bigram.substr(prev_len);

    int64_t curr_pos = get_node_pos(curr);
    if (curr_pos == -1) {
      curr_pos = 0;
    }

    int64_t leaf_pos = get_leaf_pos(bigram);
    if (leaf_pos < 0 || leaf_pos >= static_cast<int64_t>(array_size_units)) {
      return absl::InternalError(
          "Out-of-bounds leaf position in bigram trie patching.");
    }
    mutable_array[leaf_pos] = static_cast<uint32_t>(curr_pos) | (1U << 31);
  }

  const uint8_t* byte_ptr =
      reinterpret_cast<const uint8_t*>(bigram_trie.array());
  return std::vector<uint8_t>(byte_ptr, byte_ptr + bigram_trie.total_size());
}

// Quick O(1) structural pre-check for a FlatBuffers root table and vtable
// header before allocating a copy of `buffer` for `SentencePieceLiteProcessor`.
// Every valid FlatBuffer starts with a 4-byte aligned little-endian `uoffset_t`
// pointing to the root table's 4-byte `soffset_t` vtable offset, which in turn
// points to a 2-byte aligned vtable containing valid vtable and object sizes.
// In contrast, every defined field in `sentencepiece::ModelProto` is
// length-delimited (wire type 2, so `first_byte % 4 == 2`), letting `.model`
// inputs bypass the copy immediately.
bool HasPlausibleFlatBufferHeader(std::string_view buffer) {
  if (buffer.size() < FLATBUFFERS_MIN_BUFFER_SIZE ||
      buffer.size() >= static_cast<size_t>(FLATBUFFERS_MAX_BUFFER_SIZE)) {
    return false;
  }
  flatbuffers::uoffset_t root_offset = 0;
  std::memcpy(&root_offset, buffer.data(), sizeof(root_offset));
  root_offset = flatbuffers::EndianScalar(root_offset);
  if (root_offset < sizeof(flatbuffers::uoffset_t) ||
      (root_offset % sizeof(flatbuffers::soffset_t)) != 0 ||
      root_offset > buffer.size() - sizeof(flatbuffers::soffset_t)) {
    return false;
  }

  flatbuffers::soffset_t vtable_rel_offset = 0;
  std::memcpy(&vtable_rel_offset, buffer.data() + root_offset,
              sizeof(vtable_rel_offset));
  vtable_rel_offset = flatbuffers::EndianScalar(vtable_rel_offset);
  const int64_t vtable_offset = static_cast<int64_t>(root_offset) -
                                static_cast<int64_t>(vtable_rel_offset);
  constexpr size_t kMinVtableSize = 2 * sizeof(flatbuffers::voffset_t);
  if (vtable_offset < static_cast<int64_t>(sizeof(flatbuffers::uoffset_t)) ||
      static_cast<size_t>(vtable_offset) > buffer.size() - kMinVtableSize ||
      (static_cast<size_t>(vtable_offset) % sizeof(flatbuffers::voffset_t)) !=
          0) {
    return false;
  }

  flatbuffers::voffset_t vtable_size = 0;
  flatbuffers::voffset_t table_size = 0;
  std::memcpy(&vtable_size, buffer.data() + vtable_offset, sizeof(vtable_size));
  std::memcpy(&table_size,
              buffer.data() + vtable_offset + sizeof(flatbuffers::voffset_t),
              sizeof(table_size));
  vtable_size = flatbuffers::EndianScalar(vtable_size);
  table_size = flatbuffers::EndianScalar(table_size);
  if (vtable_size < kMinVtableSize ||
      (vtable_size % sizeof(flatbuffers::voffset_t)) != 0 ||
      vtable_size > buffer.size() - static_cast<size_t>(vtable_offset)) {
    return false;
  }
  if (table_size < sizeof(flatbuffers::soffset_t) ||
      table_size > buffer.size() - root_offset) {
    return false;
  }
  return true;
}

absl::StatusOr<std::unique_ptr<SentencePieceLiteProcessor>>
CreateProcessorFromSerializedProto(std::string_view serialized_proto,
                                   const ConverterOptions& options) {
  ::sentencepiece::ModelProto proto;
  if (!proto.ParseFromString(serialized_proto)) {
    return absl::InvalidArgumentError(
        "Failed to parse serialized SentencePiece ModelProto.");
  }
  return CreateProcessorFromModelProto(proto, options);
}

absl::StatusOr<std::unique_ptr<SentencePieceLiteProcessor>>
CreateProcessorFromSerializedFlatBuffer(
    std::string_view serialized_flatbuffer) {
  if (serialized_flatbuffer.empty()) {
    return absl::InvalidArgumentError(
        "Serialized SentencePiece FlatBuffer is empty.");
  }
  if (!HasPlausibleFlatBufferHeader(serialized_flatbuffer)) {
    return absl::InvalidArgumentError(
        "Invalid serialized SentencePiece FlatBuffer header.");
  }
  // Copy into a heap-allocated `std::string` so the returned processor owns
  // its buffer and satisfies FlatBuffers alignment requirements even if
  // `serialized_flatbuffer` is misaligned or temporary.
  auto shared_buffer = std::make_shared<std::string>(serialized_flatbuffer);
  auto processor =
      std::make_unique<SentencePieceLiteProcessor>(std::move(shared_buffer));
  if (processor->status() != StatusCode::kOk) {
    return absl::Status(
        static_cast<absl::StatusCode>(processor->status()),
        "Failed to initialize SentencePieceLiteProcessor from serialized "
        "FlatBuffer.");
  }
  return processor;
}

}  // namespace

absl::StatusOr<std::string> ToFlatbuffer(
    const ::sentencepiece::ModelProto& proto, const ConverterOptions& options) {
  if (proto.pieces_size() <= 0 || proto.pieces_size() > 16000000) {
    return absl::InvalidArgumentError(
        absl::StrCat("Model vocabulary size (", proto.pieces_size(),
                     ") is out of safe bounds [1, 16,000,000]."));
  }

  ::sentencepiece::lite::ModelProtoT fbs;

  // 1. Extract and validate trainer_spec options first
  bool is_bpe = false;
  bool byte_fallback_enabled = false;
  std::string_view bos_piece = "<s>";
  std::string_view eos_piece = "</s>";
  std::string_view pad_piece = "<pad>";
  if (proto.has_trainer_spec()) {
    const auto& ts = proto.trainer_spec();
    auto model_type = ts.model_type();
    const bool is_supported_type =
        (model_type == ::sentencepiece::TrainerSpec::UNIGRAM ||
         model_type == ::sentencepiece::TrainerSpec::BPE) ||
        (options.allow_unsupported_model_type &&
         (model_type == ::sentencepiece::TrainerSpec::WORD ||
          model_type == ::sentencepiece::TrainerSpec::CHAR));
    if (!is_supported_type) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported model type: ",
          ::sentencepiece::TrainerSpec::ModelType_Name(model_type)));
    }
    is_bpe = (model_type == ::sentencepiece::TrainerSpec::BPE);
    byte_fallback_enabled = ts.byte_fallback();
    fbs.unk_surface = ts.unk_surface();
    fbs.model_type =
        static_cast<::sentencepiece::lite::ModelType>(ts.model_type());
    if (!ts.bos_piece().empty()) {
      bos_piece = ts.bos_piece();
    }
    if (!ts.eos_piece().empty()) {
      eos_piece = ts.eos_piece();
    }
    if (!ts.pad_piece().empty()) {
      pad_piece = ts.pad_piece();
    }
  } else {
    // If trainer_spec is missing, default model type in SentencePiece is
    // UNIGRAM.
    fbs.model_type = ::sentencepiece::lite::ModelType_UNIGRAM;
  }
  if (options.temporary_enable_maxmatch) {
    fbs.model_type = ::sentencepiece::lite::ModelType_MAXMATCH;
    is_bpe = false;
  }

  fbs.unk_id = -1;
  fbs.bos_id = -1;
  fbs.eos_id = -1;
  fbs.pad_id = -1;

  // 2. Convert pieces, scores, types with validation and prepare Trie building
  fbs.pieces.reserve(proto.pieces_size());
  if (is_bpe) {
    fbs.int_scores.reserve(proto.pieces_size());
  } else {
    fbs.scores.reserve(proto.pieces_size());
  }
  fbs.types.reserve(proto.pieces_size());

  std::vector<std::pair<std::string_view, int>> pieces_to_sort;
  pieces_to_sort.reserve(proto.pieces_size());
  std::vector<std::pair<std::string_view, int>> user_defined_pieces;
  constexpr size_t kMaxPieceLength = 4096;
  for (int i = 0; i < proto.pieces_size(); ++i) {
    const auto& sp = proto.pieces(i);
    std::string_view piece_view = sp.piece();
    auto piece_type = sp.type();
    // Security / Crash Prevention Guard:
    // Darts-clone treats byte 0 ('\0') as an end-of-key / leaf terminator. If a
    // piece string contains an embedded null byte, DAWGs minimization in Darts
    // fails and aborts the entire process (SIGABRT). We strictly reject
    // embedded null bytes, empty pieces, and oversized pieces here to prevent
    // adversarial crash or DoS attacks during trie building.
    if (piece_view.empty() || piece_view.size() > kMaxPieceLength) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Piece at index ", i, " is invalid (empty or too long)."));
    }
    if (piece_view.find('\0') != std::string_view::npos) {  // NOLINT
      if (options.treat_null_byte_as_unused && byte_fallback_enabled &&
          piece_view.size() == 1) {
        fbs.pieces.push_back(absl::StrCat("<unused_", i, ">"));
        piece_type = ::sentencepiece::ModelProto::SentencePiece::UNUSED;
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Piece at index ", i, " is invalid (contains null byte)."));
      }
    } else {
      fbs.pieces.emplace_back(piece_view);
    }
    piece_view = fbs.pieces.back();
    pieces_to_sort.emplace_back(piece_view, i);
    if (piece_type == ::sentencepiece::ModelProto::SentencePiece::UNKNOWN) {
      if (fbs.unk_id >= 0) {
        return absl::InvalidArgumentError(
            "Model vocabulary contains multiple UNKNOWN pieces.");
      }
      fbs.unk_id = i;
    }
    if (piece_type ==
        ::sentencepiece::ModelProto::SentencePiece::USER_DEFINED) {
      user_defined_pieces.emplace_back(piece_view, i);
    }
    if (piece_type == ::sentencepiece::ModelProto::SentencePiece::CONTROL) {
      if (piece_view == bos_piece) {
        fbs.bos_id = i;
      }
      if (piece_view == eos_piece) {
        fbs.eos_id = i;
      }
      if (piece_view == pad_piece) {
        fbs.pad_id = i;
      }
    }
    if (is_bpe) {
      const float score = sp.score();
      if (std::isnan(score) || std::abs(score) > 2147483520.0f) {
        return absl::InvalidArgumentError(
            absl::StrCat("Piece at index ", i, " has an invalid BPE score."));
      }
      fbs.int_scores.push_back(static_cast<int32_t>(score));
    } else {
      fbs.scores.push_back(sp.score());
    }
    // Convert Piece type
    fbs.types.push_back(
        static_cast<::sentencepiece::lite::PieceType>(piece_type));
  }

  if (!proto.denormalizer_spec().precompiled_charsmap().empty()) {
    return absl::InvalidArgumentError(
        "Denormalizer spec is not supported in FlatBuffers format.");
  }

  // 3. Convert normalizer_spec options (using proto2 defaults when omitted)
  const auto& ns = proto.normalizer_spec();
  fbs.normalizer_spec =
      std::make_unique<::sentencepiece::lite::NormalizerSpecT>();
  fbs.normalizer_spec->name = ns.name();
  std::vector<uint8_t> charsmap(ns.precompiled_charsmap().begin(),
                                ns.precompiled_charsmap().end());
  // SentencePiece stores precompiled_charsmap in Little-Endian format.
  // On Big-Endian platforms, convert trie_blob_size and all DoubleArray units
  // to native Big-Endian so that the runtime can access the trie directly
  // with zero copy.
  if constexpr (std::endian::native == std::endian::big) {
    SwapPrecompiledCharsmapEndian(&charsmap, /*from_little_endian=*/true);
  }
  fbs.normalizer_spec->precompiled_charsmap = std::move(charsmap);
  fbs.normalizer_spec->add_dummy_prefix = ns.add_dummy_prefix();
  fbs.normalizer_spec->remove_extra_whitespaces = ns.remove_extra_whitespaces();
  fbs.normalizer_spec->escape_whitespaces = ns.escape_whitespaces();
  fbs.normalizer_spec->treat_whitespace_as_suffix =
      proto.trainer_spec().treat_whitespace_as_suffix();

  // 4. Build Trie offline
  auto pieces_trie_blob_or = BuildDoubleArrayBlob(std::move(pieces_to_sort));
  if (!pieces_trie_blob_or.ok()) {
    return pieces_trie_blob_or.status();
  }
  fbs.pieces_trie_blob = std::move(*pieces_trie_blob_or);

  // 5. Build Prefix Matcher Trie offline for USER_DEFINED pieces if present
  if (!user_defined_pieces.empty()) {
    auto prefix_matcher_trie_blob_or =
        BuildDoubleArrayBlob(std::move(user_defined_pieces));
    if (!prefix_matcher_trie_blob_or.ok()) {
      return prefix_matcher_trie_blob_or.status();
    }
    fbs.prefix_matcher_trie_blob = std::move(*prefix_matcher_trie_blob_or);
  }

  // 6. Extract and Build strict character bigrams offline.
  // When in BPE mode, skip_char_bigrams is ignored and bigrams are always
  // built.
  if (is_bpe || !options.skip_char_bigrams) {
    absl::flat_hash_set<std::string_view> bigrams_set;
    bigrams_set.reserve(proto.pieces_size());
    for (int i = 0; i < proto.pieces_size(); ++i) {
      std::string_view piece = fbs.pieces[i];
      size_t prev_len = 0;
      size_t curr_offset = 0;
      while (curr_offset < piece.size()) {
        const int mblen = OneCharLen(piece.substr(curr_offset));
        if (mblen == 0) break;
        if (prev_len > 0) {
          bigrams_set.insert(
              piece.substr(curr_offset - prev_len, prev_len + mblen));
        }
        prev_len = mblen;
        curr_offset += mblen;
      }
    }
    std::vector<std::string_view> bigrams_list(bigrams_set.begin(),
                                               bigrams_set.end());
    std::sort(bigrams_list.begin(), bigrams_list.end());
    auto char_bigram_trie_blob_or =
        BuildBigramTrieBlob(std::move(bigrams_list));
    if (!char_bigram_trie_blob_or.ok()) {
      return char_bigram_trie_blob_or.status();
    }
    fbs.char_bigram_trie_blob = std::move(*char_bigram_trie_blob_or);
  }

  // 7. Precompute direct mappings (shortcuts) in-memory using double-pass
  // serialization (Only needed for BPE models)
  if (is_bpe) {
    auto saved_normalizer = std::move(fbs.normalizer_spec);
    auto saved_bigrams = std::move(fbs.char_bigram_trie_blob);
    flatbuffers::FlatBufferBuilder builder;
    auto offset = ::sentencepiece::lite::ModelProto::Pack(builder, &fbs);
    builder.Finish(offset);
    fbs.normalizer_spec = std::move(saved_normalizer);
    fbs.char_bigram_trie_blob = std::move(saved_bigrams);
    std::string_view preliminary_bytes(
        reinterpret_cast<const char*>(builder.GetBufferPointer()),
        builder.GetSize());

    SentencePieceLiteProcessor processor(preliminary_bytes);
    if (processor.status() != StatusCode::kOk) {
      return absl::InternalError(
          "Failed to initialize preliminary processor for BPE direct mapping.");
    }

    std::vector<uint8_t> direct_mappings(proto.pieces_size(), 0);
    bool all_are_direct_mappings = true;
    bool has_any_direct_mapping = false;
    // Performance optimization:
    // Reusing the vector buffer outside the loop across all vocabulary
    // iterations (e.g., 250,000+ times) avoids hundreds of thousands of heap
    // allocations and vector constructions/destructions during shortcut
    // precomputation.
    std::vector<int> ids;
    ids.reserve(16);
    constexpr size_t kMaxDirectMappingPieceLength = 128;
    for (int i = 0; i < proto.pieces_size(); ++i) {
      // Invisible pieces (control, unk, unused, byte) are filtered out at
      // runtime by IsInvisible() anyway. We mark them as 1 so that BPE models
      // containing only safe normal tokens can serialize their vector as null.
      if (IsInvisiblePiece(fbs.types[i])) {
        direct_mappings[i] = 1;
        continue;
      }
      const std::string_view piece = fbs.pieces[i];
      if (piece.size() > kMaxDirectMappingPieceLength) {
        all_are_direct_mappings = false;
        continue;
      }
      // We use EncodeNormalizedChunk() here because the vocabulary pieces
      // stored in the model are already normalized strings and form single
      // unbroken chunks.
      if (processor.EncodeNormalizedChunk(piece, &ids) == StatusCode::kOk &&
          ids.size() == 1 && ids[0] == i) {
        direct_mappings[i] = 1;
        has_any_direct_mapping = true;
      } else {
        all_are_direct_mappings = false;
      }
    }

    if (has_any_direct_mapping) {
      fbs.has_direct_mappings = true;
      if (!all_are_direct_mappings) {
        fbs.is_direct_mapping = std::move(direct_mappings);
      }
    }
  }

  flatbuffers::FlatBufferBuilder builder;
  const bool has_explicit_unk_surface =
      proto.has_trainer_spec() && proto.trainer_spec().has_unk_surface();
  const auto pieces_off =
      fbs.pieces.empty() ? 0 : builder.CreateVectorOfStrings(fbs.pieces);
  const auto scores_off =
      fbs.scores.empty() ? 0 : builder.CreateVector(fbs.scores);
  const auto int_scores_off =
      fbs.int_scores.empty() ? 0 : builder.CreateVector(fbs.int_scores);
  const auto types_off = fbs.types.empty()
                             ? 0
                             : builder.CreateVectorScalarCast<int8_t>(
                                   fbs.types.data(), fbs.types.size());
  const auto unk_surface_off =
      (has_explicit_unk_surface || !fbs.unk_surface.empty())
          ? builder.CreateString(fbs.unk_surface)
          : 0;
  const auto normalizer_spec_off =
      fbs.normalizer_spec ? ::sentencepiece::lite::CreateNormalizerSpec(
                                builder, fbs.normalizer_spec.get())
                          : 0;
  builder.ForceVectorAlignment(fbs.pieces_trie_blob.size(), sizeof(uint8_t), 8);
  const auto pieces_trie_off = fbs.pieces_trie_blob.empty()
                                   ? 0
                                   : builder.CreateVector(fbs.pieces_trie_blob);
  builder.ForceVectorAlignment(fbs.prefix_matcher_trie_blob.size(),
                               sizeof(uint8_t), 8);
  const auto prefix_matcher_off =
      fbs.prefix_matcher_trie_blob.empty()
          ? 0
          : builder.CreateVector(fbs.prefix_matcher_trie_blob);
  builder.ForceVectorAlignment(fbs.char_bigram_trie_blob.size(),
                               sizeof(uint8_t), 8);
  const auto char_bigram_off =
      fbs.char_bigram_trie_blob.empty()
          ? 0
          : builder.CreateVector(fbs.char_bigram_trie_blob);
  const auto is_direct_mapping_off =
      fbs.is_direct_mapping.empty()
          ? 0
          : builder.CreateVector(fbs.is_direct_mapping);
  const auto offset = ::sentencepiece::lite::CreateModelProto(
      builder, pieces_off, scores_off, int_scores_off, types_off, fbs.unk_id,
      unk_surface_off, fbs.model_type, normalizer_spec_off, pieces_trie_off,
      prefix_matcher_off, char_bigram_off, fbs.has_direct_mappings,
      is_direct_mapping_off, fbs.bos_id, fbs.eos_id, fbs.pad_id);
  builder.Finish(offset);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

absl::StatusOr<std::unique_ptr<SentencePieceLiteProcessor>>
CreateProcessorFromModelProto(const ::sentencepiece::ModelProto& proto,
                              const ConverterOptions& options) {
  auto fb_model = ToFlatbuffer(proto, options);
  if (!fb_model.ok()) {
    return fb_model.status();
  }
  auto processor = std::make_unique<SentencePieceLiteProcessor>(
      std::make_shared<std::string>(std::move(*fb_model)));
  if (processor->status() != StatusCode::kOk) {
    return absl::Status(static_cast<absl::StatusCode>(processor->status()),
                        "Failed to initialize SentencePieceLiteProcessor.");
  }
  return processor;
}

absl::StatusOr<std::unique_ptr<SentencePieceLiteProcessor>>
CreateProcessorFromSerializedModel(std::string_view serialized_model,
                                   const ConverterOptions& options) {
  if (serialized_model.empty()) {
    return absl::InvalidArgumentError(
        "Serialized SentencePiece model is empty.");
  }

  // Try FlatBuffers first: `CreateProcessorFromSerializedFlatBuffer` rejects
  // non-FlatBuffers headers in O(1) without copying, and
  // `SentencePieceLiteProcessor` runs strict FlatBuffers + trie verification so
  // a serialized `ModelProto` never falsely succeeds, whereas protobuf accepts
  // unknown fields.
  auto fb_processor_or =
      CreateProcessorFromSerializedFlatBuffer(serialized_model);
  if (fb_processor_or.ok()) {
    return fb_processor_or;
  }

  auto proto_processor_or =
      CreateProcessorFromSerializedProto(serialized_model, options);
  if (proto_processor_or.ok()) {
    return proto_processor_or;
  }

  return absl::InvalidArgumentError(absl::StrCat(
      "Failed to load serialized SentencePiece model as FlatBuffer (",
      fb_processor_or.status().message(), ") or ModelProto (",
      proto_processor_or.status().message(), ")."));
}

}  // namespace sentencepiece::lite

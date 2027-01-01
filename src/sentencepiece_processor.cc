// Copyright 2016 Google Inc.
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

#include "sentencepiece_processor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/fixed_array.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "filesystem.h"
#include "google/protobuf/arena.h"
#include "model_proto_manager.h"
#include "ret_check.h"
#include "sentencepiece.pb.h"
#include "sentencepiece_lite.h"
#include "sentencepiece_model.pb.h"
#include "util.h"

using ::google::protobuf::Arena;

namespace sentencepiece {
namespace {

// Replaces white space with U+2581 (LOWER ONE EIGHT BLOCK).
constexpr absl::string_view kSpaceSymbol = "\xe2\x96\x81";

// REPLACEMENT CHARACTER (U+FFFD) in UTF-8.
constexpr absl::string_view kReplacementCharacter = "\xef\xbf\xbd";

// maximum nbest or sampling size.
constexpr int kMaxNBestSize = 512;

constexpr float kUnkPenalty = 10.0f;

inline float GetUserDefinedScore(int byte_length) {
  return 0.1f * (byte_length - 1);
}

// Appends a single lattice token (`id`, `span`) into `(ids, pieces)` using the
// byte-fallback and consecutive-`<unk>` coalescing conventions expected by
// `PopulateSentencePieceText` (matching `lite::Model::EmitPiece`).
inline void AppendEmittedPiece(int id, int unk_id, int byte0_id,
                               std::string_view span, std::vector<int>* ids,
                               std::vector<std::string_view>* pieces) {
  if (id == unk_id && byte0_id >= 0) {
    for (size_t i = 0; i < span.size(); ++i) {
      ids->push_back(byte0_id + static_cast<unsigned char>(span[i]));
      if (pieces != nullptr) {
        pieces->push_back((i + 1 == span.size()) ? span : span.substr(0, 0));
      }
    }
    return;
  }
  if (id != unk_id || ids->empty() || ids->back() != unk_id) {
    ids->push_back(id);
    if (pieces != nullptr) {
      pieces->push_back(span);
    }
  } else if (pieces != nullptr && !pieces->empty()) {
    auto& back = pieces->back();
    back = std::string_view(back.data(), back.size() + span.size());
  }
}

// Piece-type checks for hot encode/decode loops. Unlike the public
// SentencePieceProcessor::Is*() accessors, these skip the per-call status()
// validation, so callers must have validated status() beforehand.
inline bool IsControlId(const lite::SentencePieceLiteProcessor& processor,
                        int id) {
  return processor.piece_type(id) == ModelProto::SentencePiece::CONTROL;
}

inline bool IsByteId(const lite::SentencePieceLiteProcessor& processor,
                     int id) {
  return processor.piece_type(id) == ModelProto::SentencePiece::BYTE;
}

inline bool IsUnknownId(const lite::SentencePieceLiteProcessor& processor,
                        int id) {
  return id == processor.unk_id() ||
         processor.piece_type(id) == ModelProto::SentencePiece::UNKNOWN;
}

inline bool IsUnusedId(const lite::SentencePieceLiteProcessor& processor,
                       int id) {
  return processor.piece_type(id) == ModelProto::SentencePiece::UNUSED;
}

}  // namespace

SentencePieceProcessor::SentencePieceProcessor() = default;
SentencePieceProcessor::~SentencePieceProcessor() = default;

absl::Status SentencePieceProcessor::Load(absl::string_view filename) {
  lite_processor_ = nullptr;
  model_proto_manager_.reset();
  auto model_proto = std::make_unique<ModelProto>();
  status_ = io::LoadModelProto(filename, model_proto.get());
  if (!status_.ok()) return status_;
  return Load(std::move(model_proto));
}

void SentencePieceProcessor::LoadOrDie(absl::string_view filename) {
  CHECK_OK(Load(filename));
}

absl::Status SentencePieceProcessor::Load(const ModelProto& model_proto) {
  auto model_proto_copy = std::make_unique<ModelProto>();
  *model_proto_copy = model_proto;
  return Load(std::move(model_proto_copy));
}

absl::Status SentencePieceProcessor::LoadFromSerializedProto(
    absl::string_view serialized) {
  lite_processor_ = nullptr;
  model_proto_manager_.reset();
  auto model_proto = std::make_unique<ModelProto>();
  if (!model_proto->ParseFromArray(serialized.data(), serialized.size())) {
    status_ = absl::InternalError(
        "model_proto->ParseFromArray(serialized.data(), serialized.size()) "
        "failed.");
    return status_;
  }
  return Load(std::move(model_proto));
}

absl::Status SentencePieceProcessor::LoadFromSerializedFlatbuffer(
    absl::string_view serialized) {
  lite_processor_ = nullptr;
  model_proto_manager_ = std::make_unique<ModelProtoManager>();
  status_ = model_proto_manager_->LoadFromSerializedFlatbuffer(serialized);
  if (!status_.ok()) {
    model_proto_manager_.reset();
    return status_;
  }
  return FinishLoad();
}

absl::Status SentencePieceProcessor::LoadFromFlatbufferView(
    absl::string_view flatbuffer_view) {
  lite_processor_ = nullptr;
  model_proto_manager_ = std::make_unique<ModelProtoManager>();
  status_ = model_proto_manager_->LoadFromFlatbufferView(flatbuffer_view);
  if (!status_.ok()) {
    model_proto_manager_.reset();
    return status_;
  }
  return FinishLoad();
}

absl::Status SentencePieceProcessor::Load(
    std::unique_ptr<ModelProto> model_proto) {
  RET_CHECK(model_proto != nullptr);
  lite_processor_ = nullptr;
  model_proto_manager_ = std::make_unique<ModelProtoManager>();
  status_ = model_proto_manager_->Load(std::move(model_proto));
  if (!status_.ok()) {
    model_proto_manager_.reset();
    return status_;
  }
  return FinishLoad();
}

absl::Status SentencePieceProcessor::FinishLoad() {
  lite_processor_ = model_proto_manager_->lite_processor();
  const auto& ts = model_proto_manager_->trainer_spec();
  model_type_ = ts.model_type();
  unk_piece_ = ts.unk_piece().empty() ? kDefaultUnkPiece : ts.unk_piece();
  bos_piece_ = ts.bos_piece().empty() ? kDefaultBosPiece : ts.bos_piece();
  eos_piece_ = ts.eos_piece().empty() ? kDefaultEosPiece : ts.eos_piece();
  unk_surface_ = ts.has_unk_surface() ? ts.unk_surface() : kDefaultUnkSurface;
  treat_whitespace_as_suffix_ = ts.treat_whitespace_as_suffix();
  if (model_proto_manager_->has_normalizer_spec()) {
    const auto& ns = model_proto_manager_->normalizer_spec();
    add_dummy_prefix_ = ns.add_dummy_prefix();
    remove_extra_whitespaces_ = ns.remove_extra_whitespaces();
  } else {
    add_dummy_prefix_ = true;
    remove_extra_whitespaces_ = true;
  }

  const int byte0 = lite_processor_->PieceToId("<0x00>");
  byte_fallback_ =
      ts.byte_fallback() && byte0 >= 0 && IsByteId(*lite_processor_, byte0);
  byte0_id_ = byte_fallback_ ? byte0 : -1;

  status_ = absl::OkStatus();
  return status_;
}

absl::Status SentencePieceProcessor::SetEncodeExtraOptions(
    absl::string_view extra_options) {
  return ParseExtraOptions(extra_options, &encode_extra_options_);
}

absl::Status SentencePieceProcessor::SetDecodeExtraOptions(
    absl::string_view extra_options) {
  return ParseExtraOptions(extra_options, &decode_extra_options_);
}

absl::Status SentencePieceProcessor::status() const {
  if (!lite_processor_ || lite_processor_->status() != lite::StatusCode::kOk) {
    return status_.ok()
               ? absl::FailedPreconditionError("Model is not initialized.")
               : status_;
  }
  return status_;
}

#define RET_CHECK_STATUS_STL(container)               \
  ABSL_RETURN_IF_ERROR(status());                     \
  RET_CHECK(container) << "output container is null"; \
  container->clear();

#define RET_CHECK_STATUS_PROTO(proto)         \
  ABSL_RETURN_IF_ERROR(status());             \
  RET_CHECK(proto) << "output proto is null"; \
  proto->Clear();

absl::Status SentencePieceProcessor::EncodeNormalizedInternal(
    absl::string_view normalized, std::vector<int>* ids,
    std::vector<std::string_view>* pieces) const {
  RET_CHECK(ids != nullptr);
  ids->clear();
  if (pieces != nullptr) pieces->clear();
  if (normalized.empty()) return absl::OkStatus();

  if (model_type_ == TrainerSpec::WORD) {
    return EncodeWordNormalized(normalized, ids, pieces);
  }
  return ToAbslStatus(
      lite_processor_->EncodeNormalized(normalized, ids, pieces),
      "EncodeNormalized failed.");
}

absl::Status SentencePieceProcessor::EncodeWordNormalized(
    absl::string_view normalized, std::vector<int>* ids,
    std::vector<std::string_view>* pieces) const {
  const int unk = lite_processor_->unk_id();
  for (const auto& w :
       SplitIntoWords(normalized, treat_whitespace_as_suffix_)) {
    int id = lite_processor_->PieceToId(w);
    if (id == -1 || IsControlId(*lite_processor_, id) ||
        IsUnusedId(*lite_processor_, id) || IsByteId(*lite_processor_, id) ||
        IsUnknownId(*lite_processor_, id)) {
      id = unk;
    }
    AppendEmittedPiece(id, unk, byte0_id_, std::string_view(w.data(), w.size()),
                       ids, pieces);
  }
  return absl::OkStatus();
}

void SentencePieceProcessor::PopulatePieceStrings(
    absl::Span<const int> ids, absl::Span<const std::string_view> piece_views,
    std::vector<std::string>* pieces) const {
  const bool has_unk_piece = HasUnkPieceOption();
  pieces->reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    const int id = ids[i];
    if (IsByteId(*lite_processor_, id)) {
      pieces->emplace_back(lite_processor_->IdToPiece(id));
    } else if (IsUnknownId(*lite_processor_, id) && has_unk_piece) {
      pieces->emplace_back(unk_piece_);
    } else {
      pieces->emplace_back(piece_views[i]);
    }
  }
}

//////////////////////////////////////////////////////////////
// Simple API.
absl::Status SentencePieceProcessor::Encode(
    absl::string_view input, std::vector<std::string>* pieces) const {
  RET_CHECK_STATUS_STL(pieces);
  if (!input.empty()) {
    std::string normalized;
    ABSL_RETURN_IF_ERROR(
        Normalize(input, &normalized, /*norm_to_orig=*/nullptr));
    std::vector<int> ids;
    std::vector<std::string_view> piece_views;
    ABSL_RETURN_IF_ERROR(
        EncodeNormalizedInternal(normalized, &ids, &piece_views));
    PopulatePieceStrings(ids, piece_views, pieces);
  }
  return ApplyExtraOptions(encode_extra_options_, pieces);
}

absl::Status SentencePieceProcessor::Encode(absl::string_view input,
                                            std::vector<int>* ids) const {
  RET_CHECK_STATUS_STL(ids);
  if (!input.empty()) {
    if (model_type_ != TrainerSpec::WORD) {
      const auto code = lite_processor_->Encode(input, ids);
      ABSL_RETURN_IF_ERROR(ToAbslStatus(code, "Encode failed."));
    } else {
      std::string normalized;
      ABSL_RETURN_IF_ERROR(
          Normalize(input, &normalized, /*norm_to_orig=*/nullptr));
      ABSL_RETURN_IF_ERROR(
          EncodeWordNormalized(normalized, ids, /*pieces=*/nullptr));
    }
  }
  return ApplyExtraOptions(encode_extra_options_, ids);
}

absl::Status SentencePieceProcessor::Decode(
    absl::Span<const std::string> pieces, std::string* detokenized) const {
  absl::FixedArray<absl::string_view, 128> views(pieces.begin(), pieces.end());
  return DecodePiecesInternal(views, detokenized, /*spt=*/nullptr);
}

absl::Status SentencePieceProcessor::Decode(
    absl::Span<const absl::string_view> pieces,
    std::string* detokenized) const {
  return DecodePiecesInternal(pieces, detokenized, /*spt=*/nullptr);
}

absl::Status SentencePieceProcessor::Decode(absl::Span<const int> ids,
                                            std::string* detokenized) const {
  RET_CHECK_STATUS_STL(detokenized);
  if (ids.empty()) {
    return absl::OkStatus();
  }

  absl::Span<const int> active_ids = ids;
  std::vector<int> work_ids;
  if (!decode_extra_options_.empty()) {
    work_ids.assign(ids.begin(), ids.end());
    ABSL_RETURN_IF_ERROR(ApplyExtraOptions(decode_extra_options_, &work_ids));
    active_ids = work_ids;
  }

  const auto code = lite_processor_->Decode(
      lite::Span<const int>(active_ids.data(), active_ids.size()), detokenized);
  return ToAbslStatus(code, "Decode failed.");
}

absl::Status SentencePieceProcessor::NBestEncode(
    absl::string_view input, int nbest_size,
    std::vector<std::vector<std::string>>* pieces) const {
  RET_CHECK_STATUS_STL(pieces);

  Arena arena;
  auto* spt = Arena::Create<NBestSentencePieceText>(&arena);
  ABSL_RETURN_IF_ERROR(NBestEncode(input, nbest_size, spt));
  pieces->reserve(spt->nbests().size());
  for (const auto& nbest : spt->nbests()) {
    std::vector<std::string>& result = pieces->emplace_back();
    result.reserve(nbest.pieces().size());
    for (const auto& sp : nbest.pieces()) {
      result.emplace_back(sp.piece());
    }
  }

  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::NBestEncode(
    absl::string_view input, int nbest_size,
    std::vector<std::vector<int>>* ids) const {
  RET_CHECK_STATUS_STL(ids);

  Arena arena;
  auto* spt = Arena::Create<NBestSentencePieceText>(&arena);
  ABSL_RETURN_IF_ERROR(NBestEncode(input, nbest_size, spt));
  ids->reserve(spt->nbests().size());
  for (const auto& nbest : spt->nbests()) {
    std::vector<int>& result = ids->emplace_back();
    result.reserve(nbest.pieces().size());
    for (const auto& sp : nbest.pieces()) {
      result.emplace_back(sp.id());
    }
  }

  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::SampleEncode(
    absl::string_view input, int nbest_size, float alpha,
    std::vector<std::string>* pieces) const {
  RET_CHECK_STATUS_STL(pieces);

  Arena arena;
  auto* spt = Arena::Create<SentencePieceText>(&arena);
  ABSL_RETURN_IF_ERROR(SampleEncode(input, nbest_size, alpha, spt));
  pieces->reserve(spt->pieces().size());
  for (const auto& sp : spt->pieces()) {
    pieces->emplace_back(sp.piece());
  }

  return absl::OkStatus();
}

// Note: `nbest_size` is retained for API compatibility with upstream
// SentencePieceProcessor. `SentencePieceLiteProcessor::SampleNormalized`
// samples directly from the full lattice (exact Backward-Filtering
// Forward-Sampling for Unigram, BPE-dropout for BPE), which is equivalent to
// exact full-lattice sampling (`nbest_size = -1`).
absl::Status SentencePieceProcessor::SampleEncode(absl::string_view input,
                                                  int /*nbest_size*/,
                                                  float alpha,
                                                  std::vector<int>* ids) const {
  RET_CHECK_STATUS_STL(ids);
  RET_CHECK(std::isfinite(alpha));
  RET_CHECK_GE(alpha, 0.0f);
  RET_CHECK(model_type_ == TrainerSpec::UNIGRAM ||
            model_type_ == TrainerSpec::BPE)
      << "SampleEncode is not available for the current model.";

  if (input.empty()) {
    return ApplyExtraOptions(encode_extra_options_, ids);
  }

  std::string normalized;
  ABSL_RETURN_IF_ERROR(Normalize(input, &normalized, /*norm_to_orig=*/nullptr));

  auto* mt = random::GetRandomGenerator();
  auto uniform_sampler = [mt]() -> float {
    return absl::Uniform<float>(*mt, 0.0f, 1.0f);
  };

  const auto code = lite_processor_->SampleNormalized(
      normalized, alpha, uniform_sampler, ids, /*pieces=*/nullptr);
  ABSL_RETURN_IF_ERROR(ToAbslStatus(code, "SampleNormalized failed."));
  return ApplyExtraOptions(encode_extra_options_, ids);
}

absl::Status SentencePieceProcessor::PopulateSentencePieceText(
    absl::string_view input, absl::string_view normalized,
    absl::Span<const size_t> norm_to_orig, absl::Span<const int> ids,
    absl::Span<const std::string_view> pieces, SentencePieceText* spt) const {
  RET_CHECK_EQ(ids.size(), pieces.size());

  for (size_t i = 0; i < ids.size(); ++i) {
    const int id = ids[i];
    const std::string_view w = pieces[i];

    if (IsByteId(*lite_processor_, id)) {
      // `SentencePieceLiteProcessor` emits `<0xXX>` byte tokens for an unknown
      // span with the following `pieces` convention:
      // - One element of the byte run (the last token of the unknown character
      //   or span) holds a non-empty `string_view` pointing to the start of
      //   that unknown span inside `normalized`.
      // - The remaining byte tokens in the same unknown span hold empty
      //   `string_view(unk_span.data(), 0)` views.
      // We locate `norm_pos` from the first non-empty view (or `w.data()`) and
      // advance through `normalized` character-by-character so each UTF-8
      // character's original surface and `[begin, end)` byte offsets are
      // attached to the final `<0xXX>` token of that character.
      size_t run_end = i + 1;
      while (run_end < ids.size() && IsByteId(*lite_processor_, ids[run_end])) {
        ++run_end;
      }
      size_t norm_pos = 0;
      bool found_non_empty = false;
      for (size_t k = i; k < run_end; ++k) {
        if (!pieces[k].empty()) {
          RET_CHECK_GE(pieces[k].data(), normalized.data());
          norm_pos = static_cast<size_t>(pieces[k].data() - normalized.data());
          found_non_empty = true;
          break;
        }
      }
      if (!found_non_empty) {
        RET_CHECK_GE(w.data(), normalized.data());
        norm_pos = static_cast<size_t>(w.data() - normalized.data());
      }

      size_t k = i;
      while (k < run_end) {
        const size_t remaining = run_end - k;
        const size_t char_len = std::min<size_t>(
            remaining, std::max<size_t>(1, string_util::OneCharLen(
                                               normalized.data() + norm_pos)));
        RET_CHECK_LT(norm_pos, norm_to_orig.size());
        RET_CHECK_LT(norm_pos + char_len, norm_to_orig.size());
        const size_t char_orig_begin = norm_to_orig[norm_pos];
        const size_t char_orig_end = norm_to_orig[norm_pos + char_len];
        RET_CHECK_LE(char_orig_begin, input.size());
        RET_CHECK_LE(char_orig_end, input.size());
        RET_CHECK_LE(char_orig_begin, char_orig_end);
        const auto surface = absl::ClippedSubstr(
            input, char_orig_begin, char_orig_end - char_orig_begin);

        for (size_t b = 0; b < char_len; ++b) {
          auto* sp = spt->add_pieces();
          const int byte_id = ids[k + b];
          sp->set_id(byte_id);
          const absl::string_view byte_piece =
              lite_processor_->IdToPiece(byte_id);
          sp->set_piece(byte_piece.data(), byte_piece.size());
          if (b == char_len - 1) {
            sp->set_surface(surface.data(), surface.size());
            sp->set_begin(char_orig_begin);
            sp->set_end(char_orig_end);
          } else {
            sp->set_begin(char_orig_begin);
            sp->set_end(char_orig_begin);
          }
        }
        norm_pos += char_len;
        k += char_len;
      }
      i = run_end - 1;
      continue;
    }

    RET_CHECK_GE(w.data(), normalized.data());
    const size_t begin = static_cast<size_t>(w.data() - normalized.data());
    const size_t end = begin + w.size();
    RET_CHECK_LT(begin, norm_to_orig.size());
    RET_CHECK_LT(end, norm_to_orig.size());
    const size_t orig_begin = norm_to_orig[begin];
    const size_t orig_end = norm_to_orig[end];
    RET_CHECK_LE(orig_begin, input.size());
    RET_CHECK_LE(orig_end, input.size());
    RET_CHECK_LE(orig_begin, orig_end);

    auto* sp = spt->add_pieces();
    sp->set_id(id);

    if (IsControlId(*lite_processor_, id)) {
      sp->set_piece(w.data(), w.size());
      sp->set_begin(orig_begin);
      sp->set_end(orig_begin);
    } else {
      sp->set_piece(w.data(), w.size());
      const auto surface =
          absl::ClippedSubstr(input, orig_begin, orig_end - orig_begin);
      sp->set_surface(surface.data(), surface.size());
      sp->set_begin(orig_begin);
      sp->set_end(orig_end);
    }
  }

  spt->set_text(input.data(), input.size());
  ABSL_RETURN_IF_ERROR(ApplyExtraOptions(encode_extra_options_, spt));
  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::Encode(absl::string_view input,
                                            SentencePieceText* spt) const {
  RET_CHECK_STATUS_PROTO(spt);

  std::string normalized;
  std::vector<size_t> norm_to_orig;
  ABSL_RETURN_IF_ERROR(Normalize(input, &normalized, &norm_to_orig));

  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  ABSL_RETURN_IF_ERROR(EncodeNormalizedInternal(normalized, &ids, &pieces));
  return PopulateSentencePieceText(input, normalized, norm_to_orig, ids, pieces,
                                   spt);
}

// Deprecated: `NBestEncode` (supported for Unigram models only) returns the
// exact 1-best Viterbi segmentation followed by deduplicated approximate
// candidates sampled via `SentencePieceLiteProcessor::SampleNormalized` with a
// fixed-seed 64-bit LCG, sorted in non-increasing model score order.
absl::Status SentencePieceProcessor::NBestEncode(
    absl::string_view input, int nbest_size,
    NBestSentencePieceText* nbest_spt) const {
  RET_CHECK_STATUS_PROTO(nbest_spt);
  RET_CHECK_GT(nbest_size, 0) << "nbest_size must be > 0";
  RET_CHECK_LE(nbest_size, kMaxNBestSize)
      << "nbest_size must be nbest_size <= " << kMaxNBestSize;

  RET_CHECK(model_type_ == TrainerSpec::UNIGRAM)
      << "NBestEncode is not available for the current model.";

  std::string normalized;
  std::vector<size_t> norm_to_orig;
  ABSL_RETURN_IF_ERROR(Normalize(input, &normalized, &norm_to_orig));

  if (normalized.empty()) {
    auto* spt = nbest_spt->add_nbests();
    spt->set_score(0.0f);
    return PopulateSentencePieceText(input, normalized, norm_to_orig, {}, {},
                                     spt);
  }

  const float unk_score =
      model_proto_manager_ ? (model_proto_manager_->min_score() - kUnkPenalty)
                           : 0.0f;

  auto compute_score = [this, unk_score](
                           absl::Span<const int> ids,
                           absl::Span<const std::string_view> pieces) -> float {
    double total = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
      const int id = ids[i];
      if (IsByteId(*lite_processor_, id)) {
        // Each unknown Unicode character emits `mblen` `<0xXX>` tokens whose
        // trailing byte carries the character's non-empty `pieces[i]` view.
        if (!pieces[i].empty()) total += unk_score;
      } else if (IsUnknownId(*lite_processor_, id)) {
        const std::string_view span = pieces[i];
        size_t pos = 0;
        do {
          total += unk_score;
          pos +=
              std::max<size_t>(1, string_util::OneCharLen(span.data() + pos));
        } while (pos < span.size());
      } else if (lite_processor_->piece_type(id) ==
                 ModelProto::SentencePiece::USER_DEFINED) {
        total += GetUserDefinedScore(static_cast<int>(pieces[i].size()));
      } else {
        total += lite_processor_->GetScore(id);
      }
    }
    return static_cast<float>(total);
  };

  struct Candidate {
    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    float score = 0.0f;
  };

  std::vector<Candidate> candidates;
  candidates.reserve(nbest_size);
  absl::flat_hash_set<std::vector<int>> seen_ids;
  seen_ids.reserve(static_cast<size_t>(nbest_size) * 2);

  // 1st candidate: exact deterministic 1-best Viterbi segmentation.
  Candidate first;
  ABSL_RETURN_IF_ERROR(
      EncodeNormalizedInternal(normalized, &first.ids, &first.pieces));
  first.score = compute_score(first.ids, first.pieces);
  seen_ids.insert(first.ids);
  candidates.push_back(std::move(first));

  // Subsequent candidates: deterministic exact lattice sampling (`P(S)^alpha`)
  // across an inverse-temperature schedule (`alpha` decreasing from 1.0 to
  // 0.05) using a portable 64-bit LCG. Collect a small oversampled pool before
  // sorting by exact score and truncating to `nbest_size`, so top-ranked
  // alternatives are not displaced if a lower-ranked sample is drawn first.
  if (nbest_size > 1) {
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    auto uniform_sampler = [&rng_state]() -> float {
      rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>(rng_state >> 40) + 0.5f) *
             (1.0f / 16777216.0f);
    };

    const int target_candidates =
        std::min(std::max(nbest_size * 2, 8), kMaxNBestSize);
    const int max_trials =
        std::min(std::max(nbest_size * 8, 64), kMaxNBestSize * 4);
    Candidate cand;
    for (int trial = 0; trial < max_trials &&
                        static_cast<int>(candidates.size()) < target_candidates;
         ++trial) {
      const float t = static_cast<float>(trial % 16) / 15.0f;
      const float alpha = 1.0f / (1.0f + 19.0f * t);
      const auto code = lite_processor_->SampleNormalized(
          normalized, alpha, uniform_sampler, &cand.ids, &cand.pieces);
      ABSL_RETURN_IF_ERROR(
          ToAbslStatus(code, "SampleNormalized failed in NBestEncode."));
      if (seen_ids.insert(cand.ids).second) {
        cand.score = compute_score(cand.ids, cand.pieces);
        candidates.push_back(std::move(cand));
      }
    }

    std::stable_sort(candidates.begin() + 1, candidates.end(),
                     [](const Candidate& a, const Candidate& b) {
                       return a.score > b.score;
                     });
    if (static_cast<int>(candidates.size()) > nbest_size) {
      candidates.resize(nbest_size);
    }
  }

  for (const auto& c : candidates) {
    auto* spt = nbest_spt->add_nbests();
    spt->set_score(c.score);
    ABSL_RETURN_IF_ERROR(PopulateSentencePieceText(
        input, normalized, norm_to_orig, c.ids, c.pieces, spt));
  }

  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::SampleEncode(
    absl::string_view input, int /*nbest_size*/, float alpha,
    SentencePieceText* spt) const {
  RET_CHECK_STATUS_PROTO(spt);

  RET_CHECK(std::isfinite(alpha));
  RET_CHECK_GE(alpha, 0.0);

  RET_CHECK(model_type_ == TrainerSpec::UNIGRAM ||
            model_type_ == TrainerSpec::BPE)
      << "SampleEncode is not available for the current model.";

  std::string normalized;
  std::vector<size_t> norm_to_orig;
  ABSL_RETURN_IF_ERROR(Normalize(input, &normalized, &norm_to_orig));

  auto* mt = random::GetRandomGenerator();
  auto uniform_sampler = [mt]() -> float {
    return absl::Uniform<float>(*mt, 0.0f, 1.0f);
  };

  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  const auto code = lite_processor_->SampleNormalized(
      normalized, alpha, uniform_sampler, &ids, &pieces);
  ABSL_RETURN_IF_ERROR(ToAbslStatus(code, "SampleNormalized failed."));

  return PopulateSentencePieceText(input, normalized, norm_to_orig, ids, pieces,
                                   spt);
}

absl::Status SentencePieceProcessor::Decode(
    absl::Span<const absl::string_view> pieces, SentencePieceText* spt) const {
  return DecodePiecesInternal(pieces, /*detokenized=*/nullptr, spt);
}

// `DecodePiecesInternal` implements full SentencePiece detokenization rather
// than delegating to `SentencePieceLiteProcessor::DecodeIds`, because the full
// `SentencePieceProcessor` API requires:
// 1. Applying `decode_extra_options_` (e.g. `REVERSE`, `BOS`, `EOS`).
// 2. Reconstructing per-piece `surface` strings and `[begin, end)` byte
//    offsets in `SentencePieceText`.
// 3. Preserving arbitrary out-of-vocabulary string pieces passed to
//    `Decode(Span<string_view>)` as literal text (whereas `<unk>` maps to
//    `unk_surface_`), and grouping consecutive `<0xXX>` byte pieces into valid
//    UTF-8 characters (or `U+FFFD` replacement characters).
absl::Status SentencePieceProcessor::DecodePiecesInternal(
    absl::Span<const absl::string_view> pieces, std::string* detokenized,
    SentencePieceText* spt) const {
  if (spt != nullptr) {
    RET_CHECK_STATUS_PROTO(spt);
    detokenized = spt->mutable_text();
  } else {
    RET_CHECK_STATUS_STL(detokenized);
    if (pieces.empty()) {
      return absl::OkStatus();
    }
  }

  // Appends decoded piece to `text` and returns a boolean indicating if the
  // function has consumed a bos whitespace token (a piece starting with a
  // kSpaceSymbol). This is used to strip only the first whitespace token from
  // the decoded sequence for add_dummy_prefix.
  auto DecodeSentencePiece = [&](absl::string_view piece, int id,
                                 bool is_bos_ws, std::string* text) -> bool {
    if (IsControlId(*lite_processor_, id)) {  // <s>, </s>
      return false;                           // invisible symbol.
    } else if (id == -1 || IsUnknownId(*lite_processor_, id)) {
      if (id >= 0 && lite_processor_->IdToPiece(id) == piece) {  // <unk>
        text->append(unk_surface_.data(), unk_surface_.size());
      } else {  // return piece when piece is not <unk>.
        text->append(piece.data(), piece.size());
      }
      return false;
    }

    bool has_bos_ws = false;  // whether the token starts with a kSpaceSymbol
    if (is_bos_ws && (add_dummy_prefix_ || remove_extra_whitespaces_)) {
      // Consume if the current position is bos and
      // piece starts with kSpaceSymbol.
      has_bos_ws = absl::ConsumePrefix(&piece, kSpaceSymbol);

      if (remove_extra_whitespaces_) {
        // if we are removing extra whitespace, we remove all leading whitespace
        has_bos_ws = false;
      }
    }

    if (absl::ConsumePrefix(&piece, kSpaceSymbol)) {
      text->push_back(' ');
    }
    if (!absl::StrContains(piece, kSpaceSymbol)) {
      text->append(piece.data(), piece.size());
    } else {
      absl::StrAppend(text, absl::StrReplaceAll(piece, {{kSpaceSymbol, " "}}));
    }
    return has_bos_ws;
  };

  absl::Span<const absl::string_view> active_pieces = pieces;
  std::vector<absl::string_view> work_pieces;
  if (spt != nullptr) {
    spt->mutable_pieces()->Reserve(pieces.size());
    for (absl::string_view w : pieces) {
      auto* sp = spt->add_pieces();
      sp->mutable_piece()->assign(w.data(), w.size());
      sp->set_id(lite_processor_->PieceToId(w));
    }
    ABSL_RETURN_IF_ERROR(ApplyExtraOptions(decode_extra_options_, spt));
  } else if (!decode_extra_options_.empty()) {
    work_pieces.assign(pieces.begin(), pieces.end());
    ABSL_RETURN_IF_ERROR(
        ApplyExtraOptions(decode_extra_options_, &work_pieces));
    active_pieces = work_pieces;
  }

  const int num_tokens = spt != nullptr
                             ? spt->pieces_size()
                             : static_cast<int>(active_pieces.size());
  auto get_piece = [&](int index) -> absl::string_view {
    return spt != nullptr ? absl::string_view(spt->pieces(index).piece())
                          : active_pieces[index];
  };
  auto get_id = [&](int index) -> int {
    return spt != nullptr ? spt->pieces(index).id()
                          : lite_processor_->PieceToId(active_pieces[index]);
  };

  detokenized->reserve(detokenized->size() + num_tokens);
  auto SetSurface = [&](int index, absl::string_view surface) {
    if (spt != nullptr) {
      auto* sp = spt->mutable_pieces(index);
      sp->set_surface(surface.data(), surface.size());
      sp->set_begin(detokenized->size());
      sp->set_end(detokenized->size() + surface.size());
    }
    absl::StrAppend(detokenized, surface);
  };

  auto ProcessBytePieces = [&](int token_index_begin,
                               int token_index_end) -> absl::Status {
    if (token_index_begin >= token_index_end) {
      return absl::OkStatus();
    }

    // Constructs byte sequence.
    std::string bytes;
    bytes.reserve(token_index_end - token_index_begin);
    for (int i = token_index_begin; i < token_index_end; ++i) {
      const int byte = PieceToByte(get_piece(i));
      RET_CHECK_LE(0, byte);
      bytes.append(1, byte);
    }

    // Set surfaces of `bytes` for each Unicode character.
    int offset = 0;
    const int bytes_len = bytes.size();
    while (offset < bytes_len) {
      // Consume `bytes` by one Unicode character.
      size_t consumed;  // Number of bytes consumed in this iteration.
      const bool is_valid = string_util::IsValidDecodeUTF8(
          absl::string_view(bytes).substr(offset), &consumed);

      // Set surfaces of the consumed byte pieces.
      const int token_index = token_index_begin + offset;

      if (!is_valid) {
        // The byte piece at `token_index` is structurally invalid. Map it to
        // REPLACEMENT CHARACTER (U+FFFD).
        RET_CHECK_EQ(consumed, 1);
        SetSurface(token_index, kReplacementCharacter);
      } else {
        const absl::string_view utf8 =
            absl::string_view(bytes).substr(offset, consumed);
        for (size_t j = 0; j < consumed; j++) {
          // The last byte piece holds the surface of the original unknown
          // character. The other byte pieces hold an empty string as
          // surface.
          if (j == consumed - 1) {
            SetSurface(token_index + j, utf8);
          } else {
            SetSurface(token_index + j, "");
          }
        }
      }
      offset += consumed;
    }
    RET_CHECK_EQ(token_index_begin + offset, token_index_end);

    return absl::OkStatus();
  };

  int byte_start = 0;
  bool is_bos_ws = true;  // whether we expect a bos ws token to consume.
  bool bos_ws_seen = false;

  for (int i = 0; i < num_tokens; ++i) {
    const int id = get_id(i);
    if (!IsByteId(*lite_processor_, id)) {
      ABSL_RETURN_IF_ERROR(ProcessBytePieces(byte_start, i));

      // if we have seen a bos_ws token or any non-empty token
      if (bos_ws_seen || !detokenized->empty()) is_bos_ws = false;

      byte_start = i + 1;
      const size_t begin_pos = detokenized->size();
      bos_ws_seen =
          DecodeSentencePiece(get_piece(i), id, is_bos_ws, detokenized);
      if (spt != nullptr) {
        auto* mut_sp = spt->mutable_pieces(i);
        mut_sp->set_begin(begin_pos);
        mut_sp->set_end(detokenized->size());
        mut_sp->set_surface(detokenized->data() + begin_pos,
                            detokenized->size() - begin_pos);
      }
    }
  }
  ABSL_RETURN_IF_ERROR(ProcessBytePieces(byte_start, num_tokens));

  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::Decode(absl::Span<const int> ids,
                                            SentencePieceText* spt) const {
  RET_CHECK_STATUS_PROTO(spt);
  const int num_pieces = static_cast<int>(lite_processor_->vocab_size());
  for (const int id : ids) {
    if (id < 0 || id >= num_pieces) {
      return absl::Status(absl::StatusCode::kOutOfRange,
                          absl::StrCat("Invalid id: ", id));
    }
  }

  absl::Span<const int> active_ids = ids;
  std::vector<int> work_ids;
  if (!decode_extra_options_.empty()) {
    work_ids.assign(ids.begin(), ids.end());
    ABSL_RETURN_IF_ERROR(ApplyExtraOptions(decode_extra_options_, &work_ids));
    active_ids = work_ids;
  }

  std::vector<std::string_view> surfaces;
  const auto code = lite_processor_->Decode(
      lite::Span<const int>(active_ids.data(), active_ids.size()),
      spt->mutable_text(), &surfaces);
  ABSL_RETURN_IF_ERROR(ToAbslStatus(code, "Decode failed."));

  const char* text_base = spt->text().data();
  spt->mutable_pieces()->Reserve(active_ids.size());
  for (size_t i = 0; i < active_ids.size(); ++i) {
    auto* sp = spt->add_pieces();
    const int id = active_ids[i];
    const absl::string_view piece = lite_processor_->IdToPiece(id);
    const std::string_view surface = surfaces[i];
    const size_t begin = static_cast<size_t>(surface.data() - text_base);
    sp->set_piece(piece.data(), piece.size());
    sp->set_id(id);
    sp->set_surface(surface.data(), surface.size());
    sp->set_begin(begin);
    sp->set_end(begin + surface.size());
  }
  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::ParallelEncodeInternal(
    absl::string_view input, size_t chunk_len, ThreadPool& thread_pool,
    std::vector<std::string>* pieces, std::vector<int>* ids,
    SentencePieceText* spt) const {
  ABSL_RETURN_IF_ERROR(status());
  if (pieces != nullptr) pieces->clear();
  if (ids != nullptr) ids->clear();
  if (spt != nullptr) spt->Clear();

  chunk_len = std::max<size_t>(1, chunk_len);

  std::string normalized;
  std::vector<size_t> norm_to_orig;
  ABSL_RETURN_IF_ERROR(
      Normalize(input, &normalized, spt != nullptr ? &norm_to_orig : nullptr));

  std::vector<int> merged_ids;
  std::vector<std::string_view> merged_pieces;
  if (!normalized.empty()) {
    // Group pre-tokenized safe sub-chunks into chunks of UTF-8 byte length >=
    // chunk_len.
    std::vector<std::string_view> chunks;
    std::string_view current_chunk;
    auto append_sub_chunk = [&](std::string_view sub_chunk) {
      if (sub_chunk.empty()) return;
      if (current_chunk.empty()) {
        current_chunk = sub_chunk;
      } else {
        current_chunk = std::string_view(
            current_chunk.data(),
            static_cast<size_t>((sub_chunk.data() + sub_chunk.size()) -
                                current_chunk.data()));
      }
      if (current_chunk.size() >= chunk_len) {
        chunks.push_back(current_chunk);
        current_chunk = std::string_view();
      }
    };
    if (model_type_ == TrainerSpec::WORD) {
      for (const auto& w :
           SplitIntoWords(normalized, treat_whitespace_as_suffix_)) {
        append_sub_chunk(w);
      }
    } else {
      ABSL_RETURN_IF_ERROR(
          ToAbslStatus(lite_processor_->PretokenizeAtSafeBoundaries(
                           normalized, append_sub_chunk),
                       "PretokenizeAtSafeBoundaries failed."));
    }
    if (!current_chunk.empty()) {
      chunks.push_back(current_chunk);
    }

    const bool need_piece_views = (pieces != nullptr || spt != nullptr);
    std::vector<std::vector<int>> chunk_ids(chunks.size());
    std::vector<std::vector<std::string_view>> chunk_pieces(
        need_piece_views ? chunks.size() : 0);

    ABSL_RETURN_IF_ERROR(RunBatch(
        chunks.size(),
        [&](size_t i) -> absl::Status {
          return EncodeNormalizedInternal(
              chunks[i], &chunk_ids[i],
              need_piece_views ? &chunk_pieces[i] : nullptr);
        },
        thread_pool));

    // Merge encoded chunks, coalescing consecutive UNK tokens across chunk
    // boundaries when byte fallback is disabled.
    size_t total_tokens = 0;
    for (const auto& c_ids : chunk_ids) {
      total_tokens += c_ids.size();
    }
    merged_ids.reserve(total_tokens);
    if (need_piece_views) {
      merged_pieces.reserve(total_tokens);
    }

    for (size_t c = 0; c < chunks.size(); ++c) {
      const auto& c_ids = chunk_ids[c];
      for (size_t j = 0; j < c_ids.size(); ++j) {
        const int id = c_ids[j];
        const bool is_unk = IsUnknownId(*lite_processor_, id);
        if (!byte_fallback_ && is_unk && !merged_ids.empty() &&
            IsUnknownId(*lite_processor_, merged_ids.back())) {
          if (need_piece_views) {
            auto& back = merged_pieces.back();
            const std::string_view w = chunk_pieces[c][j];
            back = std::string_view(back.data(), back.size() + w.size());
          }
        } else {
          merged_ids.push_back(id);
          if (need_piece_views) {
            merged_pieces.push_back(chunk_pieces[c][j]);
          }
        }
      }
    }
  }

  if (spt != nullptr) {
    ABSL_RETURN_IF_ERROR(PopulateSentencePieceText(
        input, normalized, norm_to_orig, merged_ids, merged_pieces, spt));
  }

  if (pieces != nullptr) {
    PopulatePieceStrings(merged_ids, merged_pieces, pieces);
    ABSL_RETURN_IF_ERROR(ApplyExtraOptions(encode_extra_options_, pieces));
  }

  if (ids != nullptr) {
    *ids = std::move(merged_ids);
    ABSL_RETURN_IF_ERROR(ApplyExtraOptions(encode_extra_options_, ids));
  }

  return absl::OkStatus();
}

absl::Status SentencePieceProcessor::ParallelEncode(
    absl::string_view input, int chunk_len, ThreadPool& thread_pool,
    std::vector<std::string>* pieces) const {
  RET_CHECK_STATUS_STL(pieces);
  RET_CHECK_GT(chunk_len, 0);
  return ParallelEncodeInternal(input, chunk_len, thread_pool, pieces, nullptr,
                                nullptr);
}

absl::Status SentencePieceProcessor::ParallelEncode(
    absl::string_view input, int chunk_len, ThreadPool& thread_pool,
    std::vector<int>* ids) const {
  RET_CHECK_STATUS_STL(ids);
  RET_CHECK_GT(chunk_len, 0);
  return ParallelEncodeInternal(input, chunk_len, thread_pool, nullptr, ids,
                                nullptr);
}

absl::Status SentencePieceProcessor::ParallelEncode(
    absl::string_view input, int chunk_len, ThreadPool& thread_pool,
    SentencePieceText* spt) const {
  RET_CHECK_STATUS_PROTO(spt);
  RET_CHECK_GT(chunk_len, 0);
  return ParallelEncodeInternal(input, chunk_len, thread_pool, nullptr, nullptr,
                                spt);
}

#define RET_CHECK_OR_RETURN_DEFAULT(value)                                   \
  if (!status().ok()) {                                                      \
    LOG(ERROR) << status().message() << "\nReturns default value " << value; \
    return value;                                                            \
  }

absl::Status SentencePieceProcessor::Normalize(absl::string_view input,
                                               std::string* normalized) const {
  ABSL_RETURN_IF_ERROR(status());
  RET_CHECK(normalized != nullptr);
  return ToAbslStatus(lite_processor_->Normalize(input, normalized, nullptr),
                      "Normalize failed.");
}

absl::Status SentencePieceProcessor::Normalize(
    absl::string_view input, std::string* normalized,
    std::vector<size_t>* norm_to_orig) const {
  ABSL_RETURN_IF_ERROR(status());
  RET_CHECK(normalized != nullptr);
  return ToAbslStatus(
      lite_processor_->Normalize(input, normalized, norm_to_orig),
      "Normalize failed.");
}

std::string SentencePieceProcessor::Normalize(absl::string_view input) const {
  std::string normalized;
  Normalize(input, &normalized).IgnoreError();
  return normalized;
}

int SentencePieceProcessor::GetPieceSize() const {
  RET_CHECK_OR_RETURN_DEFAULT(0);
  return static_cast<int>(lite_processor_->vocab_size());
}

int SentencePieceProcessor::PieceToId(absl::string_view piece) const {
  RET_CHECK_OR_RETURN_DEFAULT(-1);
  return lite_processor_->PieceToId(piece);
}

absl::string_view SentencePieceProcessor::IdToPiece(int id) const {
  RET_CHECK_OR_RETURN_DEFAULT("<unk>");
  return lite_processor_->IdToPiece(id);
}

bool SentencePieceProcessor::SafeIdToPiece(int id, std::string* piece) const {
  RET_CHECK_OR_RETURN_DEFAULT(false);
  if (piece == nullptr || id < 0 ||
      id >= static_cast<int>(lite_processor_->vocab_size())) {
    return false;
  }
  const absl::string_view view = lite_processor_->IdToPiece(id);
  piece->assign(view.data(), view.size());
  return true;
}

float SentencePieceProcessor::GetScore(int id) const {
  RET_CHECK_OR_RETURN_DEFAULT(0.0f);
  return lite_processor_->GetScore(id);
}

bool SentencePieceProcessor::IsControl(int id) const {
  RET_CHECK_OR_RETURN_DEFAULT(false);
  return lite_processor_->piece_type(id) == ModelProto::SentencePiece::CONTROL;
}

bool SentencePieceProcessor::IsUnknown(int id) const {
  RET_CHECK_OR_RETURN_DEFAULT(false);
  return id == lite_processor_->unk_id() ||
         lite_processor_->piece_type(id) == ModelProto::SentencePiece::UNKNOWN;
}

bool SentencePieceProcessor::IsUnused(int id) const {
  RET_CHECK_OR_RETURN_DEFAULT(false);
  return lite_processor_->piece_type(id) == ModelProto::SentencePiece::UNUSED;
}

bool SentencePieceProcessor::IsByte(int id) const {
  RET_CHECK_OR_RETURN_DEFAULT(false);
  return lite_processor_->piece_type(id) == ModelProto::SentencePiece::BYTE;
}

int SentencePieceProcessor::unk_id() const {
  return lite_processor_ ? lite_processor_->unk_id() : -1;
}

int SentencePieceProcessor::bos_id() const {
  return lite_processor_ ? lite_processor_->bos_id() : -1;
}

int SentencePieceProcessor::eos_id() const {
  return lite_processor_ ? lite_processor_->eos_id() : -1;
}

int SentencePieceProcessor::pad_id() const {
  return lite_processor_ ? lite_processor_->pad_id() : -1;
}

template <typename T>
absl::Status SentencePieceProcessor::ApplyExtraOptions(
    absl::Span<const ExtraOption> extra_options, T* output) const {
  for (const auto& extra_option : extra_options) {
    switch (extra_option) {
      case REVERSE:
        // Avoid calling std::reverse on empty/single-element containers, which
        // can trigger a null-pointer decrement miscompile in libc++
        // std::__reverse_impl under instrumented Clang/AFL++ builds.
        if constexpr (std::is_same_v<T, SentencePieceText>) {
          if (output->pieces_size() > 1) {
            std::reverse(output->mutable_pieces()->begin(),
                         output->mutable_pieces()->end());
          }
        } else {
          if (output->size() > 1) {
            std::reverse(output->begin(), output->end());
          }
        }
        break;
      case EOS:
        if (const int id = eos_id(); id != -1) {
          if constexpr (std::is_same_v<T, SentencePieceText>) {
            auto* piece = output->add_pieces();
            piece->set_id(id);
            piece->set_piece(eos_piece_.data(), eos_piece_.size());
            piece->set_begin(output->text().size());
            piece->set_end(output->text().size());
          } else {
            using V = typename T::value_type;
            if constexpr (std::is_same_v<V, int>) {
              output->emplace_back(id);
            } else {
              output->emplace_back(eos_piece_);
            }
          }
        }
        break;
      case BOS:
        if (const int id = bos_id(); id != -1) {
          if constexpr (std::is_same_v<T, SentencePieceText>) {
            auto* array = output->mutable_pieces();
            array->Add();
            for (int i = array->size() - 1; i > 0; --i) {
              array->SwapElements(i - 1, i);
            }
            auto* piece = array->Mutable(0);
            piece->set_id(id);
            piece->set_piece(bos_piece_.data(), bos_piece_.size());
            piece->set_begin(0);
            piece->set_end(0);
          } else {
            using V = typename T::value_type;
            if constexpr (std::is_same_v<V, int>) {
              output->emplace(output->begin(), id);
            } else {
              output->emplace(output->begin(), bos_piece_);
            }
          }
        }
        break;
      case UNK_PIECE:
        if constexpr (std::is_same_v<T, SentencePieceText>) {
          for (int i = 0; i < output->pieces_size(); ++i) {
            auto* piece = output->mutable_pieces(i);
            if (IsUnknownId(*lite_processor_, piece->id())) {
              piece->set_piece(unk_piece_.data(), unk_piece_.size());
            }
          }
        }
        break;
      default:
        if constexpr (std::is_same_v<T, SentencePieceText>) {
          output->Clear();
        } else {
          output->clear();
        }
        return absl::InternalError("unknown extra_option type.");
    }
  }
  return absl::OkStatus();
}

bool SentencePieceProcessor::HasUnkPieceOption() const {
  for (const auto& option : encode_extra_options_) {
    if (option == UNK_PIECE) return true;
  }
  return false;
}

absl::Status SentencePieceProcessor::ParseExtraOptions(
    absl::string_view extra_option,
    std::vector<SentencePieceProcessor::ExtraOption>* extra_options) const {
  extra_options->clear();
  if (extra_option.empty()) return absl::OkStatus();

  ABSL_RETURN_IF_ERROR(status());

  for (const auto& s : absl::StrSplit(extra_option, ':')) {
    ExtraOption opt;
    if (s == "bos") {
      RET_CHECK(bos_id() != -1)
          << "id for `" << bos_piece_ << "` is not defined.";
      opt = BOS;
    } else if (s == "eos") {
      RET_CHECK(eos_id() != -1)
          << "id for `" << eos_piece_ << "` is not defined.";
      opt = EOS;
    } else if (s == "reverse") {
      opt = REVERSE;
    } else if (s == "unk" || s == "unk_piece") {
      opt = UNK_PIECE;
    } else {
      return absl::InternalError(
          absl::StrCat("option \"", s, "\" is not available."));
    }
    extra_options->push_back(opt);
  }
  return absl::OkStatus();
}

const ModelProto& SentencePieceProcessor::model_proto() const {
  return model_proto_manager_ ? model_proto_manager_->model_proto()
                              : ModelProto::default_instance();
}

std::string SentencePieceProcessor::serialized_model_proto() const {
  return model_proto_manager_ ? model_proto_manager_->serialized_model_proto()
                              : "";
}

absl::string_view SentencePieceProcessor::serialized_flatbuffer() const {
  return model_proto_manager_ ? model_proto_manager_->serialized_flatbuffer()
                              : absl::string_view();
}

namespace io {
absl::Status LoadModelProto(absl::string_view filename,
                            ModelProto* model_proto) {
  if (filename.empty()) {
    return absl::NotFoundError("model file path should not be empty.");
  }

  auto input = filesystem::NewReadableFile(filename, true);
  ABSL_RETURN_IF_ERROR(input->status());
  std::string serialized;
  if (!input->ReadAll(&serialized)) {
    return absl::InternalError(absl::StrCat("could not read ", filename));
  }
  if (!model_proto->ParseFromArray(serialized.data(), serialized.size())) {
    return absl::InternalError(
        absl::StrCat("could not parse ModelProto from ", filename));
  }

  return absl::OkStatus();
}

absl::Status SaveModelProto(absl::string_view filename,
                            const ModelProto& model_proto) {
  if (filename.empty()) {
    return absl::NotFoundError("model file path should not be empty.");
  }
  auto output = filesystem::NewWritableFile(filename, true);
  ABSL_RETURN_IF_ERROR(output->status());
  RET_CHECK(output->Write(model_proto.SerializeAsString()));

  return absl::OkStatus();
}
}  // namespace io
}  // namespace sentencepiece

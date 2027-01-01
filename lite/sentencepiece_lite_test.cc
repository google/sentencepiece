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

#include <gtest/gtest.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "flatbuffers/flatbuffers.h"
#include "sentencepiece_lite_generated.h"
#include "sentencepiece_model.pb.h"
#include "sentencepiece_model_converters.h"

namespace sentencepiece::lite {
namespace {

std::string GetFilePath(std::string_view path) {
  static constexpr std::string_view kPrefixes[] = {
      "",
      "data/",
      "../data/",
      "../../data/",
      "test_data/",
      "../test_data/",
      "../../test_data/",
      "lite/test_data/",
      "../lite/test_data/",
  };
  for (const auto prefix : kPrefixes) {
    const std::string candidate = std::string(prefix) + std::string(path);
    if (std::ifstream(candidate, std::ios::binary).good()) {
      return candidate;
    }
  }
  const size_t last_slash = path.rfind('/');
  const std::string_view basename = (last_slash != std::string_view::npos)
                                        ? path.substr(last_slash + 1)
                                        : path;
  for (const auto prefix : kPrefixes) {
    const std::string candidate = std::string(prefix) + std::string(basename);
    if (std::ifstream(candidate, std::ios::binary).good()) {
      return candidate;
    }
  }
  std::string alias = std::string(basename);
  if (basename == "test_oss_model.model")
    alias = "botchan_en_unigram_1000.model";
  if (basename == "botchan_1000_bpe.model") alias = "botchan_en_bpe_1000.model";
  if (basename == "wagahaiwa_nekodearu_2000_bpe_byte.model")
    alias = "wagahaiwa_nekodearu_ja_bpe_byte_2000.model";

  for (const auto prefix : kPrefixes) {
    const std::string candidate = std::string(prefix) + alias;
    if (std::ifstream(candidate, std::ios::binary).good()) {
      return candidate;
    }
  }
  return std::string(path);
}

std::string ReadFile(std::string_view path) {
  const std::string actual_path = GetFilePath(path);
  std::ifstream input(actual_path, std::ios::binary);
  EXPECT_TRUE(input) << "Failed to open file: " << path << " (resolved to "
                     << actual_path << ")";
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

class SentencePieceLiteTest
    : public ::testing::TestWithParam<std::string_view> {
 protected:
  void SetUp() override {
    std::string model_path;
    if (GetParam() == "unigram") {
      model_path = "test_data/test_oss_model.model";
    } else if (GetParam() == "bpe") {
      model_path = "test_data/botchan_1000_bpe.model";
    } else {
      model_path =
          "test_data/"
          "wagahaiwa_nekodearu_2000_bpe_byte.model";
    }

    std::string model_bytes = ReadFile(model_path);
    ::sentencepiece::ModelProto proto;
    ASSERT_TRUE(proto.ParseFromString(model_bytes));
    proto_ = proto;
    auto fbs_bytes_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(fbs_bytes_or.ok()) << fbs_bytes_or.status();
    lite_model_data_ = std::move(*fbs_bytes_or);
    lite_processor_ =
        std::make_unique<sentencepiece::lite::SentencePieceLiteProcessor>(
            lite_model_data_);
    ASSERT_EQ(lite_processor_->status(), StatusCode::kOk);
  }

  ::sentencepiece::ModelProto proto_;
  std::string lite_model_data_;
  std::unique_ptr<sentencepiece::lite::SentencePieceLiteProcessor>
      lite_processor_;
  const std::vector<std::string> test_inputs_ = {
      "hello world",
      "Wagahai wa Neko de Aru.",
      "this is a test.",
      "short",
      "",
      "  multiple   spaces  ",
      "🐱 hello 🐱",
      "∑ equation ∑",
  };
};

TEST_P(SentencePieceLiteTest, EncodeDecodeIdempotency) {
  for (const auto& input : test_inputs_) {
    SCOPED_TRACE(input);

    std::vector<int> lite_ids;
    ASSERT_EQ(lite_processor_->Encode(input, &lite_ids), StatusCode::kOk);

    std::string lite_decoded;
    ASSERT_EQ(lite_processor_->Decode(lite_ids, &lite_decoded),
              StatusCode::kOk);

    const bool byte_fallback =
        (lite_processor_->piece_type(lite_processor_->PieceToId("<0x00>")) ==
         static_cast<int>(PieceType_BYTE));
    const int unk_id = lite_processor_->unk_id();
    if (!byte_fallback &&
        std::find(lite_ids.begin(), lite_ids.end(), unk_id) != lite_ids.end()) {
      continue;
    }

    std::vector<int> re_ids;
    ASSERT_EQ(lite_processor_->Encode(lite_decoded, &re_ids), StatusCode::kOk);
    EXPECT_EQ(re_ids, lite_ids);

    std::string re_decoded;
    ASSERT_EQ(lite_processor_->Decode(re_ids, &re_decoded), StatusCode::kOk);
    EXPECT_EQ(re_decoded, lite_decoded);
  }
}

TEST_P(SentencePieceLiteTest, NormalizeAndOffsetSemanticsTest) {
  // 1. Verify general monotonicity and boundary invariants for all inputs.
  for (const auto& input : test_inputs_) {
    SCOPED_TRACE(input);
    std::string norm;
    std::vector<size_t> offsets;
    ASSERT_EQ(lite_processor_->Normalize(input, &norm, &offsets),
              StatusCode::kOk);
    if (norm.empty()) {
      EXPECT_TRUE(offsets.empty());
      continue;
    }
    ASSERT_EQ(offsets.size(), norm.size() + 1);
    EXPECT_LE(offsets[0], input.size());
    for (size_t i = 0; i < norm.size(); ++i) {
      EXPECT_LE(offsets[i], offsets[i + 1]) << "Offsets must be monotonic.";
      EXPECT_LE(offsets[i + 1], input.size())
          << "Offsets must not exceed input size.";
    }
  }

  // 2. Explicitly verify semantic correctness of non-trivial normalization
  // (character expansion, fullwidth-to-halfwidth conversion, and whitespace
  // reduction) by reversing the offset mapping to extract and match original
  // substrings, and verifying independent span normalization equivalence.
  auto verify_substring_mapping = [&](std::string_view input,
                                      std::string_view target_norm_substr,
                                      std::string_view expected_orig_substr) {
    std::string norm;
    std::vector<size_t> offsets;
    ASSERT_EQ(lite_processor_->Normalize(input, &norm, &offsets),
              StatusCode::kOk);
    const size_t pos = norm.find(target_norm_substr);
    ASSERT_NE(pos, std::string::npos)
        << "Normalized text \"" << norm << "\" must contain \""
        << target_norm_substr << "\"";
    const size_t orig_begin = offsets[pos];
    const size_t orig_end = offsets[pos + target_norm_substr.size()];
    ASSERT_LE(orig_end, input.size());
    const std::string_view orig_span =
        input.substr(orig_begin, orig_end - orig_begin);
    EXPECT_EQ(orig_span, expected_orig_substr);

    std::string renorm_orig;
    ASSERT_EQ(lite_processor_->Normalize(orig_span, &renorm_orig),
              StatusCode::kOk);
    std::string_view renorm_view = renorm_orig;
    if (!target_norm_substr.starts_with("\xE2\x96\x81") &&
        renorm_view.starts_with("\xE2\x96\x81")) {
      renorm_view.remove_prefix(3);
    }
    if (renorm_view.empty() && target_norm_substr == "\xE2\x96\x81") {
      renorm_view = target_norm_substr;
    }
    EXPECT_NE(renorm_view.find(target_norm_substr), std::string_view::npos)
        << "Independently normalizing the original span must yield or "
           "contain the normalized span.";
  };

  // Case A: 1-to-2 character expansion ("㍻" -> "平成").
  verify_substring_mapping("㍻元年", "平成", "㍻");
  verify_substring_mapping("㍻元年", "元年", "元年");

  // Case B: Fullwidth-to-halfwidth conversion and space reduction
  // ("ＫＡＤＯＫＡＷＡ").
  verify_substring_mapping("ＫＡＤＯＫＡＷＡ   ABC ", "KADOKAWA",
                           "ＫＡＤＯＫＡＷＡ");
  verify_substring_mapping("ＫＡＤＯＫＡＷＡ   ABC ", "ABC", "ABC");

  // Case C: Leading, trailing, and multiple consecutive whitespace reduction.
  verify_substring_mapping("  multiple   spaces  ", "multiple", "multiple");
  verify_substring_mapping("  multiple   spaces  ", "spaces", "spaces");

  // 3. Verify span normalization equivalence across all tokens for all inputs:
  // For every token piece in the normalized text, extracting its corresponding
  // original span via offset and independently normalizing both spans must
  // yield identical normalized results (Normalize(orig_span) ==
  // Normalize(norm_span)).
  for (const auto& input : test_inputs_) {
    SCOPED_TRACE(input);
    std::string norm;
    std::vector<size_t> offsets;
    ASSERT_EQ(lite_processor_->Normalize(input, &norm, &offsets),
              StatusCode::kOk);
    if (norm.empty()) {
      continue;
    }

    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(lite_processor_->EncodeNormalized(norm, &ids, &pieces),
              StatusCode::kOk);

    size_t curr_pos = 0;
    for (std::string_view piece : pieces) {
      if (curr_pos >= norm.size()) {
        break;
      }
      const size_t pos = norm.find(piece, curr_pos);
      if (pos == std::string_view::npos) {
        continue;
      }
      curr_pos = pos + piece.size();

      const size_t orig_begin = offsets[pos];
      const size_t orig_end = offsets[pos + piece.size()];
      if (orig_end > input.size() || orig_begin >= orig_end) {
        continue;
      }

      const std::string_view orig_span =
          std::string_view(input).substr(orig_begin, orig_end - orig_begin);
      std::string renorm_orig;
      ASSERT_EQ(lite_processor_->Normalize(orig_span, &renorm_orig),
                StatusCode::kOk);
      std::string_view renorm_view = renorm_orig;
      if (!piece.starts_with("\xE2\x96\x81") &&
          renorm_view.starts_with("\xE2\x96\x81")) {
        renorm_view.remove_prefix(3);
      }
      if (renorm_view.empty() && piece == "\xE2\x96\x81") {
        renorm_view = piece;
      }
      EXPECT_NE(renorm_view.find(piece), std::string_view::npos)
          << "Renormalized original span \"" << renorm_view
          << "\" must contain token piece \"" << piece << "\"";
    }
  }
}

TEST_P(SentencePieceLiteTest, EncodeAndDecodeWithPiecesTest) {
  for (const auto& input : test_inputs_) {
    SCOPED_TRACE(input);

    std::string normalized;
    ASSERT_EQ(lite_processor_->Normalize(input, &normalized), StatusCode::kOk);

    std::vector<int> ids;
    std::vector<std::string_view> enc_pieces;
    ASSERT_EQ(lite_processor_->EncodeNormalized(normalized, &ids, &enc_pieces),
              StatusCode::kOk);
    ASSERT_EQ(ids.size(), enc_pieces.size());

    std::string reconstructed_enc;
    for (const auto& p : enc_pieces) {
      if (!normalized.empty()) {
        EXPECT_GE(p.data(), normalized.data());
        EXPECT_LE(p.data() + p.size(), normalized.data() + normalized.size());
      }
      reconstructed_enc.append(p.data(), p.size());
    }
    EXPECT_EQ(reconstructed_enc, normalized);

    std::string decoded;
    std::vector<std::string_view> dec_pieces;
    ASSERT_EQ(
        lite_processor_->Decode(Span<const int>(ids), &decoded, &dec_pieces),
        StatusCode::kOk);
    ASSERT_EQ(ids.size(), dec_pieces.size());

    std::string reconstructed_dec;
    for (const auto& p : dec_pieces) {
      if (!decoded.empty()) {
        EXPECT_GE(p.data(), decoded.data());
        EXPECT_LE(p.data() + p.size(), decoded.data() + decoded.size());
      }
      reconstructed_dec.append(p.data(), p.size());
    }
    EXPECT_EQ(reconstructed_dec, decoded);
  }
}

TEST_P(SentencePieceLiteTest, EncodeNormalizedEquivalence) {
  for (const auto& input : test_inputs_) {
    SCOPED_TRACE(input);

    std::string normalized;
    ASSERT_EQ(lite_processor_->Normalize(input, &normalized), StatusCode::kOk);

    std::vector<int> lite_ids_from_raw;
    ASSERT_EQ(lite_processor_->EncodeNormalized(normalized, &lite_ids_from_raw),
              StatusCode::kOk);

    std::vector<int> lite_ids;
    ASSERT_EQ(lite_processor_->Encode(input, &lite_ids), StatusCode::kOk);

    EXPECT_EQ(lite_ids_from_raw, lite_ids);
  }
}

TEST_P(SentencePieceLiteTest, DecodeSpan) {
  std::string input = "hello world";
  std::vector<int> lite_ids;
  ASSERT_EQ(lite_processor_->Encode(input, &lite_ids), StatusCode::kOk);
  ASSERT_FALSE(lite_ids.empty());

  const int* raw_ids = lite_ids.data();
  const size_t raw_size = lite_ids.size();

  std::string decoded_from_raw;
  ASSERT_EQ(lite_processor_->Decode(Span<const int>(raw_ids, raw_size),
                                    &decoded_from_raw),
            StatusCode::kOk);

  std::string decoded_vector;
  ASSERT_EQ(lite_processor_->Decode(lite_ids, &decoded_vector),
            StatusCode::kOk);
  EXPECT_EQ(decoded_from_raw, decoded_vector);
}

TEST_P(SentencePieceLiteTest, ControlTokensNotMerged) {
  {
    std::vector<int> lite_ids;
    ASSERT_EQ(lite_processor_->Encode("<s>", &lite_ids), StatusCode::kOk);
    // Should not be merged into a single control token ID.
    EXPECT_GT(lite_ids.size(), 1U);
  }
  {
    std::vector<int> lite_ids;
    ASSERT_EQ(lite_processor_->Encode("</s>", &lite_ids), StatusCode::kOk);
    // Should not be merged into a single control token ID.
    EXPECT_GT(lite_ids.size(), 1U);
  }
}

TEST_P(SentencePieceLiteTest, VocabSizeAndPieceType) {
  const size_t vocab_size = lite_processor_->vocab_size();
  EXPECT_EQ(vocab_size, static_cast<size_t>(proto_.pieces_size()));
  EXPECT_GT(vocab_size, 0U);

  for (size_t i = 0; i < vocab_size; ++i) {
    const int type = lite_processor_->piece_type(static_cast<int>(i));
    const auto& sp = proto_.pieces(static_cast<int>(i));
    EXPECT_EQ(type, static_cast<int>(sp.type()));

    const std::string_view piece =
        lite_processor_->IdToPiece(static_cast<int>(i));
    EXPECT_EQ(piece, sp.piece());
    EXPECT_EQ(lite_processor_->PieceToId(piece), static_cast<int>(i));
  }

  // Check out of bounds behavior
  EXPECT_EQ(lite_processor_->piece_type(-1), -1);
  EXPECT_EQ(lite_processor_->piece_type(static_cast<int>(vocab_size)), -1);
  EXPECT_EQ(lite_processor_->IdToPiece(-1), "<unk>");
  EXPECT_EQ(lite_processor_->IdToPiece(static_cast<int>(vocab_size)), "<unk>");
  EXPECT_EQ(lite_processor_->PieceToId("NON_EXISTING_PIECE"),
            lite_processor_->unk_id());
  EXPECT_EQ(lite_processor_->PieceToId(""), lite_processor_->unk_id());
  EXPECT_EQ(lite_processor_->PieceToId(std::string_view("a", 0)),
            lite_processor_->unk_id());
  EXPECT_EQ(lite_processor_->PieceToId(std::string_view()),
            lite_processor_->unk_id());
  EXPECT_EQ(lite_processor_->GetScore(-1), 0.0f);
  EXPECT_EQ(lite_processor_->GetScore(static_cast<int>(vocab_size)), 0.0f);
  EXPECT_EQ(lite_processor_->unk_id(), 0);

  auto find_expected_control_id = [&](std::string_view name) -> int {
    for (int i = 0; i < proto_.pieces_size(); ++i) {
      if (proto_.pieces(i).piece() == name &&
          proto_.pieces(i).type() ==
              ::sentencepiece::ModelProto::SentencePiece::CONTROL) {
        return i;
      }
    }
    return -1;
  };
  EXPECT_EQ(lite_processor_->bos_id(), find_expected_control_id("<s>"));
  EXPECT_EQ(lite_processor_->eos_id(), find_expected_control_id("</s>"));
  EXPECT_EQ(lite_processor_->pad_id(), find_expected_control_id("<pad>"));
}

TEST_P(SentencePieceLiteTest, OwnedBufferConstructor) {
  std::vector<int> lite_ids;
  std::string input = "hello world";

  {
    std::string temp_model_data = lite_model_data_;
    SentencePieceLiteProcessor owned_processor(
        std::make_shared<std::string>(std::move(temp_model_data)));
    ASSERT_EQ(owned_processor.status(), StatusCode::kOk);
    ASSERT_EQ(owned_processor.Encode(input, &lite_ids), StatusCode::kOk);
  }

  std::vector<int> normal_ids;
  ASSERT_EQ(lite_processor_->Encode(input, &normal_ids), StatusCode::kOk);
  EXPECT_EQ(lite_ids, normal_ids);
}

TEST_P(SentencePieceLiteTest, IdempotencyOnLargeCorpus) {
  std::string corpus_path;
  if (GetParam() == "bpe_byte") {
    corpus_path =
        "third_party/sentencepiece/src/test_data/wagahaiwa_nekodearu.txt";
  } else {
    corpus_path = "third_party/sentencepiece/src/test_data/botchan.txt";
  }

  const std::string actual_corpus_path = GetFilePath(corpus_path);
  std::ifstream input_file(actual_corpus_path);
  ASSERT_TRUE(input_file) << "Failed to open corpus file: " << corpus_path
                          << " (resolved to " << actual_corpus_path << ")";

  std::string line;
  int count = 0;
  // Test up to 500 lines to keep test execution fast.
  while (std::getline(input_file, line) && count < 500) {
    ++count;
    SCOPED_TRACE("Line number: " + std::to_string(count));

    std::vector<int> lite_ids;
    ASSERT_EQ(lite_processor_->Encode(line, &lite_ids), StatusCode::kOk);

    std::string lite_decoded;
    ASSERT_EQ(lite_processor_->Decode(lite_ids, &lite_decoded),
              StatusCode::kOk);

    const bool byte_fallback =
        (lite_processor_->piece_type(lite_processor_->PieceToId("<0x00>")) ==
         static_cast<int>(PieceType_BYTE));
    const int unk_id = lite_processor_->unk_id();
    if (!byte_fallback &&
        std::find(lite_ids.begin(), lite_ids.end(), unk_id) != lite_ids.end()) {
      continue;
    }

    std::vector<int> re_ids;
    ASSERT_EQ(lite_processor_->Encode(lite_decoded, &re_ids), StatusCode::kOk);
    EXPECT_EQ(re_ids, lite_ids);

    std::string re_decoded;
    ASSERT_EQ(lite_processor_->Decode(re_ids, &re_decoded), StatusCode::kOk);
    EXPECT_EQ(re_decoded, lite_decoded);
  }
}

TEST(SentencePieceLiteSecurityTest, CorruptedBuffer) {
  std::string corrupted_data = "invalid flatbuffer data";
  SentencePieceLiteProcessor processor(corrupted_data);
  EXPECT_NE(processor.status(), StatusCode::kOk);
}

TEST(SentencePieceLiteSecurityTest, MaliciousTrieBlob) {
  flatbuffers::FlatBufferBuilder fbb;  // NOLINT(misc-include-cleaner)

  std::vector<flatbuffers::Offset<flatbuffers::String>>  // NOLINT
      pieces_offsets;
  pieces_offsets.push_back(fbb.CreateString("<unk>"));
  auto pieces = fbb.CreateVector(pieces_offsets);

  std::vector<float> scores_data = {0.0};
  auto scores = fbb.CreateVector(scores_data);

  std::vector<int8_t> types_data = {static_cast<int8_t>(PieceType_UNKNOWN)};
  auto types = fbb.CreateVector(types_data);

  std::vector<uint32_t> pieces_trie_data = {10240000, 0, 0, 0};
  auto pieces_trie_blob = fbb.CreateVector(
      reinterpret_cast<const uint8_t*>(pieces_trie_data.data()),
      pieces_trie_data.size() * sizeof(uint32_t));

  ModelProtoBuilder builder(fbb);
  builder.add_pieces(pieces);
  builder.add_scores(scores);
  builder.add_types(types);
  builder.add_pieces_trie_blob(pieces_trie_blob);
  builder.add_model_type(ModelType_UNIGRAM);
  auto model_offset = builder.Finish();
  fbb.Finish(model_offset);

  std::string_view model_buffer(
      reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());

  SentencePieceLiteProcessor processor(model_buffer);
  EXPECT_NE(processor.status(), StatusCode::kOk);
}

// Smallest model the converter accepts, so the tests below can vary one thing
// at a time.
::sentencepiece::ModelProto MinimalUnigramProto() {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* piece = proto.add_pieces();
  piece->set_piece("ab");
  piece->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  return proto;
}

TEST(SentencePieceLiteSecurityTest, RejectMisalignedModelBuffer) {
  auto model_or = ::sentencepiece::lite::ToFlatbuffer(MinimalUnigramProto());
  ASSERT_TRUE(model_or.ok()) << model_or.status();

  // The widest scalar in the schema is 4 bytes, and flatbuffers::Verifier only
  // checks offsets relative to the start of the buffer, so a buffer that is
  // itself misaligned passes verification and then yields misaligned loads.
  constexpr size_t kAlignment = 4;

  // Distance to the next address whose residue modulo kAlignment is `residue`.
  const auto shift_for = [](const char* base, size_t residue) {
    return (residue + kAlignment -
            reinterpret_cast<uintptr_t>(base) % kAlignment) %
           kAlignment;
  };

  std::vector<char> aligned_storage(model_or->size() + kAlignment);
  const size_t aligned_shift = shift_for(aligned_storage.data(), 0);
  std::memcpy(aligned_storage.data() + aligned_shift, model_or->data(),
              model_or->size());
  SentencePieceLiteProcessor aligned(std::string_view(
      aligned_storage.data() + aligned_shift, model_or->size()));
  EXPECT_EQ(aligned.status(), StatusCode::kOk);

  std::vector<char> misaligned_storage(model_or->size() + kAlignment);
  const size_t misaligned_shift = shift_for(misaligned_storage.data(), 1);
  std::memcpy(misaligned_storage.data() + misaligned_shift, model_or->data(),
              model_or->size());
  SentencePieceLiteProcessor misaligned(std::string_view(
      misaligned_storage.data() + misaligned_shift, model_or->size()));
  EXPECT_EQ(misaligned.status(), StatusCode::kInvalidArgument);
}

TEST(SentencePieceLiteSecurityTest, RejectOverlongUnkSurface) {
  // Mirrors kMaxPieceLength in sentencepiece_lite.cc.
  constexpr size_t kMaxPieceLength = 4096;

  const struct {
    std::string_view name;
    size_t length;
    StatusCode expected;
  } kCases[] = {
      {"at limit", kMaxPieceLength, StatusCode::kOk},
      {"over limit", kMaxPieceLength + 1, StatusCode::kInternal},
  };

  for (const auto& c : kCases) {
    SCOPED_TRACE(c.name);
    ::sentencepiece::ModelProto proto = MinimalUnigramProto();
    proto.mutable_trainer_spec()->set_unk_surface(std::string(c.length, 'x'));

    auto model_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(model_or.ok()) << model_or.status();
    SentencePieceLiteProcessor processor(*model_or);
    EXPECT_EQ(processor.status(), c.expected);
  }
}

TEST(SentencePieceLiteSecurityTest, RejectNullOutput) {
  auto model_or = ::sentencepiece::lite::ToFlatbuffer(MinimalUnigramProto());
  ASSERT_TRUE(model_or.ok()) << model_or.status();
  SentencePieceLiteProcessor processor(*model_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  EXPECT_EQ(processor.Normalize("ab", nullptr), StatusCode::kInvalidArgument);

  const std::vector<int> ids = {1};
  EXPECT_EQ(processor.Decode(ids, nullptr), StatusCode::kInvalidArgument);

  std::string detok;
  EXPECT_EQ(processor.Decode({-1}, &detok), StatusCode::kOutOfRange);
  EXPECT_EQ(
      processor.Decode({static_cast<int>(processor.vocab_size())}, &detok),
      StatusCode::kOutOfRange);
}

TEST(SentencePieceModelConvertersTest, RejectNaNAndInfUnigramScores) {
  for (float bad_score : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);

    auto* piece_unk = proto.add_pieces();
    piece_unk->set_piece("<unk>");
    piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

    auto* piece1 = proto.add_pieces();
    piece1->set_piece("ab");
    piece1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    piece1->set_score(bad_score);

    auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok());
    ::sentencepiece::lite::SentencePieceLiteProcessor processor(*status_or);
    EXPECT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kInternal);
  }
}

TEST(SentencePieceModelConvertersTest, RejectEmptyVocabulary) {
  ::sentencepiece::ModelProto proto;
  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, RejectDuplicatePiece) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* p1 = proto.add_pieces();
  p1->set_piece("foo");
  p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto* p2 = proto.add_pieces();
  p2->set_piece("foo");
  p2->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, RejectZeroLengthPiece) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* p1 = proto.add_pieces();
  p1->set_piece("");
  p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, RejectTooLongPiece) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* p1 = proto.add_pieces();
  p1->set_piece(std::string(5000, 'a'));
  p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, RejectOutOfBoundsUnkId) {
  auto status_or = ::sentencepiece::lite::ToFlatbuffer(MinimalUnigramProto());
  ASSERT_TRUE(status_or.ok()) << status_or.status();

  std::unique_ptr<::sentencepiece::lite::ModelProtoT> unpacked(
      ::sentencepiece::lite::GetModelProto(status_or->data())->UnPack());
  unpacked->unk_id = 5;
  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(
      ::sentencepiece::lite::ModelProto::Pack(builder, unpacked.get()));
  std::string mutated(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                      builder.GetSize());
  ::sentencepiece::lite::SentencePieceLiteProcessor processor(mutated);
  EXPECT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kInternal);
}

TEST(SentencePieceModelConvertersTest, RejectDuplicateUnknownPiece) {
  ::sentencepiece::ModelProto dup_unk = MinimalUnigramProto();
  auto* extra_unk = dup_unk.add_pieces();
  extra_unk->set_piece("<unk2>");
  extra_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  auto dup_status = ::sentencepiece::lite::ToFlatbuffer(dup_unk);
  EXPECT_FALSE(dup_status.ok());
  EXPECT_EQ(dup_status.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, RejectDenormalizerSpec) {
  ::sentencepiece::ModelProto proto = MinimalUnigramProto();
  proto.mutable_denormalizer_spec()->set_precompiled_charsmap("nonempty");
  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, SpecialIdsExtractionAndControlCheck) {
  // Test case 1: Standard model with UNK, BOS, EOS, PAD as CONTROL symbols
  {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);

    auto* p0 = proto.add_pieces();
    p0->set_piece("<unk>");
    p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

    auto* p1 = proto.add_pieces();
    p1->set_piece("<s>");
    p1->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

    auto* p2 = proto.add_pieces();
    p2->set_piece("</s>");
    p2->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

    auto* p3 = proto.add_pieces();
    p3->set_piece("<pad>");
    p3->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

    auto* p4 = proto.add_pieces();
    p4->set_piece("hello");
    p4->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

    auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok());
    ::sentencepiece::lite::SentencePieceLiteProcessor processor(*status_or);
    EXPECT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kOk);
    EXPECT_EQ(processor.unk_id(), 0);
    EXPECT_EQ(processor.bos_id(), 1);
    EXPECT_EQ(processor.eos_id(), 2);
    EXPECT_EQ(processor.pad_id(), 3);
  }

  // Test case 2: Custom special token names
  {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);
    trainer_spec->set_bos_piece("[BOS]");
    trainer_spec->set_eos_piece("[EOS]");
    trainer_spec->set_pad_piece("[PAD]");

    auto* p0 = proto.add_pieces();
    p0->set_piece("<unk>");
    p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

    auto* p1 = proto.add_pieces();
    p1->set_piece("[BOS]");
    p1->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

    auto* p2 = proto.add_pieces();
    p2->set_piece("[EOS]");
    p2->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

    auto* p3 = proto.add_pieces();
    p3->set_piece("[PAD]");
    p3->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

    auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok());
    ::sentencepiece::lite::SentencePieceLiteProcessor processor(*status_or);
    EXPECT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kOk);
    EXPECT_EQ(processor.bos_id(), 1);
    EXPECT_EQ(processor.eos_id(), 2);
    EXPECT_EQ(processor.pad_id(), 3);
  }

  // Test case 3: <s> piece exists but is NORMAL or USER_DEFINED, not CONTROL
  {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);

    auto* p0 = proto.add_pieces();
    p0->set_piece("<unk>");
    p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

    auto* p1 = proto.add_pieces();
    p1->set_piece("<s>");
    p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

    auto* p2 = proto.add_pieces();
    p2->set_piece("</s>");
    p2->set_type(::sentencepiece::ModelProto::SentencePiece::USER_DEFINED);

    auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok());
    ::sentencepiece::lite::SentencePieceLiteProcessor processor(*status_or);
    EXPECT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kOk);
    // Because types are not CONTROL, bos_id and eos_id must be -1
    EXPECT_EQ(processor.bos_id(), -1);
    EXPECT_EQ(processor.eos_id(), -1);
    EXPECT_EQ(processor.pad_id(), -1);
  }

  // Test case 4: Uninitialized / error processor returns -1
  {
    std::string invalid_buffer = "invalid";
    ::sentencepiece::lite::SentencePieceLiteProcessor processor(invalid_buffer);
    EXPECT_NE(processor.status(), ::sentencepiece::lite::StatusCode::kOk);
    EXPECT_EQ(processor.unk_id(), -1);
    EXPECT_EQ(processor.bos_id(), -1);
    EXPECT_EQ(processor.eos_id(), -1);
    EXPECT_EQ(processor.pad_id(), -1);
  }
}

TEST(SentencePieceModelConvertersTest, AdversarialEmbeddedNullByteInPiece) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* p1 = proto.add_pieces();
  p1->set_piece("foo\0bar", 7);
  p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto* p2 = proto.add_pieces();
  p2->set_piece("foo\0baz", 7);
  p2->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or.ok());
  EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, AdversarialTruncatedUtf8Bigram) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* p1 = proto.add_pieces();
  p1->set_piece("\xE2\x82");
  p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto* p2 = proto.add_pieces();
  p2->set_piece("\xF0\x9F\x98");
  p2->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  if (status_or.ok()) {
    ::sentencepiece::lite::SentencePieceLiteProcessor processor(*status_or);
  }
}

TEST(SentencePieceLiteSecurityTest, NullAndCorruptedModelErrorHandling) {
  ::sentencepiece::lite::SentencePieceLiteProcessor null_proc(
      std::shared_ptr<std::string>(nullptr));
  EXPECT_EQ(null_proc.status(),
            ::sentencepiece::lite::StatusCode::kInvalidArgument);
  std::string output;
  std::vector<int> ids;
  std::vector<std::string_view> out_views;
  EXPECT_FALSE(null_proc.CanSkipNormalization("hello"));
  EXPECT_EQ(null_proc.Normalize("hello", &output),
            ::sentencepiece::lite::StatusCode::kFailedPrecondition);
  EXPECT_EQ(null_proc.Encode("hello", &ids),
            ::sentencepiece::lite::StatusCode::kFailedPrecondition);
  EXPECT_EQ(null_proc.EncodeNormalized("hello", &ids),
            ::sentencepiece::lite::StatusCode::kFailedPrecondition);
  EXPECT_EQ(null_proc.PretokenizeAtSafeBoundaries("hello", &out_views),
            ::sentencepiece::lite::StatusCode::kFailedPrecondition);
  EXPECT_EQ(null_proc.Decode({1, 2}, &output),
            ::sentencepiece::lite::StatusCode::kFailedPrecondition);

  auto bad_buffer = std::make_shared<std::string>("corrupted flatbuffer blob");
  ::sentencepiece::lite::SentencePieceLiteProcessor bad_proc(bad_buffer);
  EXPECT_NE(bad_proc.status(), ::sentencepiece::lite::StatusCode::kOk);
  EXPECT_FALSE(bad_proc.CanSkipNormalization("hello"));
  EXPECT_EQ(bad_proc.Encode("hello", &ids),
            ::sentencepiece::lite::StatusCode::kFailedPrecondition);
}

TEST(SentencePieceLiteSecurityTest, BpeUserDefinedTokens) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* p1 = proto.add_pieces();
  p1->set_piece("\xe2\x96\x81");  //   (space prefix)
  p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  p1->set_score(0.0f);

  auto* p2 = proto.add_pieces();
  p2->set_piece("[SPECIAL]");
  p2->set_type(::sentencepiece::ModelProto::SentencePiece::USER_DEFINED);
  p2->set_score(0.0f);

  auto* p3 = proto.add_pieces();
  p3->set_piece("a");
  p3->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  p3->set_score(-1.0f);

  auto* p4 = proto.add_pieces();
  p4->set_piece("b");
  p4->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  p4->set_score(-2.0f);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok());
  ::sentencepiece::lite::SentencePieceLiteProcessor proc(*status_or);
  ASSERT_EQ(proc.status(), ::sentencepiece::lite::StatusCode::kOk);

  std::vector<int> ids;
  EXPECT_EQ(proc.EncodeNormalized("\xe2\x96\x81"
                                  "a[SPECIAL]b",
                                  &ids),
            ::sentencepiece::lite::StatusCode::kOk);
  ASSERT_EQ(ids.size(), 4U);
  EXPECT_EQ(ids[0], 1);
  EXPECT_EQ(ids[1], 3);  // a
  EXPECT_EQ(ids[2], 2);  // [SPECIAL]
  EXPECT_EQ(ids[3], 4);  // b
}

TEST(SentencePieceLiteSecurityTest, CorruptedTrieStructureValidation) {
  // Test various malformed Double-Array Trie structures that must be rejected
  // by DoubleArrayTrie::Validate() during initialization.
  auto build_and_test = [](const std::vector<uint32_t>& trie_data) {
    flatbuffers::FlatBufferBuilder fbb;
    std::vector<flatbuffers::Offset<flatbuffers::String>> pieces_data = {
        fbb.CreateString("<unk>")};
    auto pieces = fbb.CreateVector(pieces_data);
    std::vector<float> scores_data = {0.0f};
    auto scores = fbb.CreateVector(scores_data);
    std::vector<int8_t> types_data = {static_cast<int8_t>(PieceType_UNKNOWN)};
    auto types = fbb.CreateVector(types_data);
    auto pieces_trie_blob =
        fbb.CreateVector(reinterpret_cast<const uint8_t*>(trie_data.data()),
                         trie_data.size() * sizeof(uint32_t));

    ModelProtoBuilder builder(fbb);
    builder.add_pieces(pieces);
    builder.add_scores(scores);
    builder.add_types(types);
    builder.add_pieces_trie_blob(pieces_trie_blob);
    builder.add_model_type(ModelType_UNIGRAM);
    fbb.Finish(builder.Finish());

    std::string_view model_buffer(
        reinterpret_cast<const char*>(fbb.GetBufferPointer()), fbb.GetSize());
    SentencePieceLiteProcessor processor(model_buffer);
    EXPECT_NE(processor.status(), StatusCode::kOk);
    std::vector<int> ids;
    EXPECT_NE(processor.Encode("hello", &ids), StatusCode::kOk);
  };

  // Case 1: Root node has non-zero label (label must be 0 for root)
  build_and_test({1, 0, 0, 0});
  // Case 2: Root node has leaf bit set (root cannot be a leaf)
  build_and_test({(1U << 31), 0, 0, 0});
  // Case 3: Root node has zero offset (must have non-zero transition offset)
  build_and_test({0, 0, 0, 0});
  // Case 4: Internal node (i=1) has OOB child transition offset
  build_and_test({16, 1000000, 0, 0});
  // Case 5: Internal node claims leaf bit, but target is not leaf (label <=
  // 0xFF)
  build_and_test({16, (1U << 31) | 2, 10, 0});
  // Case 6: Leaf node (i=1, label > 0xFF) has OOB suffix link value
  build_and_test({16, 0x100 | 1000000, 0, 0});
}

TEST(SentencePieceModelConvertersTest, RejectUnsupportedModelTypes) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::WORD);
  trainer_spec->set_unk_id(0);
  auto* p0 = proto.add_pieces();
  p0->set_piece("<unk>");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto status_or_word = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or_word.ok());
  EXPECT_EQ(status_or_word.status().code(), absl::StatusCode::kInvalidArgument);

  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::CHAR);
  auto status_or_char = ::sentencepiece::lite::ToFlatbuffer(proto);
  EXPECT_FALSE(status_or_char.ok());
  EXPECT_EQ(status_or_char.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SentencePieceModelConvertersTest, LongestPrefixLookupRegressionTest) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_add_dummy_prefix(false);
  normalizer_spec->set_remove_extra_whitespaces(false);
  normalizer_spec->set_escape_whitespaces(false);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  for (const char* char_piece : {"f", "o", "b", "a", "r", "z"}) {
    auto* cp = proto.add_pieces();
    cp->set_piece(char_piece);
    cp->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    cp->set_score(1);
  }

  // Overlapping user-defined pieces to test longest match preference
  auto* piece_foo = proto.add_pieces();
  piece_foo->set_piece("foo");
  piece_foo->set_type(::sentencepiece::ModelProto::SentencePiece::USER_DEFINED);
  piece_foo->set_score(1);

  auto* piece_foobar = proto.add_pieces();
  piece_foobar->set_piece("foobar");
  piece_foobar->set_type(
      ::sentencepiece::ModelProto::SentencePiece::USER_DEFINED);
  piece_foobar->set_score(1);

  auto* piece_foobarbaz = proto.add_pieces();
  piece_foobarbaz->set_piece("foobarbaz");
  piece_foobarbaz->set_type(
      ::sentencepiece::ModelProto::SentencePiece::USER_DEFINED);
  piece_foobarbaz->set_score(1);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok());
  const std::string& binary_model = *status_or;

  ::sentencepiece::lite::SentencePieceLiteProcessor processor(binary_model);
  ASSERT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kOk);

  std::vector<int> ids;
  EXPECT_EQ(processor.Encode("foobarbazfoo", &ids),
            ::sentencepiece::lite::StatusCode::kOk);
  std::vector<int> expected_ids = {9, 7};
  EXPECT_EQ(ids, expected_ids);
}

TEST(SentencePieceModelConvertersTest, StrictBigramPreTokenizationTest) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto* piece1 = proto.add_pieces();
  piece1->set_piece("ab");
  piece1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  piece1->set_score(-1.0);

  auto* piece2 = proto.add_pieces();
  piece2->set_piece("bc");
  piece2->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  piece2->set_score(-1.0);

  auto* piece3 = proto.add_pieces();
  piece3->set_piece("xy");
  piece3->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  piece3->set_score(-1.0);

  for (const char* char_piece : {"a", "b", "c", "x", "y"}) {
    auto* cp = proto.add_pieces();
    cp->set_piece(char_piece);
    cp->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    cp->set_score(-10.0);
  }

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok());

  const std::string& binary_model = *status_or;
  ::sentencepiece::lite::SentencePieceLiteProcessor processor(binary_model);
  ASSERT_EQ(processor.status(), ::sentencepiece::lite::StatusCode::kOk);

  std::vector<std::string_view> chunks;
  EXPECT_EQ(processor.PretokenizeAtSafeBoundaries("abcxy", &chunks),
            ::sentencepiece::lite::StatusCode::kOk);
  std::vector<std::string_view> expected_chunks = {"abc", "xy"};
  EXPECT_EQ(chunks, expected_chunks);

  std::vector<int> ids;
  EXPECT_EQ(processor.Encode("abcxy", &ids),
            ::sentencepiece::lite::StatusCode::kOk);
  EXPECT_FALSE(ids.empty());
}

TEST(SentencePieceLiteUnigramPrecisionTest,
     PreservesSmallScoreMarginsOnLongPrefix) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(false);
  normalizer_spec->set_remove_extra_whitespaces(false);
  normalizer_spec->set_escape_whitespaces(false);

  auto add_piece = [&proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = proto.add_pieces();
    p->set_piece(piece.data(), piece.size());
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0.0f,
            ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);  // 0
  add_piece("p", -10000.0f);                                       // 1
  add_piece("a", -10.0f);                                          // 2
  add_piece("b", -10.0f);                                          // 3
  add_piece("c", -9.998f);                                         // 4
  add_piece("ab", -9.998f);                                        // 5
  add_piece("bc", -10.0f);                                         // 6

  auto fbs_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs_or.ok()) << fbs_or.status();
  SentencePieceLiteProcessor processor(*fbs_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // "ab" + "c" (-19.996) beats "a" + "bc" (-20.000) by 0.004 regardless of
  // prefix magnitude.
  for (size_t prefix_len : {size_t{0}, size_t{8}, size_t{20}}) {
    std::string input(prefix_len, 'p');
    input += "abc";
    std::vector<int> ids;
    ASSERT_EQ(processor.Encode(input, &ids), StatusCode::kOk);
    std::vector<int> expected(prefix_len, 1);
    expected.push_back(5);
    expected.push_back(4);
    EXPECT_EQ(ids, expected) << "prefix_len=" << prefix_len;
  }
}

TEST(SentencePieceLiteUnigramRingBufferTest, LongPieceAndRingWrapAround) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_add_dummy_prefix(false);
  normalizer_spec->set_remove_extra_whitespaces(false);
  normalizer_spec->set_escape_whitespaces(false);

  auto add_piece = [&proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = proto.add_pieces();
    p->set_piece(piece.data(), piece.size());
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0.0f,
            ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);  // 0
  add_piece("a", -5.0f);                                           // 1
  add_piece("b", -5.0f);                                           // 2
  // 200-byte piece forces heap-backed score ring (window = 256 > inline 128).
  const std::string long_piece(200, 'a');
  add_piece(long_piece, -1.0f);  // 3
  add_piece("ba", -2.0f);        // 4

  auto fbs_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs_or.ok()) << fbs_or.status();
  SentencePieceLiteProcessor processor(*fbs_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // Short input exercises the clamped `size + 1 < window` allocation path.
  {
    std::vector<int> ids;
    ASSERT_EQ(processor.Encode("ba", &ids), StatusCode::kOk);
    EXPECT_EQ(ids, std::vector<int>({4}));
  }

  // Input > 1000 bytes wraps the 256-slot score ring multiple times while
  // combining long matches, short overlapping matches, and OOV chars.
  std::string input;
  std::vector<int> expected;
  for (int i = 0; i < 5; ++i) {
    input += "ba";
    expected.push_back(4);
    input += long_piece;
    expected.push_back(3);
    input += "z";
    expected.push_back(0);
  }

  std::vector<int> ids;
  ASSERT_EQ(processor.Encode(input, &ids), StatusCode::kOk);
  EXPECT_EQ(ids, expected);
}

TEST_P(SentencePieceLiteTest, SampleNormalizedTest) {
  for (const auto& input : test_inputs_) {
    SCOPED_TRACE(input);
    std::string normalized;
    ASSERT_EQ(lite_processor_->Normalize(input, &normalized), StatusCode::kOk);
    if (normalized.empty()) continue;

    // Simple deterministic 64-bit LCG (Linear Congruential Generator) using
    // Knuth's MMIX constants for testing purposes.
    uint64_t state = 123456789;
    auto uniform_sampler = [&state]() -> float {
      state = state * 6364136223846793005ULL + 1ULL;
      return static_cast<float>((state >> 33) & 0x7FFFFFFF) /
             static_cast<float>(0x80000000ULL);
    };

    // 1. In deterministic mode (alpha == 0.0f), SampleNormalized must produce
    // identical results to EncodeNormalized.
    std::vector<int> det_ids, enc_ids;
    std::vector<std::string_view> det_pieces, enc_pieces;
    ASSERT_EQ(lite_processor_->SampleNormalized(
                  normalized, 0.0f, uniform_sampler, &det_ids, &det_pieces),
              StatusCode::kOk);
    ASSERT_EQ(
        lite_processor_->EncodeNormalized(normalized, &enc_ids, &enc_pieces),
        StatusCode::kOk);
    EXPECT_EQ(det_ids, enc_ids);
    EXPECT_EQ(det_pieces, enc_pieces);

    // 2. With positive inverse temperature / dropout (alpha = 0.5f), running
    // multiple trials should yield valid segmentations and demonstrate
    // diversity on non-trivial strings.
    for (int trial = 0; trial < 10; ++trial) {
      std::vector<int> sample_ids;
      std::vector<std::string_view> sample_pieces;
      ASSERT_EQ(
          lite_processor_->SampleNormalized(normalized, 0.5f, uniform_sampler,
                                            &sample_ids, &sample_pieces),
          StatusCode::kOk);
      ASSERT_EQ(sample_ids.size(), sample_pieces.size());

      // Reconstructed pieces must match normalized text.
      std::string reconstructed;
      for (const auto& p : sample_pieces) {
        reconstructed.append(p.data(), p.size());
      }
      EXPECT_EQ(reconstructed, normalized);
    }

    // 3. Passing a negative alpha (< 0.0f) must return kInvalidArgument.
    std::vector<int> invalid_ids;
    EXPECT_EQ(lite_processor_->SampleNormalized(normalized, -0.1f,
                                                uniform_sampler, &invalid_ids),
              StatusCode::kInvalidArgument);
  }
}

// BPE uses a linear-scan agenda for chunks with up to 16 initial symbols and a
// binary heap beyond that. Both agendas must produce identical segmentations
// (deterministic and BPE-dropout), including at the 16/17-symbol boundary.
TEST_P(SentencePieceLiteTest, BpeLinearAndHeapAgendasAreEquivalent) {
  // Chunks of 1..40 symbols around the agenda threshold, plus a few real
  // words. Inputs are single pre-tokenized chunks, so they are fed to
  // EncodeNormalizedChunk directly; EncodeNormalized covers the full path.
  std::vector<std::string> inputs = {
      "a",           "ab",       "the",   "hello",
      "▁hello",      "▁Wagahai", "▁neko", "吾輩は猫である",
      "▁ユニコード", "▁test."};
  const std::string alphabet = "abcdefghijklmnopqrstuvwxyz";
  for (int n = 1; n <= 40; ++n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += alphabet[(i * 7) % alphabet.size()];
    inputs.push_back(s);
    inputs.push_back("▁" + s);
  }

  // Deterministic sampler shared by both runs: reseeded before each call so
  // the two agendas observe the same random sequence.
  uint64_t state = 0;
  auto uniform_sampler = [&state]() -> float {
    state = state * 6364136223846793005ULL + 1ULL;
    return static_cast<float>((state >> 33) & 0x7FFFFFFF) /
           static_cast<float>(0x80000000ULL);
  };

  struct Result {
    std::vector<int> chunk_ids, full_ids, sample_ids;
    std::vector<std::string_view> chunk_pieces, full_pieces, sample_pieces;
  };
  auto run = [&](std::string_view input) {
    Result r;
    EXPECT_EQ(lite_processor_->EncodeNormalizedChunk(input, &r.chunk_ids,
                                                     &r.chunk_pieces),
              StatusCode::kOk);
    EXPECT_EQ(
        lite_processor_->EncodeNormalized(input, &r.full_ids, &r.full_pieces),
        StatusCode::kOk);
    state = 987654321;
    EXPECT_EQ(
        lite_processor_->SampleNormalized(input, 0.3f, uniform_sampler,
                                          &r.sample_ids, &r.sample_pieces),
        StatusCode::kOk);
    return r;
  };

  for (const auto& input : inputs) {
    SCOPED_TRACE(input);
    // Default threshold (16): linear agenda for short chunks.
    lite_processor_->SetLinearMergeMaxSymbolsForTesting(16);
    const Result linear = run(input);
    // Threshold 0: heap agenda for every chunk.
    lite_processor_->SetLinearMergeMaxSymbolsForTesting(0);
    const Result heap = run(input);
    lite_processor_->SetLinearMergeMaxSymbolsForTesting(16);

    EXPECT_EQ(linear.chunk_ids, heap.chunk_ids);
    EXPECT_EQ(linear.chunk_pieces, heap.chunk_pieces);
    EXPECT_EQ(linear.full_ids, heap.full_ids);
    EXPECT_EQ(linear.full_pieces, heap.full_pieces);
    EXPECT_EQ(linear.sample_ids, heap.sample_ids);
    EXPECT_EQ(linear.sample_pieces, heap.sample_pieces);
  }
}

// Same equivalence check on a synthetic BPE vocabulary with UNUSED pieces.
// Every string over {a,b,c} of length <= 4 is a piece and one third of the
// multi-character pieces are UNUSED, so the same UNUSED piece is queued via
// several different splits and the "last queued split wins" `rev_merge`
// semantics must match between the two agendas as well.
TEST(SentencePieceLiteTest, BpeLinearAndHeapAgendasAreEquivalentWithUnused) {
  ::sentencepiece::ModelProto model_proto;
  model_proto.mutable_trainer_spec()->set_model_type(
      ::sentencepiece::TrainerSpec::BPE);
  model_proto.mutable_trainer_spec()->set_unk_id(0);
  auto add_piece = [&model_proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = model_proto.add_pieces();
    p->set_piece(piece.data(), piece.size());
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  uint64_t state = 42;
  auto next_random = [&state]() -> uint32_t {
    state = state * 6364136223846793005ULL + 1ULL;
    return static_cast<uint32_t>(state >> 33);
  };
  const std::string alphabet = "abc";
  std::vector<std::string> pieces = {""};
  for (int len = 1; len <= 4; ++len) {
    std::vector<std::string> longer;
    for (const auto& prefix : pieces) {
      if (prefix.size() != static_cast<size_t>(len - 1)) continue;
      for (char c : alphabet) longer.push_back(prefix + c);
    }
    for (const auto& piece : longer) {
      // Distinct scores so merge ranks are a strict total order.
      const float score = -static_cast<float>(next_random() % 100000) / 10.0f;
      const bool unused = piece.size() >= 2 && next_random() % 3 == 0;
      add_piece(piece, score,
                unused ? ::sentencepiece::ModelProto::SentencePiece::UNUSED
                       : ::sentencepiece::ModelProto::SentencePiece::NORMAL);
    }
    pieces.insert(pieces.end(), longer.begin(), longer.end());
  }

  auto status_or = ToFlatbuffer(model_proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  uint64_t sampler_state = 0;
  auto uniform_sampler = [&sampler_state]() -> float {
    sampler_state = sampler_state * 6364136223846793005ULL + 1ULL;
    return static_cast<float>((sampler_state >> 33) & 0x7FFFFFFF) /
           static_cast<float>(0x80000000ULL);
  };
  struct Result {
    std::vector<int> ids, sample_ids;
    std::vector<std::string_view> pieces, sample_pieces;
  };
  auto run = [&](std::string_view input) {
    Result r;
    EXPECT_EQ(processor.EncodeNormalizedChunk(input, &r.ids, &r.pieces),
              StatusCode::kOk);
    sampler_state = 987654321;
    EXPECT_EQ(processor.SampleNormalized(input, 0.3f, uniform_sampler,
                                         &r.sample_ids, &r.sample_pieces),
              StatusCode::kOk);
    return r;
  };

  for (int trial = 0; trial < 200; ++trial) {
    std::string input;
    const int length = 1 + next_random() % 40;
    for (int i = 0; i < length; ++i) input += alphabet[next_random() % 3];
    SCOPED_TRACE(input);

    processor.SetLinearMergeMaxSymbolsForTesting(16);
    const Result linear = run(input);
    processor.SetLinearMergeMaxSymbolsForTesting(0);
    const Result heap = run(input);

    EXPECT_EQ(linear.ids, heap.ids);
    EXPECT_EQ(linear.pieces, heap.pieces);
    EXPECT_EQ(linear.sample_ids, heap.sample_ids);
    EXPECT_EQ(linear.sample_pieces, heap.sample_pieces);
    // Sanity: the segmentation covers the input and never emits UNUSED ids.
    std::string joined;
    for (auto piece : linear.pieces) joined.append(piece.data(), piece.size());
    EXPECT_EQ(joined, input);
    for (int id : linear.ids) {
      EXPECT_NE(processor.piece_type(id),
                static_cast<int>(::sentencepiece::lite::PieceType_UNUSED));
    }
  }
}

TEST_P(SentencePieceLiteTest, PretokenizeWithFunctionRefReceiver) {
  if (lite_processor_ == nullptr ||
      lite_processor_->status() != StatusCode::kOk) {
    GTEST_SKIP() << "Model non-existent or invalid";
  }

  std::string normalized;
  ASSERT_EQ(
      lite_processor_->Normalize("Hello World. This is a test.", &normalized),
      StatusCode::kOk);

  std::vector<std::string> chunks_vector;
  EXPECT_EQ(lite_processor_->PretokenizeAtSafeBoundaries(
                normalized,
                [&chunks_vector](std::string_view chunk) {
                  chunks_vector.emplace_back(chunk);
                }),
            StatusCode::kOk);

  std::vector<std::string_view> chunks_legacy;
  EXPECT_EQ(
      lite_processor_->PretokenizeAtSafeBoundaries(normalized, &chunks_legacy),
      StatusCode::kOk);

  ASSERT_EQ(chunks_vector.size(), chunks_legacy.size());
  for (size_t i = 0; i < chunks_vector.size(); ++i) {
    EXPECT_EQ(chunks_vector[i], chunks_legacy[i]);
  }
}

TEST_P(SentencePieceLiteTest, PretokenizeAtSafeBoundariesSWARAndMultilingual) {
  if (lite_processor_ == nullptr ||
      lite_processor_->status() != StatusCode::kOk) {
    GTEST_SKIP() << "Model non-existent or invalid";
  }

  const std::vector<std::string> test_cases = {
      "The quick brown fox jumps over the lazy dog.",
      "Hello123World456! SWAR acceleration test with 日本語 and emojis 🎉.",
      "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789.",
      "",
  };

  for (const auto& text : test_cases) {
    std::string normalized;
    ASSERT_EQ(lite_processor_->Normalize(text, &normalized), StatusCode::kOk);

    std::vector<std::string_view> chunks;
    EXPECT_EQ(lite_processor_->PretokenizeAtSafeBoundaries(normalized, &chunks),
              StatusCode::kOk);

    // 1. In standard Unigram/BPE models, contiguous ASCII letter sequences
    //    [a-zA-Z]+ are never split across chunk boundaries.
    if (GetParam() != "bpe_byte") {
      auto is_ascii_alpha = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
      };
      for (size_t i = 0; i + 1 < chunks.size(); ++i) {
        const bool ends_with_alpha =
            !chunks[i].empty() && is_ascii_alpha(chunks[i].back());
        const bool starts_with_alpha =
            !chunks[i + 1].empty() && is_ascii_alpha(chunks[i + 1].front());
        EXPECT_FALSE(ends_with_alpha && starts_with_alpha)
            << "Alpha sequence inappropriately split between chunks: '"
            << chunks[i] << "' and '" << chunks[i + 1] << "'";
      }
    }

    // 2. All chunks concatenated must exactly reconstruct the normalized text.
    std::string reconstructed;
    for (std::string_view chunk : chunks) {
      reconstructed.append(chunk.data(), chunk.size());
    }
    EXPECT_EQ(reconstructed, normalized);
  }
}

TEST(SentencePieceLiteNormalizerTest, IdentityNormalizerSWARAndOffsets) {
  auto create_identity_model = [](bool add_dummy_prefix,
                                  bool remove_extra_whitespaces,
                                  bool escape_whitespaces,
                                  bool treat_whitespace_as_suffix) {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);
    trainer_spec->set_treat_whitespace_as_suffix(treat_whitespace_as_suffix);

    auto* normalizer_spec = proto.mutable_normalizer_spec();
    normalizer_spec->set_name("identity");
    normalizer_spec->set_add_dummy_prefix(add_dummy_prefix);
    normalizer_spec->set_remove_extra_whitespaces(remove_extra_whitespaces);
    normalizer_spec->set_escape_whitespaces(escape_whitespaces);

    auto* piece_unk = proto.add_pieces();
    piece_unk->set_piece("<unk>");
    piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

    auto* piece1 = proto.add_pieces();
    piece1->set_piece("a");
    piece1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    piece1->set_score(-1.0f);

    auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    EXPECT_TRUE(status_or.ok()) << status_or.status();
    return std::move(status_or.value());
  };

  // 1. Standard configuration (dummy prefix, remove extra whitespaces, escape
  // whitespaces)
  std::string model_buf = create_identity_model(true, true, true, false);
  SentencePieceLiteProcessor processor(model_buf);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  struct TestCase {
    std::string input;
    std::string expected_norm;
  };

  const std::vector<TestCase> cases = {
      {"hello world",
       "\xE2\x96\x81"
       "hello\xE2\x96\x81"
       "world"},
      {"  hello   world  ",
       "\xE2\x96\x81"
       "hello\xE2\x96\x81"
       "world"},
      {"abcdefghijklmnopqrstuvwxyz0123456789",
       "\xE2\x96\x81"
       "abcdefghijklmnopqrstuvwxyz0123456789"},
      {"日本語のテスト",
       "\xE2\x96\x81"
       "日本語のテスト"},
      {"日本語 と English",
       "\xE2\x96\x81"
       "日本語\xE2\x96\x81"
       "と\xE2\x96\x81"
       "English"},
      {"", ""},
      {"   ", ""},
  };

  for (const auto& tc : cases) {
    std::string norm;
    std::vector<size_t> offsets;
    ASSERT_EQ(processor.Normalize(tc.input, &norm, &offsets), StatusCode::kOk);
    EXPECT_EQ(norm, tc.expected_norm);
    if (!norm.empty()) {
      ASSERT_EQ(offsets.size(), norm.size() + 1);
      EXPECT_LE(offsets.back(), tc.input.size());
      for (size_t i = 0; i < norm.size(); ++i) {
        EXPECT_LE(offsets[i], offsets[i + 1]);
      }
    }
  }

  // 2. Raw unescaped configuration (no dummy prefix, no whitespace removal, no
  // escape)
  std::string raw_model_buf = create_identity_model(false, false, false, false);
  SentencePieceLiteProcessor raw_processor(raw_model_buf);
  ASSERT_EQ(raw_processor.status(), StatusCode::kOk);
  std::string norm;
  std::vector<size_t> offsets;
  ASSERT_EQ(raw_processor.Normalize("  hello  world  ", &norm, &offsets),
            StatusCode::kOk);
  EXPECT_EQ(norm, "  hello  world  ");
  ASSERT_EQ(offsets.size(), norm.size() + 1);
  for (size_t i = 0; i < offsets.size(); ++i) {
    EXPECT_EQ(offsets[i], i);
  }

  // 3. Suffix whitespace configuration
  std::string suffix_model_buf = create_identity_model(true, true, true, true);
  SentencePieceLiteProcessor suffix_processor(suffix_model_buf);
  ASSERT_EQ(suffix_processor.status(), StatusCode::kOk);
  std::string suffix_norm;
  ASSERT_EQ(suffix_processor.Normalize("hello world", &suffix_norm),
            StatusCode::kOk);
  EXPECT_EQ(suffix_norm, "hello\xE2\x96\x81world\xE2\x96\x81");
}

TEST(SentencePieceLiteNormalizerTest, All16NormalizerSpecPermutations) {
  auto create_model = [](bool add_dummy_prefix, bool remove_extra_whitespaces,
                         bool escape_whitespaces,
                         bool treat_whitespace_as_suffix) {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);
    trainer_spec->set_treat_whitespace_as_suffix(treat_whitespace_as_suffix);

    auto* normalizer_spec = proto.mutable_normalizer_spec();
    normalizer_spec->set_name("identity");
    normalizer_spec->set_add_dummy_prefix(add_dummy_prefix);
    normalizer_spec->set_remove_extra_whitespaces(remove_extra_whitespaces);
    normalizer_spec->set_escape_whitespaces(escape_whitespaces);

    auto* piece_unk = proto.add_pieces();
    piece_unk->set_piece("<unk>");
    piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

    auto* piece1 = proto.add_pieces();
    piece1->set_piece("a");
    piece1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    piece1->set_score(-1.0f);

    auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    EXPECT_TRUE(status_or.ok()) << status_or.status();
    return std::move(status_or.value());
  };

  const std::vector<std::string> test_inputs = {
      "",
      " ",
      "   ",
      "hello",
      "  hello",
      "hello  ",
      "hello world",
      "  hello   world  ",
      "a",
      " a ",
      "日本語のテスト",
      "  日本語  の  テスト  ",
      "日本語 と English 123 !?",
      "A B C D E F G",
      "  A   B   C  ",
      "invalid\xff\xfeutf8",
  };

  for (int mask = 0; mask < 16; ++mask) {
    const bool add_dummy_prefix = (mask & 1) != 0;
    const bool remove_extra_whitespaces = (mask & 2) != 0;
    const bool escape_whitespaces = (mask & 4) != 0;
    const bool treat_whitespace_as_suffix = (mask & 8) != 0;

    std::string model_buf =
        create_model(add_dummy_prefix, remove_extra_whitespaces,
                     escape_whitespaces, treat_whitespace_as_suffix);
    SentencePieceLiteProcessor processor(model_buf);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    const std::string_view space_symbol =
        escape_whitespaces ? "\xE2\x96\x81" : " ";

    for (const auto& input : test_inputs) {
      // Verify that the fast path (offset == nullptr, using
      // NormalizeIdentityFast) and the general path (offset != nullptr,
      // tracking character offsets) produce the exact same normalized string.
      std::string norm_fast;
      ASSERT_EQ(processor.Normalize(input, &norm_fast, nullptr),
                StatusCode::kOk);

      std::string norm_with_offsets;
      std::vector<size_t> offsets;
      ASSERT_EQ(processor.Normalize(input, &norm_with_offsets, &offsets),
                StatusCode::kOk);

      EXPECT_EQ(norm_fast, norm_with_offsets)
          << "Mismatch for mask=" << mask << " input=[" << input << "]";

      const bool expected_can_skip =
          input.empty() ||
          (!add_dummy_prefix && !remove_extra_whitespaces &&
           (!escape_whitespaces || input.find(' ') == std::string_view::npos) &&
           input != "invalid\xff\xfeutf8");
      EXPECT_EQ(processor.CanSkipNormalization(input), expected_can_skip)
          << "CanSkipNormalization mismatch for mask=" << mask << " input=["
          << input << "]";
      if (processor.CanSkipNormalization(input)) {
        EXPECT_EQ(norm_fast, input);
      }

      std::vector<int> encoded_ids;
      std::vector<int> expected_ids;
      ASSERT_EQ(processor.Encode(input, &encoded_ids), StatusCode::kOk);
      ASSERT_EQ(processor.EncodeNormalized(norm_fast, &expected_ids),
                StatusCode::kOk);
      EXPECT_EQ(encoded_ids, expected_ids)
          << "Encode mismatch for mask=" << mask << " input=[" << input << "]";

      if (input.empty() ||
          (remove_extra_whitespaces &&
           input.find_first_not_of(' ') == std::string::npos)) {
        EXPECT_TRUE(norm_fast.empty());
      } else {
        if (!treat_whitespace_as_suffix && add_dummy_prefix) {
          EXPECT_TRUE(std::string_view(norm_fast).starts_with(space_symbol));
        }
        if (treat_whitespace_as_suffix && add_dummy_prefix) {
          EXPECT_TRUE(std::string_view(norm_fast).ends_with(space_symbol));
        }
        if (remove_extra_whitespaces) {
          EXPECT_FALSE(std::string_view(norm_fast).find("  ") !=  // NOLINT
                           std::string_view::npos &&
                       !escape_whitespaces);
        }

        ASSERT_EQ(offsets.size(), norm_fast.size() + 1);
        EXPECT_LE(offsets.back(), input.size());
        for (size_t i = 0; i < norm_fast.size(); ++i) {
          EXPECT_LE(offsets[i], offsets[i + 1]);
        }
      }
    }
  }
}

TEST(SentencePieceLiteNormalizerTest, InvalidUTF8ReplacementCharacterTest) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(true);
  normalizer_spec->set_remove_extra_whitespaces(true);
  normalizer_spec->set_escape_whitespaces(true);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);

  auto status_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(status_or.value());
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  const std::string kRepl = "\xEF\xBF\xBD";

  struct InvalidCase {
    std::string input;
    std::string expected_norm;
  };

  const std::vector<InvalidCase> cases = {
      {"\xFF", "\xE2\x96\x81" + kRepl},
      {"\x80", "\xE2\x96\x81" + kRepl},
      {"\xC0\xAF", "\xE2\x96\x81" + kRepl + kRepl},
      {"hello\xFFworld", "\xE2\x96\x81hello" + kRepl + "world"},
      {"  hello \xFF world  ",
       "\xE2\x96\x81hello\xE2\x96\x81" + kRepl + "\xE2\x96\x81world"},
      {"テスト\x80です", "\xE2\x96\x81テスト" + kRepl + "です"},
      {"\xFF\xFE", "\xE2\x96\x81" + kRepl + kRepl},
  };

  for (const auto& tc : cases) {
    // Verify that the fast path (offset == nullptr) and general path (offset !=
    // nullptr) both produce the exact same normalized output with replacement
    // characters.
    std::string norm_fast;
    ASSERT_EQ(processor.Normalize(tc.input, &norm_fast, nullptr),
              StatusCode::kOk);
    EXPECT_EQ(norm_fast, tc.expected_norm);

    std::string norm_with_offsets;
    std::vector<size_t> offsets;
    ASSERT_EQ(processor.Normalize(tc.input, &norm_with_offsets, &offsets),
              StatusCode::kOk);
    EXPECT_EQ(norm_with_offsets, tc.expected_norm);
    EXPECT_EQ(norm_fast, norm_with_offsets);

    ASSERT_EQ(offsets.size(), norm_with_offsets.size() + 1);
    EXPECT_LE(offsets.back(), tc.input.size());
    for (size_t i = 0; i < norm_with_offsets.size(); ++i) {
      EXPECT_LE(offsets[i], offsets[i + 1]);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(UnigramAndBPE, SentencePieceLiteTest,
                         ::testing::Values(std::string_view("unigram"),
                                           std::string_view("bpe"),
                                           std::string_view("bpe_byte")));

TEST(SentencePieceModelConvertersTest, TreatNullByteAsUnused) {
  // Build a test ModelProto with byte_fallback = true and a piece containing
  // '\0'
  ::sentencepiece::ModelProto proto;
  auto* ts = proto.mutable_trainer_spec();
  ts->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  ts->set_byte_fallback(true);
  ts->set_unk_id(0);

  // 0: <unk>
  auto* sp0 = proto.add_pieces();
  sp0->set_piece("<unk>");
  sp0->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  sp0->set_score(0.0);

  // 1: <s> (control)
  auto* sp1 = proto.add_pieces();
  sp1->set_piece("<s>");
  sp1->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

  // 2: </s> (control)
  auto* sp2 = proto.add_pieces();
  sp2->set_piece("</s>");
  sp2->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);

  // 3: piece with null byte "\0"
  auto* sp3 = proto.add_pieces();
  sp3->set_piece("\0", 1);
  sp3->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  sp3->set_score(-1.0);

  // 4..259: 256 byte pieces <0x00> .. <0xFF>
  for (int i = 0; i < 256; ++i) {
    char buf[16];
    snprintf(buf, sizeof(buf), "<0x%02X>", i);
    auto* sp = proto.add_pieces();
    sp->set_piece(buf);
    sp->set_type(::sentencepiece::ModelProto::SentencePiece::BYTE);
    sp->set_score(-2.0);
  }

  // 1. Without treat_null_byte_as_unused, conversion must fail.
  ConverterOptions default_options;
  auto fail_res = ToFlatbuffer(proto, default_options);
  EXPECT_FALSE(fail_res.ok());

  // 2. With treat_null_byte_as_unused = true, conversion must succeed.
  ConverterOptions sanitize_options;
  sanitize_options.treat_null_byte_as_unused = true;
  auto ok_res = ToFlatbuffer(proto, sanitize_options);
  ASSERT_TRUE(ok_res.ok());

  // Verify processor can load and encode correctly.
  SentencePieceLiteProcessor processor(*ok_res);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // Encoding a string with '\0' should fall back to byte token for 0x00 (ID =
  // 4).
  std::string input(1, '\0');
  std::vector<int> ids;
  EXPECT_EQ(processor.EncodeNormalized(input, &ids), StatusCode::kOk);
  ASSERT_EQ(ids.size(), 1U);
  EXPECT_EQ(ids[0], 4);  // <0x00> is at index 4

  // 3. If byte_fallback is false, treat_null_byte_as_unused = true must fail.
  proto.mutable_trainer_spec()->set_byte_fallback(false);
  auto no_fb_res = ToFlatbuffer(proto, sanitize_options);
  EXPECT_FALSE(no_fb_res.ok());
}

TEST(SentencePieceLiteTest, ByteFallbackWithoutUnkId) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(-1);
  trainer_spec->set_byte_fallback(true);

  auto* p0 = proto.add_pieces();
  p0->set_piece("a");
  p0->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  p0->set_score(-1.0);

  // Add 256 byte pieces
  for (int i = 0; i < 256; ++i) {
    char buf[16];
    snprintf(buf, sizeof(buf), "<0x%02X>", i);
    auto* sp = proto.add_pieces();
    sp->set_piece(buf);
    sp->set_type(::sentencepiece::ModelProto::SentencePiece::BYTE);
    sp->set_score(-2.0);
  }

  // 1. With byte_fallback = true and unk_id = -1, loading must succeed.
  auto ok_res = ToFlatbuffer(proto);
  ASSERT_TRUE(ok_res.ok());
  SentencePieceLiteProcessor processor(*ok_res);
  EXPECT_EQ(processor.status(), StatusCode::kOk);
  EXPECT_EQ(processor.unk_id(), -1);
  EXPECT_EQ(processor.PieceToId("NON_EXISTING_PIECE"), -1);
  EXPECT_EQ(processor.IdToPiece(-1), "<unk>");

  // Unknown character 'b' (0x62) falls back to byte token (1 + 0x62 = 99).
  std::vector<int> ids;
  EXPECT_EQ(processor.EncodeNormalized("b", &ids), StatusCode::kOk);
  ASSERT_EQ(ids.size(), 1U);
  EXPECT_EQ(ids[0], 1 + 0x62);

  std::string decoded;
  EXPECT_EQ(processor.Decode(ids, &decoded), StatusCode::kOk);
  EXPECT_EQ(decoded, "b");

  // 2. Without byte fallback pieces and unk_id = -1, initialization must fail.
  ::sentencepiece::ModelProto no_fb_proto;
  auto* no_fb_spec = no_fb_proto.mutable_trainer_spec();
  no_fb_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  no_fb_spec->set_unk_id(-1);
  no_fb_spec->set_byte_fallback(false);
  auto* p_single = no_fb_proto.add_pieces();
  p_single->set_piece("a");
  p_single->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  p_single->set_score(-1.0);

  auto no_fb_res = ToFlatbuffer(no_fb_proto);
  ASSERT_TRUE(no_fb_res.ok());
  SentencePieceLiteProcessor bad_processor(*no_fb_res);
  EXPECT_NE(bad_processor.status(), StatusCode::kOk);
}

// Regression test: when a model carries a BYTE-typed piece without the full
// contiguous 0x00..0xFF block, `IsByte(id)` is true while `IdToByte(id)`
// returns -1. `Decode` must fall through to the normal piece branch instead of
// taking the byte branch with nothing to emit (which used to leave `pieces[i]`
// unset and make the back-patching loop compute `0 - 1`).
TEST(SentencePieceLiteTest, DecodeByteTypedPieceWithoutByteFallbackMapping) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);
  trainer_spec->set_byte_fallback(false);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  piece_unk->set_score(0.0f);

  auto* piece_a = proto.add_pieces();
  piece_a->set_piece("a");
  piece_a->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
  piece_a->set_score(-1.0f);

  // A single BYTE piece: not the full contiguous 0x00..0xFF block, so
  // byte_fallback_start_id_ remains -1 and IdToByte() will return -1.
  auto* piece_byte = proto.add_pieces();
  piece_byte->set_piece("<0x41>");
  piece_byte->set_type(::sentencepiece::ModelProto::SentencePiece::BYTE);
  piece_byte->set_score(-2.0f);

  auto status_or = ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  const int byte_id = processor.PieceToId("<0x41>");
  ASSERT_GE(byte_id, 0);
  ASSERT_EQ(processor.piece_type(byte_id), static_cast<int>(PieceType_BYTE));

  const std::vector<int> ids = {byte_id};
  std::string decoded;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.Decode(ids, &decoded, &pieces), StatusCode::kOk);
  ASSERT_EQ(pieces.size(), 1U);

  // The returned view must point inside `decoded` and never be a wild pointer.
  const auto base = reinterpret_cast<uintptr_t>(decoded.data());
  const auto piece_begin = reinterpret_cast<uintptr_t>(pieces[0].data());
  EXPECT_GE(piece_begin, base);
  EXPECT_LE(piece_begin + pieces[0].size(), base + decoded.size());
}

// Regression test: an unmapped BYTE piece sitting between two mapped byte
// pieces falls through to the normal piece branch, which flushes the preceding
// byte run and records a valid span before starting the next run.
TEST(SentencePieceLiteTest, DecodeUnmappedByteBetweenMappedBytes) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);
  trainer_spec->set_byte_fallback(true);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  piece_unk->set_score(0.0f);

  // Full contiguous byte block so that byte_fallback_start_id_ is valid.
  for (int i = 0; i < 256; ++i) {
    char hex[8];
    std::snprintf(hex, sizeof(hex), "<0x%02X>", i);
    auto* bp = proto.add_pieces();
    bp->set_piece(hex);
    bp->set_type(::sentencepiece::ModelProto::SentencePiece::BYTE);
    bp->set_score(-static_cast<float>(i + 1));
  }

  // An extra BYTE-typed piece outside the contiguous 0x00..0xFF block:
  // IsByte() is true but IdToByte() returns -1.
  auto* stray = proto.add_pieces();
  stray->set_piece("<stray_byte>");
  stray->set_type(::sentencepiece::ModelProto::SentencePiece::BYTE);
  stray->set_score(-1.0f);

  auto status_or = ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  const int stray_id = processor.PieceToId("<stray_byte>");
  const int byte_a = processor.PieceToId("<0x41>");
  const int byte_b = processor.PieceToId("<0x42>");
  ASSERT_GE(stray_id, 0);
  ASSERT_GE(byte_a, 0);
  ASSERT_GE(byte_b, 0);

  // mapped, unmapped, mapped: the trailing mapped byte is the one that used to
  // be left without an offset.
  const std::vector<int> ids = {byte_a, stray_id, byte_b};
  std::string decoded;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.Decode(ids, &decoded, &pieces), StatusCode::kOk);
  ASSERT_EQ(pieces.size(), 3U);

  const auto base = reinterpret_cast<uintptr_t>(decoded.data());
  for (size_t i = 0; i < pieces.size(); ++i) {
    const auto piece_begin = reinterpret_cast<uintptr_t>(pieces[i].data());
    EXPECT_GE(piece_begin, base) << "piece " << i;
    EXPECT_LE(piece_begin + pieces[i].size(), base + decoded.size())
        << "piece " << i;
  }
}

// Regression test: BPE merge-priority scores are converted with a narrowing
// float-to-int32 cast. Non-finite or out-of-range scores coming from an
// untrusted model proto must be rejected before reaching that cast.
TEST(SentencePieceModelConvertersTest, RejectInvalidBpeScores) {
  for (const float bad_score : {std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::max(),
                                -std::numeric_limits<float>::max()}) {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
    trainer_spec->set_unk_id(0);

    auto* piece_unk = proto.add_pieces();
    piece_unk->set_piece("<unk>");
    piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
    piece_unk->set_score(0.0f);

    auto* piece1 = proto.add_pieces();
    piece1->set_piece("ab");
    piece1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    piece1->set_score(bad_score);

    auto status_or = ToFlatbuffer(proto);
    EXPECT_FALSE(status_or.ok());
    EXPECT_EQ(status_or.status().code(), absl::StatusCode::kInvalidArgument);
  }
}

TEST(SentencePieceModelConvertersTest,
     WordAndCharModelConversionAndUnigramFallback) {
  for (const auto model_type : {::sentencepiece::TrainerSpec::WORD,
                                ::sentencepiece::TrainerSpec::CHAR}) {
    ::sentencepiece::ModelProto proto = MinimalUnigramProto();
    proto.mutable_trainer_spec()->set_model_type(model_type);
    auto* p1 = proto.add_pieces();
    p1->set_piece("▁a");
    p1->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    p1->set_score(-1.5f);
    auto* p2 = proto.add_pieces();
    p2->set_piece("b");
    p2->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    p2->set_score(-2.5f);

    // Rejected by default when allow_unsupported_model_type is false.
    auto status_or_default = ToFlatbuffer(proto);
    EXPECT_FALSE(status_or_default.ok());
    EXPECT_EQ(status_or_default.status().code(),
              absl::StatusCode::kInvalidArgument);

    // Allowed when allow_unsupported_model_type is true; model_type is
    // preserved in FlatBuffers and processor operates internally as UNIGRAM.
    ConverterOptions options;
    options.allow_unsupported_model_type = true;
    auto status_or_allowed = ToFlatbuffer(proto, options);
    ASSERT_TRUE(status_or_allowed.ok()) << status_or_allowed.status();

    const auto* fb_model = GetModelProto(status_or_allowed->data());
    ASSERT_NE(fb_model, nullptr);
    EXPECT_EQ(fb_model->model_type(),
              model_type == ::sentencepiece::TrainerSpec::WORD
                  ? ModelType_WORD
                  : ModelType_CHAR);

    SentencePieceLiteProcessor processor(*status_or_allowed);
    ASSERT_EQ(processor.status(), StatusCode::kOk);
    EXPECT_FLOAT_EQ(processor.GetScore(2), -1.5f);
    EXPECT_FLOAT_EQ(processor.GetScore(3), -2.5f);

    std::vector<int> ids;
    ASSERT_EQ(processor.EncodeNormalized("▁ab", &ids), StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{2, 3}));
  }
}

// Single-character BYTE, CONTROL, and UNUSED tokens in a BPE vocabulary must
// not be emitted as surface tokens by EncodeBPE's initial character split.
TEST(SentencePieceLiteTest, BpeInitialSingleCharFiltersInvisiblePieceTypes) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto* piece_unk = proto.add_pieces();
  piece_unk->set_piece("<unk>");
  piece_unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  piece_unk->set_score(0.0f);

  auto* piece_ctrl = proto.add_pieces();
  piece_ctrl->set_piece("a");
  piece_ctrl->set_type(::sentencepiece::ModelProto::SentencePiece::CONTROL);
  piece_ctrl->set_score(-1.0f);

  auto* piece_byte = proto.add_pieces();
  piece_byte->set_piece("b");
  piece_byte->set_type(::sentencepiece::ModelProto::SentencePiece::BYTE);
  piece_byte->set_score(-2.0f);

  auto* piece_unused = proto.add_pieces();
  piece_unused->set_piece("c");
  piece_unused->set_type(::sentencepiece::ModelProto::SentencePiece::UNUSED);
  piece_unused->set_score(-3.0f);

  auto status_or = ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::vector<int> ids;
  ASSERT_EQ(processor.EncodeNormalized("abc", &ids), StatusCode::kOk);
  EXPECT_EQ(ids, std::vector<int>({0}));
}

TEST_P(SentencePieceLiteTest, SkipNormalizationForUserDefinedPieces) {
  ::sentencepiece::ModelProto proto = proto_;
  // Fullwidth "＜ＵＳＥＲ＞" which nmt_nfkc would normally normalize to ASCII
  // "<USER>". When registered as a USER_DEFINED token, normalizer must skip it.
  constexpr std::string_view kUserDefinedFullwidth = "＜ＵＳＥＲ＞";
  auto* user_piece = proto.add_pieces();
  user_piece->set_piece(kUserDefinedFullwidth);
  user_piece->set_type(
      ::sentencepiece::ModelProto::SentencePiece::USER_DEFINED);
  user_piece->set_score(0.0f);
  const int user_piece_id = proto.pieces_size() - 1;

  auto fbs_bytes_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs_bytes_or.ok()) << fbs_bytes_or.status();
  SentencePieceLiteProcessor processor(*fbs_bytes_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // Input has fullwidth 'Ａ', fullwidth "＜ＵＳＥＲ＞", and fullwidth 'Ｂ'.
  // Fullwidth 'Ａ' and 'Ｂ' should be normalized to ASCII 'A' and 'B', while
  // fullwidth "＜ＵＳＥＲ＞" must remain unnormalized and match
  // `user_piece_id`.
  const std::string input = "Ａ＜ＵＳＥＲ＞Ｂ";
  std::string normalized;
  ASSERT_EQ(processor.Normalize(input, &normalized), StatusCode::kOk);
  EXPECT_EQ(normalized, "▁A＜ＵＳＥＲ＞B");

  std::vector<int> ids;
  ASSERT_EQ(processor.Encode(input, &ids), StatusCode::kOk);
  EXPECT_NE(std::find(ids.begin(), ids.end(), user_piece_id), ids.end());
}

TEST_P(SentencePieceLiteTest, SwapPrecompiledCharsmapEndianRoundTrip) {
  ASSERT_TRUE(proto_.has_normalizer_spec());
  const std::string original = proto_.normalizer_spec().precompiled_charsmap();
  if (original.size() <= sizeof(uint32_t)) {
    return;
  }

  // Convert from little-endian (LE) to big-endian (BE) and verify header/trie
  // words are byte-swapped while the trailing normalized string table is
  // intact.
  std::string buf = original;
  SwapPrecompiledCharsmapEndian(&buf, /*from_little_endian=*/true);
  EXPECT_NE(buf, original);

  const uint32_t orig_word0 =
      *reinterpret_cast<const uint32_t*>(original.data());
  const uint32_t swapped_word0 = *reinterpret_cast<const uint32_t*>(buf.data());
  EXPECT_EQ(swapped_word0, absl::byteswap(orig_word0));

  // Convert back from big-endian (BE) to little-endian (LE) and verify exact
  // round-trip identity.
  SwapPrecompiledCharsmapEndian(&buf, /*from_little_endian=*/false);
  EXPECT_EQ(buf, original);

  // Edge cases: nullptr or buffer smaller than uint32_t is a safe no-op.
  SwapPrecompiledCharsmapEndian<std::string>(nullptr);
  std::string tiny = "ab";
  SwapPrecompiledCharsmapEndian(&tiny);
  EXPECT_EQ(tiny, "ab");
}

TEST(SentencePieceLiteTest, DecodeWithAndWithoutNonLeadingSpaceSymbols) {
  auto add_normal_piece = [](::sentencepiece::ModelProto* proto,
                             std::string_view piece, float score) {
    auto* p = proto->add_pieces();
    p->set_piece(piece);
    p->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    p->set_score(score);
  };

  // 1. Model without non-leading spaces: every piece has at most a single
  // leading "▁" (\xe2\x96\x81), exercising the fast-append path in Decode.
  {
    ::sentencepiece::ModelProto proto = MinimalUnigramProto();
    add_normal_piece(&proto, "▁", -1.0f);
    add_normal_piece(&proto, "▁hello", -2.0f);
    add_normal_piece(&proto, "▁world", -3.0f);
    add_normal_piece(&proto, "!", -4.0f);

    auto status_or = ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::string decoded;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.Decode({3, 4, 5}, &decoded, &pieces), StatusCode::kOk);
    EXPECT_EQ(decoded, "hello world!");
    EXPECT_EQ(pieces, (std::vector<std::string_view>{"hello", " world", "!"}));
  }

  // 2. Model with consecutive leading spaces ("▁▁") only, decoded with "▁▁" at
  // BOS (is_bos_ws == true) and after BOS (is_bos_ws == false).
  {
    ::sentencepiece::ModelProto proto = MinimalUnigramProto();
    add_normal_piece(&proto, "▁▁", -1.0f);  // This is two spaces.
    add_normal_piece(&proto, "▁hello", -2.0f);
    add_normal_piece(&proto, "▁world", -3.0f);

    auto status_or = ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    // "▁▁" at BOS (is_bos_ws == true): the first "▁" is stripped as the BOS
    // dummy prefix and the second "▁" is converted to a leading space ' '.
    std::string decoded;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.Decode({2, 3, 4}, &decoded, &pieces), StatusCode::kOk);
    EXPECT_EQ(decoded, "  hello world");
    EXPECT_EQ(pieces, (std::vector<std::string_view>{" ", " hello", " world"}));

    // "▁▁" after BOS (is_bos_ws == false): both "▁" symbols are converted to
    // spaces.
    ASSERT_EQ(processor.Decode({3, 2, 4}, &decoded, &pieces), StatusCode::kOk);
    EXPECT_EQ(decoded, "hello   world");
    EXPECT_EQ(pieces, (std::vector<std::string_view>{"hello", "  ", " world"}));
  }

  // 3. Model with trailing ("foo▁") and internal ("a▁b", "▁bar▁baz") space
  // symbols.
  {
    ::sentencepiece::ModelProto proto = MinimalUnigramProto();
    add_normal_piece(&proto, "foo▁", -1.0f);
    add_normal_piece(&proto, "a▁b", -2.0f);
    add_normal_piece(&proto, "▁bar▁baz", -3.0f);

    auto status_or = ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::string decoded;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.Decode({4, 2, 3}, &decoded, &pieces), StatusCode::kOk);
    EXPECT_EQ(decoded, "bar bazfoo a b");
    EXPECT_EQ(pieces,
              (std::vector<std::string_view>{"bar baz", "foo ", "a b"}));

    ASSERT_EQ(processor.Decode({2, 4, 3}, &decoded, &pieces), StatusCode::kOk);
    EXPECT_EQ(decoded, "foo  bar baza b");
    EXPECT_EQ(pieces,
              (std::vector<std::string_view>{"foo ", " bar baz", "a b"}));

    // Mid-loop out-of-range ID must clear output and pieces rather than leaving
    // unadjusted integer offsets in pieces.
    EXPECT_EQ(processor.Decode({2, 999999}, &decoded, &pieces),
              StatusCode::kOutOfRange);
    EXPECT_TRUE(decoded.empty());
    EXPECT_TRUE(pieces.empty());
  }
}

// Regression test: an <unk> piece that emits an empty unk_surface must not
// clear the BOS whitespace state, so the dummy prefix of the following piece
// is still stripped (matching SentencePieceProcessor::Decode(pieces)).
//
// TODO(taku): Disabled. ToFlatbuffer() does not write an explicitly empty
// unk_surface, so the lite engine falls back to the default " \xE2\x81\x87 ".
// Enable this test once the conversion preserves the empty unk_surface.
TEST(SentencePieceLiteTest, DISABLED_DecodeLeadingUnkWithEmptySurface) {
  ::sentencepiece::ModelProto proto = MinimalUnigramProto();
  proto.mutable_trainer_spec()->set_unk_surface("");
  for (const char* piece : {"▁hello", "▁world"}) {
    auto* p = proto.add_pieces();
    p->set_piece(piece);
    p->set_type(::sentencepiece::ModelProto::SentencePiece::NORMAL);
    p->set_score(-1.0f);
  }

  auto status_or = ToFlatbuffer(proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);
  const int unk = processor.unk_id();
  const int hello = processor.PieceToId("▁hello");
  const int world = processor.PieceToId("▁world");

  std::string decoded;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.Decode({unk, hello, world}, &decoded, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(decoded, "hello world");
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"", "hello", " world"}));

  // Consecutive empty unks at BOS behave the same.
  ASSERT_EQ(processor.Decode({unk, unk, hello}, &decoded, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(decoded, "hello");

  // An empty unk after a visible piece keeps the following space.
  ASSERT_EQ(processor.Decode({hello, unk, world}, &decoded, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(decoded, "hello world");
}

TEST(SentencePieceLiteTest, BpeEncodeWithUnused) {
  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto add_piece = [&model_proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = model_proto.add_pieces();
    p->set_piece(piece);
    p->set_score(score);
    p->set_type(type);
  };

  add_piece("<unk>", 0.0f,
            ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);  // 0
  add_piece("<s>", 0.0f,
            ::sentencepiece::ModelProto::SentencePiece::CONTROL);  // 1
  add_piece("</s>", 0.0f,
            ::sentencepiece::ModelProto::SentencePiece::CONTROL);  // 2
  add_piece("abcd", 10.0f);                                        // 3
  add_piece("abc", 5.0f);                                          // 4
  add_piece("ab", 2.0f);                                           // 5
  add_piece("cd", 1.0f);                                           // 6
  add_piece("a", 0.0f);                                            // 7
  add_piece("b", 0.0f);                                            // 8
  add_piece("c", 0.0f);                                            // 9
  add_piece("d", 0.0f);                                            // 10

  // 1. No unused pieces: merges all the way to "abcd".
  {
    auto status_or = ToFlatbuffer(model_proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.EncodeNormalized("abcd", &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{3}));
    EXPECT_EQ(pieces, (std::vector<std::string_view>{"abcd"}));
  }

  // 2. Top-level "abcd" is UNUSED: resegments to ["abc", "d"].
  {
    model_proto.mutable_pieces(3)->set_type(
        ::sentencepiece::ModelProto::SentencePiece::UNUSED);
    auto status_or = ToFlatbuffer(model_proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.EncodeNormalized("abcd", &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{4, 10}));
    EXPECT_EQ(pieces, (std::vector<std::string_view>{"abc", "d"}));
  }

  // 3. Both "abcd" and child "ab" are UNUSED, while parent "abc" is NORMAL:
  // "ab" still merges as an intermediate transition state to form "abc".
  {
    model_proto.mutable_pieces(3)->set_type(
        ::sentencepiece::ModelProto::SentencePiece::UNUSED);
    model_proto.mutable_pieces(5)->set_type(
        ::sentencepiece::ModelProto::SentencePiece::UNUSED);
    auto status_or = ToFlatbuffer(model_proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.EncodeNormalized("abcd", &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{4, 10}));
    EXPECT_EQ(pieces, (std::vector<std::string_view>{"abc", "d"}));
  }

  // 4. "abcd" and "abc" are UNUSED, while "ab" and "cd" are NORMAL:
  // Segmentation: a|b|c|d => ab|c|d => abc|d => abcd (blocking "cd").
  // Resegmentation: abcd => abc|d => ab|c|d.
  {
    model_proto.mutable_pieces(3)->set_type(
        ::sentencepiece::ModelProto::SentencePiece::UNUSED);
    model_proto.mutable_pieces(4)->set_type(
        ::sentencepiece::ModelProto::SentencePiece::UNUSED);
    model_proto.mutable_pieces(5)->set_type(
        ::sentencepiece::ModelProto::SentencePiece::NORMAL);
    auto status_or = ToFlatbuffer(model_proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.EncodeNormalized("abcd", &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{5, 9, 10}));
    EXPECT_EQ(pieces, (std::vector<std::string_view>{"ab", "c", "d"}));
  }
}

TEST(SentencePieceLiteTest, BpeEncodeWithDeepUnusedMergeChain) {
  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto add_piece = [&model_proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = model_proto.add_pieces();
    p->set_piece(piece);
    p->set_score(score);
    p->set_type(type);
  };

  add_piece("<unk>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  add_piece("<s>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::CONTROL);
  add_piece("</s>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::CONTROL);

  constexpr int kDepth = 101;  // Exceeds kMaxBpeResegmentDepth (100).
  std::vector<std::string> chars;
  for (int i = 0; i <= kDepth + 1; ++i) {
    // U+1000 + i in UTF-8 (3 bytes: 0xE1, 0x80 | ((i >> 6) & 0x3F), 0x80 | (i &
    // 0x3F)).
    std::string c = {static_cast<char>(0xE1),
                     static_cast<char>(0x80 | ((i >> 6) & 0x3F)),
                     static_cast<char>(0x80 | (i & 0x3F))};
    chars.push_back(c);
    add_piece(c, 0.0f);
  }

  std::string current_merge = chars[0] + chars[1];
  add_piece(current_merge, -1.0f,
            ::sentencepiece::ModelProto::SentencePiece::UNUSED);
  for (int i = 1; i <= kDepth; ++i) {
    current_merge += chars[i + 1];
    add_piece(current_merge, -static_cast<float>(i + 1),
              ::sentencepiece::ModelProto::SentencePiece::UNUSED);
  }

  auto status_or = ToFlatbuffer(model_proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::string input;
  for (const auto& c : chars) {
    input += c;
  }

  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.EncodeNormalized(input, &ids, &pieces), StatusCode::kOk);
  ASSERT_EQ(pieces.size(), static_cast<size_t>(kDepth + 1));
  ASSERT_EQ(ids.size(), pieces.size());
  // At depth > kMaxBpeResegmentDepth, the un-resegmented UNUSED piece maps to
  // unk rather than emitting an invisible UNUSED token ID.
  EXPECT_EQ(ids[0], processor.unk_id());
  EXPECT_EQ(pieces[0], chars[0] + chars[1]);
  for (int i = 1; i <= kDepth; ++i) {
    EXPECT_EQ(ids[i], processor.PieceToId(chars[i + 1]));
    EXPECT_EQ(pieces[i], chars[i + 1]);
  }
}

TEST(SentencePieceLiteTest, BpeUnusedRepeatedOccurrencePiecesStayInBounds) {
  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);
  auto add_piece = [&model_proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type) {
    auto* p = model_proto.add_pieces();
    p->set_piece(piece);
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  // "x", "y", "z" are not in the vocabulary as single characters (=> unk).
  add_piece("xy", 1.0f, ::sentencepiece::ModelProto::SentencePiece::UNUSED);

  // 1. Consecutive unk pieces merged by EmitPiece must stay contiguous and in
  // bounds when the same UNUSED piece appears multiple times.
  {
    auto status_or = ToFlatbuffer(model_proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    const std::string input = "xyzxy";
    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.EncodeNormalizedChunk(input, &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{0}));
    ASSERT_EQ(pieces.size(), 1U);
    // Check pointers before comparing contents to avoid OOB reads.
    EXPECT_EQ(pieces[0].data(), input.data());
    ASSERT_LE(pieces[0].data() + pieces[0].size(), input.data() + input.size());
    EXPECT_EQ(pieces[0], "xyzxy");

    // 8+ ASCII letters also exercise EncodeNormalized via SWAR pretokenization.
    const std::string swar_input = "xyzxyzxy";
    ASSERT_EQ(processor.EncodeNormalized(swar_input, &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{0}));
    ASSERT_EQ(pieces.size(), 1U);
    EXPECT_EQ(pieces[0].data(), swar_input.data());
    ASSERT_LE(pieces[0].data() + pieces[0].size(),
              swar_input.data() + swar_input.size());
    EXPECT_EQ(pieces[0], "xyzxyzxy");
  }

  // 2. When resegmented children are known NORMAL tokens, each emitted view
  // must point to its own occurrence in the input rather than aliasing the last
  // queued occurrence.
  {
    add_piece("x", 0.0f, ::sentencepiece::ModelProto::SentencePiece::NORMAL);
    add_piece("y", 0.0f, ::sentencepiece::ModelProto::SentencePiece::NORMAL);
    add_piece("z", 0.0f, ::sentencepiece::ModelProto::SentencePiece::NORMAL);

    auto status_or = ToFlatbuffer(model_proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    const std::string input = "xyzxy";
    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.EncodeNormalizedChunk(input, &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, (std::vector<int>{2, 3, 4, 2, 3}));
    ASSERT_EQ(pieces.size(), input.size());
    for (size_t i = 0; i < input.size(); ++i) {
      EXPECT_EQ(pieces[i].data(), input.data() + i) << "at index " << i;
      EXPECT_EQ(pieces[i].size(), 1U) << "at index " << i;
    }
  }
}

TEST(SentencePieceLiteTest, SampleNormalizedZeroAlphaSkipsSampler) {
  for (const auto model_type : {::sentencepiece::TrainerSpec::UNIGRAM,
                                ::sentencepiece::TrainerSpec::BPE}) {
    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(model_type);
    trainer_spec->set_unk_id(0);

    auto add_piece =
        [&proto](std::string_view piece, float score,
                 ::sentencepiece::ModelProto::SentencePiece::Type type =
                     ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
          auto* p = proto.add_pieces();
          p->set_piece(piece.data(), piece.size());
          p->set_score(score);
          p->set_type(type);
        };
    add_piece("<unk>", 0.0f,
              ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
    add_piece("a", -1.0f);
    add_piece("b", -1.0f);
    add_piece("ab", -0.5f);
    if (model_type == ::sentencepiece::TrainerSpec::BPE) {
      proto.mutable_pieces(3)->set_score(0.0f);
    }

    auto status_or = ToFlatbuffer(proto);
    ASSERT_TRUE(status_or.ok()) << status_or.status();
    SentencePieceLiteProcessor processor(*status_or);
    ASSERT_EQ(processor.status(), StatusCode::kOk);

    std::vector<int> det_ids;
    ASSERT_EQ(processor.EncodeNormalized("ab", &det_ids), StatusCode::kOk);

    int calls = 0;
    std::vector<int> sampled_ids;
    ASSERT_EQ(processor.SampleNormalized(
                  "ab", 0.0f,
                  [&calls]() {
                    ++calls;
                    return std::numeric_limits<float>::quiet_NaN();
                  },
                  &sampled_ids),
              StatusCode::kOk);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(sampled_ids, det_ids);
  }
}

struct UnigramPieceSpec {
  std::string_view piece;
  float score = 0.0f;
  ::sentencepiece::ModelProto::SentencePiece::Type type =
      ::sentencepiece::ModelProto::SentencePiece::NORMAL;
};

SentencePieceLiteProcessor MakeUnigramProcessor(
    const std::vector<UnigramPieceSpec>& pieces, int unk_id = 0,
    bool byte_fallback = false, bool skip_char_bigrams = false) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(unk_id);
  trainer_spec->set_byte_fallback(byte_fallback);
  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(false);

  using SP = ::sentencepiece::ModelProto::SentencePiece;
  auto add = [&](std::string_view piece, float score, SP::Type type) {
    auto* p = proto.add_pieces();
    p->set_piece(piece.data(), piece.size());
    p->set_score(score);
    p->set_type(type);
  };
  if (unk_id >= 0) add("<unk>", 0.0f, SP::UNKNOWN);
  for (const auto& s : pieces) add(s.piece, s.score, s.type);
  if (byte_fallback) {
    for (int i = 0; i < 256; ++i) {
      char buf[16];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
      add(buf, 0.0f, SP::BYTE);
    }
  }

  ConverterOptions options;
  options.skip_char_bigrams = skip_char_bigrams;
  auto fb_or = ToFlatbuffer(proto, options);
  if (!fb_or.ok()) {
    ADD_FAILURE() << fb_or.status();
    return SentencePieceLiteProcessor(std::string_view());
  }
  return SentencePieceLiteProcessor(
      std::make_shared<std::string>(std::move(*fb_or)));
}

auto MakeDeterministicSampler(uint64_t* state) {
  return [state]() -> float {
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>(*state >> 40) * (1.0f / 16777216.0f);
  };
}

std::string JoinPieces(const std::vector<std::string_view>& pieces) {
  std::string joined;
  for (std::string_view p : pieces) joined.append(p.data(), p.size());
  return joined;
}

TEST(SentencePieceLiteTest, UnigramSampleNormalizedMatchesExactDistribution) {
  SentencePieceLiteProcessor processor = MakeUnigramProcessor({
      {"abc", -1.0f},  // 1
      {"ab", -2.0f},   // 2
      {"bc", -2.0f},   // 3
      {"a", -2.0f},    // 4
      {"b", -2.0f},    // 5
      {"c", -2.0f},    // 6
  });
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // All 4 segmentations of "abc" and their exact Unigram log-scores.
  const std::vector<std::pair<std::vector<int>, double>> paths = {
      {{1}, -1.0},
      {{2, 6}, -4.0},
      {{4, 3}, -4.0},
      {{4, 5, 6}, -6.0},
  };

  constexpr int kTrials = 20000;
  for (const float alpha : {0.1f, 0.5f, 1.0f}) {
    SCOPED_TRACE(::testing::Message() << "alpha=" << alpha);
    uint64_t state = 0x123456789ABCDEFULL;
    auto sampler = MakeDeterministicSampler(&state);

    std::map<std::vector<int>, int> counts;
    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    for (int t = 0; t < kTrials; ++t) {
      ASSERT_EQ(
          processor.SampleNormalized("abc", alpha, sampler, &ids, &pieces),
          StatusCode::kOk);
      ASSERT_EQ(JoinPieces(pieces), "abc");
      ++counts[ids];
    }

    double z = 0.0;
    for (const auto& [_, score] : paths) {
      z += std::exp(static_cast<double>(alpha) * score);
    }
    EXPECT_EQ(counts.size(), paths.size());
    for (const auto& [path_ids, score] : paths) {
      const double expected_prob =
          std::exp(static_cast<double>(alpha) * score) / z;
      const double actual_prob =
          static_cast<double>(counts[path_ids]) / static_cast<double>(kTrials);
      EXPECT_NEAR(actual_prob, expected_prob, 0.015)
          << "path=" << ::testing::PrintToString(path_ids);
    }
  }
}

TEST(SentencePieceLiteTest, UnigramSampleNormalizedUtf8AndChunkingParity) {
  const std::vector<UnigramPieceSpec> vocab = {
      {"\xE2\x96\x81"
       "ABC",
       -1.0f},
      {"\xE2\x96\x81"
       "AB",
       -2.0f},
      {"C", -2.0f},
      {"吾輩", -1.5f},
      {"吾", -2.5f},
      {"輩", -2.5f},
  };
  SentencePieceLiteProcessor chunked =
      MakeUnigramProcessor(vocab, /*unk_id=*/0, /*byte_fallback=*/false,
                           /*skip_char_bigrams=*/false);
  SentencePieceLiteProcessor unchunked =
      MakeUnigramProcessor(vocab, /*unk_id=*/0, /*byte_fallback=*/false,
                           /*skip_char_bigrams=*/true);
  ASSERT_EQ(chunked.status(), StatusCode::kOk);
  ASSERT_EQ(unchunked.status(), StatusCode::kOk);

  // Includes multi-byte UTF-8 ("▁", Japanese), safe boundaries, and
  // consecutive unknown characters ("XY") that must merge identically.
  const std::string input =
      "\xE2\x96\x81"
      "ABC!XY!吾輩!\xE2\x96\x81"
      "ABC";
  for (const float alpha : {0.1f, 0.5f, 1.0f}) {
    SCOPED_TRACE(::testing::Message() << "alpha=" << alpha);
    uint64_t state_a = 0xCAFEBABE12345678ULL;
    uint64_t state_b = 0xCAFEBABE12345678ULL;
    for (int trial = 0; trial < 50; ++trial) {
      std::vector<int> ids_a, ids_b;
      std::vector<std::string_view> pieces_a, pieces_b;
      ASSERT_EQ(chunked.SampleNormalized(input, alpha,
                                         MakeDeterministicSampler(&state_a),
                                         &ids_a, &pieces_a),
                StatusCode::kOk);
      ASSERT_EQ(unchunked.SampleNormalized(input, alpha,
                                           MakeDeterministicSampler(&state_b),
                                           &ids_b, &pieces_b),
                StatusCode::kOk);
      EXPECT_EQ(ids_a, ids_b);
      EXPECT_EQ(pieces_a, pieces_b);
      EXPECT_EQ(JoinPieces(pieces_a), input);
    }
  }
}

TEST(SentencePieceLiteTest,
     UnigramSampleNormalizedHandlesExtremeAlphaAndBoundarySampler) {
  SentencePieceLiteProcessor processor =
      MakeUnigramProcessor({{"ab", -1.0f}, {"a", -3.0f}, {"b", -3.0f}},
                           /*unk_id=*/-1, /*byte_fallback=*/true);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // Includes an unknown multi-byte character ("猫") to exercise unk_id == -1
  // with byte fallback.
  const std::string input = "ab猫ab";
  std::vector<int> det_ids;
  std::vector<std::string_view> det_pieces;
  ASSERT_EQ(processor.EncodeNormalized(input, &det_ids, &det_pieces),
            StatusCode::kOk);

  // Very large finite alpha must sharpen to deterministic Viterbi without
  // overflow or crash.
  for (const float alpha : {1e6f, 1e38f, FLT_MAX}) {
    SCOPED_TRACE(::testing::Message() << "large alpha=" << alpha);
    std::vector<int> ids;
    std::vector<std::string_view> pieces;
    ASSERT_EQ(processor.SampleNormalized(
                  input, alpha, []() -> float { return 0.5f; }, &ids, &pieces),
              StatusCode::kOk);
    EXPECT_EQ(ids, det_ids);
    EXPECT_EQ(pieces, det_pieces);
  }

  // Tiny positive alpha and adversarial sampler outputs must always return a
  // valid segmentation covering `input`.
  const std::vector<float> sampler_values = {
      0.0f,
      1.0f,
      -1.0f,
      2.0f,
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity()};
  for (const float alpha : {FLT_MIN, 1e-6f, 0.5f, 1e30f}) {
    for (const float v : sampler_values) {
      SCOPED_TRACE(::testing::Message() << "alpha=" << alpha << " u=" << v);
      std::vector<int> ids;
      std::vector<std::string_view> pieces;
      ASSERT_EQ(processor.SampleNormalized(
                    input, alpha, [v]() -> float { return v; }, &ids, &pieces),
                StatusCode::kOk);
      ASSERT_EQ(ids.size(), pieces.size());
      EXPECT_EQ(JoinPieces(pieces), input);
    }
  }
}

TEST(SentencePieceLiteTest,
     UnigramSampleNormalizedPreservesUserDefinedSymbols) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  std::vector<UnigramPieceSpec> vocab = {
      {"<sep>", 0.0f, SP::USER_DEFINED},
      {"York", 0.0f, SP::USER_DEFINED},
      {"foo", 0.0f, SP::USER_DEFINED},
      {"foobar", 0.0f, SP::USER_DEFINED},
  };
  for (std::string_view s :
       {"<", "s", "e", "p", ">", "Yo", "rk", "Y", "o", "r", "k", "f", "b", "a",
        "c", "ab", "bc", "abc", "bar"}) {
    vocab.push_back({s, -1.5f});
  }

  SentencePieceLiteProcessor chunked =
      MakeUnigramProcessor(vocab, /*unk_id=*/0, /*byte_fallback=*/false,
                           /*skip_char_bigrams=*/false);
  SentencePieceLiteProcessor unchunked =
      MakeUnigramProcessor(vocab, /*unk_id=*/0, /*byte_fallback=*/false,
                           /*skip_char_bigrams=*/true);
  ASSERT_EQ(chunked.status(), StatusCode::kOk);
  ASSERT_EQ(unchunked.status(), StatusCode::kOk);

  const int sep_id = chunked.PieceToId("<sep>");
  const int york_id = chunked.PieceToId("York");
  const int foobar_id = chunked.PieceToId("foobar");

  auto extract_ud_ids = [&chunked](const std::vector<int>& ids) {
    std::vector<int> uds;
    for (int id : ids) {
      if (chunked.piece_type(id) == static_cast<int>(PieceType_USER_DEFINED)) {
        uds.push_back(id);
      }
    }
    return uds;
  };

  // 1. Multiple USER_DEFINED symbols surrounded by sampleable text.
  {
    const std::string input = "abc<sep>abcYorkabc";
    std::map<std::vector<int>, int> distinct_samples;
    for (const float alpha : {0.01f, 0.1f}) {
      SCOPED_TRACE(::testing::Message() << "alpha=" << alpha);
      uint64_t state_a = 0x1122334455667788ULL;
      uint64_t state_b = 0x1122334455667788ULL;
      for (int t = 0; t < 200; ++t) {
        std::vector<int> ids_a, ids_b;
        std::vector<std::string_view> pieces_a, pieces_b;
        ASSERT_EQ(chunked.SampleNormalized(input, alpha,
                                           MakeDeterministicSampler(&state_a),
                                           &ids_a, &pieces_a),
                  StatusCode::kOk);
        ASSERT_EQ(unchunked.SampleNormalized(input, alpha,
                                             MakeDeterministicSampler(&state_b),
                                             &ids_b, &pieces_b),
                  StatusCode::kOk);
        EXPECT_EQ(ids_a, ids_b);
        EXPECT_EQ(pieces_a, pieces_b);
        EXPECT_EQ(extract_ud_ids(ids_a), (std::vector<int>{sep_id, york_id}));
        EXPECT_EQ(JoinPieces(pieces_a), input);
        ++distinct_samples[ids_a];
      }
    }
    EXPECT_GT(distinct_samples.size(), 1U);
  }

  // 2. Adjacent USER_DEFINED symbols (empty intervening spans), with and
  // without `pieces`.
  {
    const std::string input = "<sep><sep>York";
    uint64_t state = 0xABCDEF0123456789ULL;
    for (int t = 0; t < 50; ++t) {
      std::vector<int> ids;
      std::vector<std::string_view> pieces;
      ASSERT_EQ(
          chunked.SampleNormalized(
              input, 0.05f, MakeDeterministicSampler(&state), &ids, &pieces),
          StatusCode::kOk);
      EXPECT_EQ(ids, (std::vector<int>{sep_id, sep_id, york_id}));
      EXPECT_EQ(pieces,
                (std::vector<std::string_view>{"<sep>", "<sep>", "York"}));
    }
    std::vector<int> ids_only;
    ASSERT_EQ(
        chunked.SampleNormalized(input, 0.05f, MakeDeterministicSampler(&state),
                                 &ids_only, nullptr),
        StatusCode::kOk);
    EXPECT_EQ(ids_only, (std::vector<int>{sep_id, sep_id, york_id}));
  }

  // 3. Prefix-overlapping USER_DEFINED symbols ("foo" vs "foobar"): longest
  // prefix match ("foobar") is preserved while surrounding text is sampled.
  {
    const std::string input = "abcfoobarabc";
    uint64_t state = 0x55AA55AA55AA55AAULL;
    std::map<std::vector<int>, int> distinct_samples;
    for (int t = 0; t < 200; ++t) {
      std::vector<int> ids;
      std::vector<std::string_view> pieces;
      ASSERT_EQ(
          chunked.SampleNormalized(
              input, 0.1f, MakeDeterministicSampler(&state), &ids, &pieces),
          StatusCode::kOk);
      EXPECT_EQ(extract_ud_ids(ids), (std::vector<int>{foobar_id}));
      EXPECT_EQ(JoinPieces(pieces), input);
      ++distinct_samples[ids];
    }
    EXPECT_GT(distinct_samples.size(), 1U);
  }
}

TEST(SentencePieceLiteTest,
     PretokenizeAtSafeBoundariesPreservesBoundaryBeforeAsciiLetters) {
  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto add_piece = [&model_proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = model_proto.add_pieces();
    p->set_piece(piece.data(), piece.size());
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  add_piece(".", 0.0f);
  add_piece("a", 0.0f);
  add_piece("abcdefghi", -1.0f);

  auto status_or = ToFlatbuffer(model_proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::vector<std::string_view> chunks7;
  ASSERT_EQ(processor.PretokenizeAtSafeBoundaries(".abcdefg", &chunks7),
            StatusCode::kOk);
  EXPECT_EQ(chunks7, (std::vector<std::string_view>{".", "abcdefg"}));

  std::vector<std::string_view> chunks8;
  ASSERT_EQ(processor.PretokenizeAtSafeBoundaries(".abcdefgh", &chunks8),
            StatusCode::kOk);
  EXPECT_EQ(chunks8, (std::vector<std::string_view>{".", "abcdefgh"}));

  std::vector<std::string_view> chunks9;
  ASSERT_EQ(processor.PretokenizeAtSafeBoundaries(".abcdefghi", &chunks9),
            StatusCode::kOk);
  EXPECT_EQ(chunks9, (std::vector<std::string_view>{".", "abcdefghi"}));

  std::vector<std::string_view> chunks_short_word;
  ASSERT_EQ(
      processor.PretokenizeAtSafeBoundaries(".a........", &chunks_short_word),
      StatusCode::kOk);
  EXPECT_EQ(chunks_short_word,
            (std::vector<std::string_view>{".", "a", ".", ".", ".", ".", ".",
                                           ".", ".", "."}));
}

TEST(SentencePieceLiteTest, PretokenizeAtSafeBoundariesMultibyteBigrams) {
  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);
  auto* unk = model_proto.add_pieces();
  unk->set_piece("<unk>");
  unk->set_type(::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  for (const std::string_view piece : {"日本語", "éa"}) {
    model_proto.add_pieces()->set_piece(piece);
  }

  auto status_or = ToFlatbuffer(model_proto);
  ASSERT_TRUE(status_or.ok()) << status_or.status();
  SentencePieceLiteProcessor processor(*status_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  const std::vector<std::vector<std::string_view>> cases = {
      {"日本語"},
      {"日", "日本", "本語"},
      {"日本語", "語", "日本", "a"},
      {"é", "è", "éa", "é"},
      // Truncated UTF-8.
      {"日本", "\xE8\xAA"},
      {"\xC3"},
  };
  for (const auto& expected : cases) {
    std::string input;
    for (const std::string_view chunk : expected) input += chunk;
    SCOPED_TRACE(input);
    std::vector<std::string_view> chunks;
    ASSERT_EQ(processor.PretokenizeAtSafeBoundaries(input, &chunks),
              StatusCode::kOk);
    EXPECT_EQ(chunks, expected);
  }
}

::sentencepiece::ModelProto BuildMaxMatchProto(
    const std::vector<std::pair<
        std::string_view, ::sentencepiece::ModelProto::SentencePiece::Type>>&
        pieces,
    ::sentencepiece::TrainerSpec::ModelType model_type =
        ::sentencepiece::TrainerSpec::UNIGRAM,
    bool byte_fallback = false) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(model_type);
  trainer_spec->set_unk_id(0);
  trainer_spec->set_byte_fallback(byte_fallback);

  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(false);

  using SP = ::sentencepiece::ModelProto::SentencePiece;
  auto add = [&](std::string_view piece, SP::Type type) {
    auto* sp = proto.add_pieces();
    sp->set_piece(piece.data(), piece.size());
    sp->set_type(type);
  };
  add("<unk>", SP::UNKNOWN);
  add("<s>", SP::CONTROL);
  add("</s>", SP::CONTROL);
  for (const auto& [piece, type] : pieces) add(piece, type);
  if (byte_fallback) {
    for (int i = 0; i < 256; ++i) {
      char buf[16];
      std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
      add(buf, SP::BYTE);
    }
  }
  return proto;
}

SentencePieceLiteProcessor MakeMaxMatchProcessor(
    const ::sentencepiece::ModelProto& proto) {
  ConverterOptions options;
  options.temporary_enable_maxmatch = true;
  auto fb_or = ToFlatbuffer(proto, options);
  if (!fb_or.ok()) {
    ADD_FAILURE() << fb_or.status();
    return SentencePieceLiteProcessor(std::string_view());
  }
  return SentencePieceLiteProcessor(
      std::make_shared<std::string>(std::move(*fb_or)));
}

TEST(SentencePieceLiteMaxMatchTest, BasicMaxMatchTest) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  const auto proto = BuildMaxMatchProto({{"a", SP::NORMAL},
                                         {"b", SP::NORMAL},
                                         {"c", SP::NORMAL},
                                         {"ab", SP::NORMAL},
                                         {"bc", SP::NORMAL}});

  // Without temporary_enable_maxmatch = true, it converts as UNIGRAM.
  {
    auto fb_or = ToFlatbuffer(proto);
    ASSERT_TRUE(fb_or.ok()) << fb_or.status();
    EXPECT_EQ(GetModelProto(fb_or->data())->model_type(), ModelType_UNIGRAM);
    EXPECT_EQ(SentencePieceLiteProcessor(*fb_or).status(), StatusCode::kOk);
  }

  SentencePieceLiteProcessor processor = MakeMaxMatchProcessor(proto);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // "abc": longest prefix at 0 is "ab" (6), followed by "c" (5).
  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.Encode("abc", &ids), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{6, 5}));

  ASSERT_EQ(processor.EncodeNormalized("abc", &ids, &pieces), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{6, 5}));
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"ab", "c"}));
}

TEST(SentencePieceLiteMaxMatchTest,
     ConvertBpeModelWithTemporaryEnableMaxMatchTest) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  const auto proto = BuildMaxMatchProto(
      {{"a", SP::NORMAL}, {"b", SP::NORMAL}, {"ab", SP::NORMAL}},
      ::sentencepiece::TrainerSpec::BPE);

  ConverterOptions options;
  options.temporary_enable_maxmatch = true;
  auto fb_or = ToFlatbuffer(proto, options);
  ASSERT_TRUE(fb_or.ok()) << fb_or.status();
  EXPECT_EQ(GetModelProto(fb_or->data())->model_type(), ModelType_MAXMATCH);

  SentencePieceLiteProcessor processor(*fb_or);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::vector<int> ids;
  ASSERT_EQ(processor.Encode("ab", &ids), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{5}));
}

TEST(SentencePieceLiteMaxMatchTest, DropoutTest) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  SentencePieceLiteProcessor processor =
      MakeMaxMatchProcessor(BuildMaxMatchProto(
          {{"a", SP::NORMAL}, {"b", SP::NORMAL}, {"ab", SP::NORMAL}}));
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  auto sampler_05 = []() -> float { return 0.5f; };

  // alpha = 0.0: deterministic longest match.
  ASSERT_EQ(processor.SampleNormalized("ab", 0.0f, sampler_05, &ids, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{5}));
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"ab"}));

  // alpha = 1.0: 100% dropout falls back to "a" (3) and "b" (4).
  ASSERT_EQ(processor.SampleNormalized("ab", 1.0f, sampler_05, &ids, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 4}));
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"a", "b"}));

  // Controlled threshold: 0.1 < 0.2 drops "ab"; 0.9 >= 0.2 keeps "ab".
  ASSERT_EQ(processor.SampleNormalized(
                "ab", 0.2f, []() -> float { return 0.1f; }, &ids),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 4}));

  ASSERT_EQ(processor.SampleNormalized(
                "ab", 0.2f, []() -> float { return 0.9f; }, &ids),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{5}));
}

TEST(SentencePieceLiteMaxMatchTest, UserDefinedSymbolsTest) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  SentencePieceLiteProcessor processor =
      MakeMaxMatchProcessor(BuildMaxMatchProto({{"[UD]", SP::USER_DEFINED},
                                                {"a", SP::NORMAL},
                                                {"b", SP::NORMAL},
                                                {"[UD]a", SP::NORMAL},
                                                {"bc", SP::USER_DEFINED},
                                                {"abc", SP::NORMAL}}));
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // "[UD]a" -> "[UD]" (3), "a" (4) despite "[UD]a" (6) being in vocab.
  // "abc"  -> "a" (4), "bc" (7) despite "abc" (8) being in vocab.
  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.Encode("[UD]a", &ids), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 4}));
  ASSERT_EQ(processor.EncodeNormalized("[UD]a", &ids, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 4}));
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"[UD]", "a"}));

  ASSERT_EQ(processor.Encode("abc", &ids), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{4, 7}));
  ASSERT_EQ(processor.EncodeNormalized("abc", &ids, &pieces), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{4, 7}));
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"a", "bc"}));

  // 100% dropout must still preserve user-defined symbols intact.
  auto drop_all = []() -> float { return 0.0f; };
  ASSERT_EQ(processor.SampleNormalized("[UD]a", 1.0f, drop_all, &ids),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 4}));
  ASSERT_EQ(processor.SampleNormalized("abc", 1.0f, drop_all, &ids),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{4, 7}));
}

TEST(SentencePieceLiteMaxMatchTest, MultipleUserDefinedSymbolsTest) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  SentencePieceLiteProcessor processor =
      MakeMaxMatchProcessor(BuildMaxMatchProto({{"[UD1]", SP::USER_DEFINED},
                                                {"[UD2]", SP::USER_DEFINED},
                                                {"a", SP::NORMAL},
                                                {"[UD1]a[UD2]", SP::NORMAL}}));
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.EncodeNormalized("[UD1]a[UD2]", &ids, &pieces),
            StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 5, 4}));
  EXPECT_EQ(pieces, (std::vector<std::string_view>{"[UD1]", "a", "[UD2]"}));
}

TEST(SentencePieceLiteMaxMatchTest, ByteFallbackTest) {
  using SP = ::sentencepiece::ModelProto::SentencePiece;
  SentencePieceLiteProcessor processor = MakeMaxMatchProcessor(
      BuildMaxMatchProto({{"a", SP::NORMAL}, {"b", SP::NORMAL}},
                         ::sentencepiece::TrainerSpec::UNIGRAM,
                         /*byte_fallback=*/true));
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  // 'X' (0x58) falls back to byte piece ID 5 + 0x58.
  std::vector<int> ids;
  std::vector<std::string_view> pieces;
  ASSERT_EQ(processor.EncodeNormalized("aXb", &ids, &pieces), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{3, 5 + 0x58, 4}));
}

TEST(SentencePieceLiteTest,
     CreateProcessorFromModelProtoUsesDefaultNormalizerSpecWhenUnset) {
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);

  auto add_piece = [&proto](
                       std::string_view piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = proto.add_pieces();
    p->set_piece(piece);
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0.0f, ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);
  add_piece("\xE2\x96\x81hello", -1.0f);
  add_piece("\xE2\x96\x81world", -1.0f);

  ASSERT_FALSE(proto.has_normalizer_spec());
  auto processor_or = CreateProcessorFromModelProto(proto);
  ASSERT_TRUE(processor_or.ok()) << processor_or.status();

  std::string normalized;
  ASSERT_EQ((*processor_or)->Normalize("  hello   world  ", &normalized),
            StatusCode::kOk);
  EXPECT_EQ(normalized, "\xE2\x96\x81hello\xE2\x96\x81world");

  std::vector<int> ids;
  ASSERT_EQ((*processor_or)->Encode("hello world", &ids), StatusCode::kOk);
  EXPECT_EQ(ids, (std::vector<int>{1, 2}));
}

TEST(SentencePieceLiteTest, CreateProcessorFromModelProto) {
  const std::string model_bytes = ReadFile("test_data/test_oss_model.model");
  ::sentencepiece::ModelProto proto;
  ASSERT_TRUE(proto.ParseFromString(model_bytes));

  auto from_proto = CreateProcessorFromModelProto(proto);
  ASSERT_TRUE(from_proto.ok()) << from_proto.status();

  auto from_serialized = CreateProcessorFromSerializedModel(model_bytes);
  ASSERT_TRUE(from_serialized.ok()) << from_serialized.status();

  std::vector<int> ids_from_proto;
  std::vector<int> ids_from_serialized;
  ASSERT_EQ((*from_proto)->Encode("hello world", &ids_from_proto),
            StatusCode::kOk);
  ASSERT_EQ((*from_serialized)->Encode("hello world", &ids_from_serialized),
            StatusCode::kOk);
  EXPECT_FALSE(ids_from_proto.empty());
  EXPECT_EQ(ids_from_proto, ids_from_serialized);
}

TEST(SentencePieceLiteTest, CreateProcessorFromSerializedModel) {
  const std::string model_bytes = ReadFile("test_data/test_oss_model.model");
  ::sentencepiece::ModelProto proto;
  ASSERT_TRUE(proto.ParseFromString(model_bytes));
  auto fb_bytes_or = ToFlatbuffer(proto);
  ASSERT_TRUE(fb_bytes_or.ok()) << fb_bytes_or.status();
  const std::string& fb_bytes = *fb_bytes_or;

  auto from_serialized_proto = CreateProcessorFromSerializedModel(model_bytes);
  ASSERT_TRUE(from_serialized_proto.ok()) << from_serialized_proto.status();

  // Pass a temporary copy to verify the returned processor owns its FlatBuffer.
  std::unique_ptr<SentencePieceLiteProcessor> from_serialized_fb;
  {
    std::string temp_fb = fb_bytes;
    auto processor_or = CreateProcessorFromSerializedModel(temp_fb);
    ASSERT_TRUE(processor_or.ok()) << processor_or.status();
    from_serialized_fb = std::move(*processor_or);
  }

  // Misaligned string_view pointing into a FlatBuffer must still succeed.
  std::string padded_fb = "x" + fb_bytes;
  std::string_view misaligned_fb = std::string_view(padded_fb).substr(1);
  ASSERT_NE(reinterpret_cast<uintptr_t>(misaligned_fb.data()) % 4,
            uintptr_t{0});
  auto from_misaligned_fb = CreateProcessorFromSerializedModel(misaligned_fb);
  ASSERT_TRUE(from_misaligned_fb.ok()) << from_misaligned_fb.status();

  std::vector<int> ids_from_proto;
  std::vector<int> ids_from_fb;
  std::vector<int> ids_from_misaligned_fb;
  ASSERT_EQ((*from_serialized_proto)->Encode("hello world", &ids_from_proto),
            StatusCode::kOk);
  ASSERT_EQ(from_serialized_fb->Encode("hello world", &ids_from_fb),
            StatusCode::kOk);
  ASSERT_EQ(
      (*from_misaligned_fb)->Encode("hello world", &ids_from_misaligned_fb),
      StatusCode::kOk);
  EXPECT_FALSE(ids_from_proto.empty());
  EXPECT_EQ(ids_from_proto, ids_from_fb);
  EXPECT_EQ(ids_from_proto, ids_from_misaligned_fb);

  // Verify BPE models work for both serialized ModelProto and FlatBuffer.
  const std::string bpe_model_bytes =
      ReadFile("test_data/botchan_1000_bpe.model");
  ::sentencepiece::ModelProto bpe_proto;
  ASSERT_TRUE(bpe_proto.ParseFromString(bpe_model_bytes));
  auto bpe_fb_bytes_or = ToFlatbuffer(bpe_proto);
  ASSERT_TRUE(bpe_fb_bytes_or.ok()) << bpe_fb_bytes_or.status();
  const std::string& bpe_fb_bytes = *bpe_fb_bytes_or;

  auto bpe_from_proto = CreateProcessorFromSerializedModel(bpe_model_bytes);
  ASSERT_TRUE(bpe_from_proto.ok()) << bpe_from_proto.status();
  auto bpe_from_fb = CreateProcessorFromSerializedModel(bpe_fb_bytes);
  ASSERT_TRUE(bpe_from_fb.ok()) << bpe_from_fb.status();
  std::vector<int> bpe_proto_ids;
  std::vector<int> bpe_fb_ids;
  ASSERT_EQ((*bpe_from_proto)->Encode("hello world", &bpe_proto_ids),
            StatusCode::kOk);
  ASSERT_EQ((*bpe_from_fb)->Encode("hello world", &bpe_fb_ids),
            StatusCode::kOk);
  EXPECT_EQ(bpe_proto_ids, bpe_fb_ids);

  // Verify ConverterOptions and conversion error messages are preserved on the
  // serialized ModelProto path.
  ::sentencepiece::ModelProto word_proto = proto;
  word_proto.mutable_trainer_spec()->set_model_type(
      ::sentencepiece::TrainerSpec::WORD);
  std::string serialized_word_proto;
  ASSERT_TRUE(word_proto.SerializeToString(&serialized_word_proto));
  auto unsupported_word =
      CreateProcessorFromSerializedModel(serialized_word_proto);
  EXPECT_FALSE(unsupported_word.ok());
  EXPECT_EQ(unsupported_word.status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_NE(unsupported_word.status().message().find("Unsupported model type"),
            std::string_view::npos)
      << unsupported_word.status();
  auto allowed_word = CreateProcessorFromSerializedModel(
      serialized_word_proto, {.allow_unsupported_model_type = true});
  EXPECT_TRUE(allowed_word.ok()) << allowed_word.status();

  auto invalid = CreateProcessorFromSerializedModel("not a valid model proto");
  EXPECT_FALSE(invalid.ok());
  EXPECT_EQ(invalid.status().code(), absl::StatusCode::kInvalidArgument);

  auto empty = CreateProcessorFromSerializedModel("");
  EXPECT_FALSE(empty.ok());
  EXPECT_EQ(empty.status().code(), absl::StatusCode::kInvalidArgument);

  // Malformed buffer with a plausible 4-byte aligned root offset (8) but an
  // invalid vtable offset/size should be rejected by the header pre-check.
  std::string bad_vtable(16, '\0');
  bad_vtable[0] = 8;
  auto invalid_vtable = CreateProcessorFromSerializedModel(bad_vtable);
  EXPECT_FALSE(invalid_vtable.ok());
  EXPECT_EQ(invalid_vtable.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(invalid_vtable.status().message().find(
                "Invalid serialized SentencePiece FlatBuffer header."),
            std::string_view::npos)
      << invalid_vtable.status();

  auto truncated_fb = CreateProcessorFromSerializedModel(
      std::string_view(fb_bytes).substr(0, 64));
  EXPECT_FALSE(truncated_fb.ok());
  EXPECT_EQ(truncated_fb.status().code(), absl::StatusCode::kInvalidArgument);

  auto truncated_proto = CreateProcessorFromSerializedModel(
      std::string_view(model_bytes).substr(0, 64));
  EXPECT_FALSE(truncated_proto.ok());
  EXPECT_EQ(truncated_proto.status().code(),
            absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace sentencepiece::lite

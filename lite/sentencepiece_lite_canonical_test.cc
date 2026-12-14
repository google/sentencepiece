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

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sentencepiece.pb.h"
#include "sentencepiece_lite.h"
#include "sentencepiece_model.pb.h"
#include "sentencepiece_model_converters.h"
#include "sentencepiece_processor.h"

namespace sentencepiece::lite {
namespace {

// Regression test: Decode must strip leading ▁ for suffix-whitespace models
// when add_dummy_prefix is true. Previously, lite's Decode incorrectly skipped
// bos_ws stripping for suffix models, producing extra leading spaces compared
// to canonical sentencepiece. This test pins lite Decode output against the
// canonical implementation.
TEST(SentencePieceLiteDecodeRegressionTest,
     DecodeStripsLeadingSpaceForSuffixModels) {
  // Construct a minimal Unigram model with treat_whitespace_as_suffix=true,
  // add_dummy_prefix=true, remove_extra_whitespaces=true.
  ::sentencepiece::ModelProto proto;
  auto* trainer_spec = proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
  trainer_spec->set_unk_id(0);
  trainer_spec->set_treat_whitespace_as_suffix(true);

  auto* normalizer_spec = proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(true);
  normalizer_spec->set_remove_extra_whitespaces(true);
  normalizer_spec->set_escape_whitespaces(true);

  // Minimal vocabulary: <unk>, ▁, a, b, ▁a, ▁b
  auto add_piece = [&proto](
                       const char* piece, float score,
                       ::sentencepiece::ModelProto::SentencePiece::Type type =
                           ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
    auto* p = proto.add_pieces();
    p->set_piece(piece);
    p->set_score(score);
    p->set_type(type);
  };
  add_piece("<unk>", 0,
            ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);  // id 0
  add_piece("\xe2\x96\x81", 0);                                    // id 1: ▁
  add_piece("a", -1);                                              // id 2
  add_piece("b", -1);                                              // id 3
  add_piece(
      "\xe2\x96\x81"
      "a",
      -0.5);  // id 4: ▁a
  add_piece(
      "\xe2\x96\x81"
      "b",
      -0.5);  // id 5: ▁b

  // Set up lite processor.
  auto fbs_bytes_or = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs_bytes_or.ok()) << fbs_bytes_or.status();
  std::string fb_data = std::move(*fbs_bytes_or);
  SentencePieceLiteProcessor lite(fb_data);
  ASSERT_EQ(lite.status(), StatusCode::kOk);

  // Set up canonical processor from the same proto.
  ::sentencepiece::SentencePieceProcessor canonical;
  ASSERT_TRUE(
      canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

  // Test cases: various ID sequences that exercise the bos_ws stripping path.
  const std::vector<std::vector<int>> test_id_sequences = {
      {1},              // single ▁
      {1, 1},           // consecutive ▁
      {1, 1, 1, 4},     // ▁, ▁, ▁, ▁a
      {4, 5},           // ▁a, ▁b
      {1, 4, 5},        // ▁, ▁a, ▁b
      {2, 3},           // a, b (no ▁ prefix)
      {1, 1, 1, 1, 2},  // many ▁ then a
      {0},              // <unk>
      {1, 0},           // ▁, <unk>
  };

  for (const auto& ids : test_id_sequences) {
    SCOPED_TRACE(testing::PrintToString(ids));

    std::string lite_decoded;
    ASSERT_EQ(lite.Decode(ids, &lite_decoded), StatusCode::kOk);

    std::string canonical_decoded;
    ASSERT_TRUE(canonical.Decode(ids, &canonical_decoded).ok());

    EXPECT_EQ(lite_decoded, canonical_decoded)
        << "Lite Decode diverges from canonical for ids="
        << testing::PrintToString(ids);
  }
}

// Empty input, and input that is entirely whitespace once leading spaces are
// stripped, leave Normalize through early returns that bypass the offset
// bookkeeping of the main path. Both the output and the offset map are pinned
// against canonical sentencepiece, since the two runtimes are expected to agree
// byte for byte and the early returns are easy to get wrong in isolation.
TEST(SentencePieceLiteCanonicalTest, EmptyAndWhitespaceInputsMatchCanonical) {
  // With remove_extra_whitespaces the leading-space loop consumes the whole
  // input and returns early; without it the same input reaches the main path.
  for (const bool remove_extra_whitespaces : {true, false}) {
    SCOPED_TRACE(remove_extra_whitespaces ? "remove_extra_whitespaces"
                                          : "keep_extra_whitespaces");

    ::sentencepiece::ModelProto proto;
    auto* trainer_spec = proto.mutable_trainer_spec();
    trainer_spec->set_model_type(::sentencepiece::TrainerSpec::UNIGRAM);
    trainer_spec->set_unk_id(0);

    auto* normalizer_spec = proto.mutable_normalizer_spec();
    normalizer_spec->set_name("identity");
    normalizer_spec->set_add_dummy_prefix(true);
    normalizer_spec->set_remove_extra_whitespaces(remove_extra_whitespaces);
    normalizer_spec->set_escape_whitespaces(true);

    auto add_piece =
        [&proto](const char* piece, float score,
                 ::sentencepiece::ModelProto::SentencePiece::Type type =
                     ::sentencepiece::ModelProto::SentencePiece::NORMAL) {
          auto* p = proto.add_pieces();
          p->set_piece(piece);
          p->set_score(score);
          p->set_type(type);
        };
    add_piece("<unk>", 0,
              ::sentencepiece::ModelProto::SentencePiece::UNKNOWN);  // id 0
    add_piece("\xe2\x96\x81", 0);                                    // id 1: ▁
    add_piece("a", -1);                                              // id 2

    auto fbs_bytes_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(fbs_bytes_or.ok()) << fbs_bytes_or.status();
    std::string fb_data = std::move(*fbs_bytes_or);
    SentencePieceLiteProcessor lite(fb_data);
    ASSERT_EQ(lite.status(), StatusCode::kOk);

    ::sentencepiece::SentencePieceProcessor canonical;
    ASSERT_TRUE(
        canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

    const std::vector<std::string> kInputs = {
        "",
        " ",
        "   ",
        "\xe2\x96\x81",  // the space symbol itself
        " a",
    };

    for (const std::string& input : kInputs) {
      SCOPED_TRACE(testing::PrintToString(input));

      std::string lite_normalized;
      std::vector<size_t> lite_offsets;
      ASSERT_EQ(lite.Normalize(input, &lite_normalized, &lite_offsets),
                StatusCode::kOk);

      std::string canonical_normalized;
      std::vector<size_t> canonical_offsets;
      ASSERT_TRUE(
          canonical.Normalize(input, &canonical_normalized, &canonical_offsets)
              .ok());

      EXPECT_EQ(lite_normalized, canonical_normalized);
      EXPECT_EQ(lite_offsets, canonical_offsets);

      std::vector<int> lite_ids;
      ASSERT_EQ(lite.Encode(input, &lite_ids), StatusCode::kOk);

      std::vector<int> canonical_ids;
      ASSERT_TRUE(canonical.Encode(input, &canonical_ids).ok());

      EXPECT_EQ(lite_ids, canonical_ids);

      std::string lite_decoded;
      ASSERT_EQ(lite.Decode(lite_ids, &lite_decoded), StatusCode::kOk);

      std::string canonical_decoded;
      ASSERT_TRUE(canonical.Decode(canonical_ids, &canonical_decoded).ok());

      EXPECT_EQ(lite_decoded, canonical_decoded);
    }
  }
}

TEST(SentencePieceLiteCanonicalTest, BpeUnusedMergesMatchCanonical) {
  ::sentencepiece::ModelProto model_proto;
  auto* trainer_spec = model_proto.mutable_trainer_spec();
  trainer_spec->set_model_type(::sentencepiece::TrainerSpec::BPE);
  trainer_spec->set_unk_id(0);

  auto* normalizer_spec = model_proto.mutable_normalizer_spec();
  normalizer_spec->set_name("identity");
  normalizer_spec->set_add_dummy_prefix(false);
  normalizer_spec->set_remove_extra_whitespaces(false);
  normalizer_spec->set_escape_whitespaces(false);

  auto add_piece = [&model_proto](
                       const char* piece, float score,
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

  auto verify_matches_canonical = [](const ::sentencepiece::ModelProto& proto) {
    auto fbs_bytes_or = ::sentencepiece::lite::ToFlatbuffer(proto);
    ASSERT_TRUE(fbs_bytes_or.ok()) << fbs_bytes_or.status();
    SentencePieceLiteProcessor lite(*fbs_bytes_or);
    ASSERT_EQ(lite.status(), StatusCode::kOk);

    ::sentencepiece::SentencePieceProcessor canonical;
    ASSERT_TRUE(
        canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

    for (const std::string& input :
         {"a", "ab", "abc", "abcd", "abcdabcd", "cd", "abccd"}) {
      SCOPED_TRACE(input);
      std::vector<int> lite_ids;
      ASSERT_EQ(lite.Encode(input, &lite_ids), StatusCode::kOk);

      std::vector<int> canonical_ids;
      ASSERT_TRUE(canonical.Encode(input, &canonical_ids).ok());

      EXPECT_EQ(lite_ids, canonical_ids);
    }
  };

  // Case 1: No UNUSED pieces.
  verify_matches_canonical(model_proto);

  // Case 2: Top-level "abcd" is UNUSED.
  model_proto.mutable_pieces(3)->set_type(
      ::sentencepiece::ModelProto::SentencePiece::UNUSED);
  verify_matches_canonical(model_proto);

  // Case 3: Both "abcd" and intermediate "ab" are UNUSED, parent "abc" is
  // NORMAL.
  model_proto.mutable_pieces(5)->set_type(
      ::sentencepiece::ModelProto::SentencePiece::UNUSED);
  verify_matches_canonical(model_proto);

  // Case 4: Both "abcd" and "abc" are UNUSED, "ab" and "cd" are NORMAL.
  model_proto.mutable_pieces(4)->set_type(
      ::sentencepiece::ModelProto::SentencePiece::UNUSED);
  model_proto.mutable_pieces(5)->set_type(
      ::sentencepiece::ModelProto::SentencePiece::NORMAL);
  verify_matches_canonical(model_proto);
}

std::string GetFilePath(std::string_view path) {
  static constexpr std::string_view kPrefixes[] = {
      "",
      "data/",
      "../data/",
      "../../data/",
  };
  for (const auto prefix : kPrefixes) {
    const std::string candidate = std::string(prefix) + std::string(path);
    if (std::ifstream(candidate, std::ios::binary).good()) {
      return candidate;
    }
  }
  return std::string(path);
}

std::string ReadFile(std::string_view path) {
  const std::string actual_path = GetFilePath(path);
  std::ifstream stream(actual_path, std::ios::binary);
  EXPECT_TRUE(stream) << "Failed to open file: " << path << " (resolved to "
                      << actual_path << ")";
  return std::string((std::istreambuf_iterator<char>(stream)),
                     std::istreambuf_iterator<char>());
}

TEST(SentencePieceLiteCanonicalTest, BpeUnusedBotchanCorpusMatchesCanonical) {
  const std::string model_bytes =
      ReadFile("botchan_1000_bpe_10pct_unused.model");
  ::sentencepiece::ModelProto model_proto;
  ASSERT_TRUE(model_proto.ParseFromString(model_bytes));
  auto fbs_bytes_or = ::sentencepiece::lite::ToFlatbuffer(model_proto);
  ASSERT_TRUE(fbs_bytes_or.ok()) << fbs_bytes_or.status();
  SentencePieceLiteProcessor lite(*fbs_bytes_or);
  ASSERT_EQ(lite.status(), StatusCode::kOk);

  ::sentencepiece::SentencePieceProcessor canonical;
  ASSERT_TRUE(canonical.LoadFromSerializedProto(model_bytes).ok());

  auto verify = [&](std::string_view text) {
    std::vector<int> lite_ids, canonical_ids;
    ASSERT_EQ(lite.Encode(text, &lite_ids), StatusCode::kOk);
    ASSERT_TRUE(canonical.Encode(text, &canonical_ids).ok());
    EXPECT_EQ(lite_ids, canonical_ids);
  };

  const std::string corpus = ReadFile("botchan.txt");
  ASSERT_FALSE(corpus.empty());
  ASSERT_NO_FATAL_FAILURE(verify(corpus));

  std::istringstream lines(corpus);
  for (std::string line; std::getline(lines, line);) {
    SCOPED_TRACE(line);
    ASSERT_NO_FATAL_FAILURE(verify(line));
  }
}

using ProtoPiece = ::sentencepiece::ModelProto::SentencePiece;

struct PieceSpec {
  std::string_view piece;
  float score = 0.0f;
  ProtoPiece::Type type = ProtoPiece::NORMAL;
};

::sentencepiece::ModelProto MakeModel(
    std::initializer_list<PieceSpec> pieces,
    ::sentencepiece::TrainerSpec::ModelType type =
        ::sentencepiece::TrainerSpec::UNIGRAM) {
  ::sentencepiece::ModelProto proto;
  proto.mutable_trainer_spec()->set_model_type(type);
  proto.mutable_trainer_spec()->set_unk_id(0);
  auto* norm = proto.mutable_normalizer_spec();
  norm->set_name("identity");
  norm->set_add_dummy_prefix(false);
  norm->set_remove_extra_whitespaces(false);
  norm->set_escape_whitespaces(false);
  for (const auto& p : pieces) {
    auto* entry = proto.add_pieces();
    entry->set_piece(p.piece.data(), p.piece.size());
    entry->set_score(p.score);
    entry->set_type(p.type);
  }
  return proto;
}

// Unigram byte fallback attaches the multi-byte surface to the last <0xXX>
// token to match canonical SentencePiece.
TEST(SentencePieceLiteCanonicalTest,
     UnigramByteFallbackPieceSpansMatchCanonical) {
  auto proto = MakeModel({
      {"<unk>", 0.0f, ProtoPiece::UNKNOWN},
      {"a", -1.0f},
      {"b", -1.0f},
  });
  proto.mutable_trainer_spec()->set_byte_fallback(true);
  for (int b = 0; b < 256; ++b) {
    char buf[7];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    auto* p = proto.add_pieces();
    p->set_piece(buf);
    p->set_type(ProtoPiece::BYTE);
  }

  auto fbs = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs.ok()) << fbs.status();
  SentencePieceLiteProcessor lite(*fbs);
  ASSERT_EQ(lite.status(), StatusCode::kOk);

  ::sentencepiece::SentencePieceProcessor canonical;
  ASSERT_TRUE(
      canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

  const std::string input =
      "a\xe4\xb8\x96"
      "b";
  std::vector<int> lite_ids;
  std::vector<std::string_view> lite_pieces;
  ASSERT_EQ(lite.EncodeNormalized(input, &lite_ids, &lite_pieces),
            StatusCode::kOk);

  ::sentencepiece::SentencePieceText spt;
  ASSERT_TRUE(canonical.Encode(input, &spt).ok());
  ASSERT_EQ(lite_ids.size(), static_cast<size_t>(spt.pieces_size()));
  ASSERT_EQ(lite_pieces.size(), static_cast<size_t>(spt.pieces_size()));
  for (int i = 0; i < spt.pieces_size(); ++i) {
    const auto& piece = spt.pieces(i);
    EXPECT_EQ(lite_ids[i], static_cast<int>(piece.id()));
    EXPECT_EQ(lite_pieces[i], piece.surface());
  }
  EXPECT_EQ(lite_pieces,
            (std::vector<std::string_view>{"a", "", "", "\xe4\xb8\x96", "b"}));
}

// Identity normalizers keep the prefix matcher active so USER_DEFINED pieces
// map every interior byte to the piece start offset.
TEST(SentencePieceLiteCanonicalTest,
     IdentityNormalizerPreservesUserDefinedOffsets) {
  auto proto = MakeModel({
      {"<unk>", 0.0f, ProtoPiece::UNKNOWN},
      {"<tag>", 0.0f, ProtoPiece::USER_DEFINED},
      {"a", -1.0f},
  });

  auto fbs = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs.ok()) << fbs.status();
  SentencePieceLiteProcessor lite(*fbs);
  ASSERT_EQ(lite.status(), StatusCode::kOk);

  ::sentencepiece::SentencePieceProcessor canonical;
  ASSERT_TRUE(
      canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

  std::string lite_norm;
  std::vector<size_t> lite_off;
  ASSERT_EQ(lite.Normalize("<tag>a", &lite_norm, &lite_off), StatusCode::kOk);

  std::string canon_norm;
  std::vector<size_t> canon_off;
  ASSERT_TRUE(canonical.Normalize("<tag>a", &canon_norm, &canon_off).ok());

  EXPECT_EQ(lite_norm, canon_norm);
  EXPECT_EQ(lite_off, canon_off);
  EXPECT_EQ(lite_off, (std::vector<size_t>{0, 0, 0, 0, 0, 5, 6}));
}

// ToFlatbuffer derives unk_id from the UNKNOWN piece rather than trusting
// trainer_spec.unk_id when the two disagree.
TEST(SentencePieceLiteCanonicalTest, UnkIdDerivedFromUnknownPiece) {
  auto proto = MakeModel({
      {"<pad>", 0.0f, ProtoPiece::CONTROL},
      {"a", -1.0f},
      {"<unk>", 0.0f, ProtoPiece::UNKNOWN},
  });

  auto fbs = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs.ok()) << fbs.status();
  SentencePieceLiteProcessor lite(*fbs);
  ASSERT_EQ(lite.status(), StatusCode::kOk);

  ::sentencepiece::SentencePieceProcessor canonical;
  ASSERT_TRUE(
      canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

  EXPECT_EQ(lite.unk_id(), canonical.unk_id());
  EXPECT_EQ(lite.unk_id(), 2);

  std::vector<int> lite_ids;
  std::vector<int> canon_ids;
  ASSERT_EQ(lite.Encode("z", &lite_ids), StatusCode::kOk);
  ASSERT_TRUE(canonical.Encode("z", &canon_ids).ok());
  EXPECT_EQ(lite_ids, canon_ids);
  EXPECT_EQ(lite_ids, (std::vector<int>{2}));
}

// Omitting normalizer_spec inherits canonical SentencePiece proto2 defaults
// (add_dummy_prefix, remove_extra_whitespaces, and escape_whitespaces).
TEST(SentencePieceLiteCanonicalTest,
     MissingNormalizerSpecUsesCanonicalDefaults) {
  auto proto = MakeModel({
      {"<unk>", 0.0f, ProtoPiece::UNKNOWN},
      {"\xe2\x96\x81hello", -1.0f},
      {"\xe2\x96\x81world", -1.0f},
      {"hello", -2.0f},
      {"world", -2.0f},
  });
  proto.clear_normalizer_spec();

  auto fbs = ::sentencepiece::lite::ToFlatbuffer(proto);
  ASSERT_TRUE(fbs.ok()) << fbs.status();
  SentencePieceLiteProcessor lite(*fbs);
  ASSERT_EQ(lite.status(), StatusCode::kOk);

  ::sentencepiece::SentencePieceProcessor canonical;
  ASSERT_TRUE(
      canonical.LoadFromSerializedProto(proto.SerializeAsString()).ok());

  const std::string input = "hello world";
  std::string lite_norm;
  std::string canon_norm;
  ASSERT_EQ(lite.Normalize(input, &lite_norm), StatusCode::kOk);
  ASSERT_TRUE(canonical.Normalize(input, &canon_norm).ok());
  EXPECT_EQ(lite_norm, canon_norm);
  EXPECT_EQ(lite_norm, "\xe2\x96\x81hello\xe2\x96\x81world");

  std::vector<int> lite_ids;
  std::vector<int> canon_ids;
  ASSERT_EQ(lite.Encode(input, &lite_ids), StatusCode::kOk);
  ASSERT_TRUE(canonical.Encode(input, &canon_ids).ok());
  EXPECT_EQ(lite_ids, canon_ids);
  EXPECT_EQ(lite_ids, (std::vector<int>{1, 2}));

  std::string lite_decoded;
  std::string canon_decoded;
  ASSERT_EQ(lite.Decode(lite_ids, &lite_decoded), StatusCode::kOk);
  ASSERT_TRUE(canonical.Decode(canon_ids, &canon_decoded).ok());
  EXPECT_EQ(lite_decoded, canon_decoded);
  EXPECT_EQ(lite_decoded, "hello world");
}

}  // namespace
}  // namespace sentencepiece::lite

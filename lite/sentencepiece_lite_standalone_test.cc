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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "darts.h"
#include "flatbuffers/flatbuffers.h"
#include "sentencepiece_lite.h"
#include "sentencepiece_lite_generated.h"

#ifdef SENTENCEPIECE_LITE_USE_ABSL
#error "This test must compile without SENTENCEPIECE_LITE_USE_ABSL."
#endif

namespace sentencepiece::lite {
namespace {

std::string BuildMinimalStandaloneModel() {
  ModelProtoT fbs;
  fbs.pieces = {"<unk>", "\xe2\x96\x81Hello", "\xe2\x96\x81world"};
  fbs.scores = {0.0f, -1.0f, -1.0f};
  fbs.types = {PieceType_UNKNOWN, PieceType_NORMAL, PieceType_NORMAL};
  fbs.unk_id = 0;
  fbs.bos_id = -1;
  fbs.eos_id = -1;
  fbs.pad_id = -1;
  fbs.unk_surface = " \xe2\x81\x87 ";
  fbs.model_type = ModelType_UNIGRAM;

  fbs.normalizer_spec = std::make_unique<NormalizerSpecT>();
  fbs.normalizer_spec->name = "identity";
  fbs.normalizer_spec->add_dummy_prefix = true;
  fbs.normalizer_spec->remove_extra_whitespaces = true;
  fbs.normalizer_spec->escape_whitespaces = true;
  fbs.normalizer_spec->treat_whitespace_as_suffix = false;

  std::vector<std::pair<std::string_view, int>> sorted_pieces;
  sorted_pieces.reserve(fbs.pieces.size());
  for (size_t i = 0; i < fbs.pieces.size(); ++i) {
    sorted_pieces.emplace_back(fbs.pieces[i], static_cast<int>(i));
  }
  std::sort(sorted_pieces.begin(), sorted_pieces.end());

  std::vector<const char*> keys(sorted_pieces.size());
  std::vector<size_t> lengths(sorted_pieces.size());
  std::vector<int> values(sorted_pieces.size());
  for (size_t i = 0; i < sorted_pieces.size(); ++i) {
    keys[i] = sorted_pieces[i].first.data();
    lengths[i] = sorted_pieces[i].first.size();
    values[i] = sorted_pieces[i].second;
  }

  Darts::DoubleArray trie;
  if (trie.build(keys.size(), keys.data(), lengths.data(), values.data()) !=
      0) {
    return "";
  }
  const auto* trie_bytes = static_cast<const uint8_t*>(trie.array());
  fbs.pieces_trie_blob.assign(trie_bytes, trie_bytes + trie.total_size());

  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(ModelProto::Pack(builder, &fbs));
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

TEST(SentencePieceLiteStandaloneTest, SpanAndFunctionRefWorkWithoutAbseil) {
  auto sum_span = [](Span<const int> s) {
    int total = 0;
    for (int v : s) total += v;
    return total;
  };
  EXPECT_EQ(sum_span({1, 2}), 3);
  EXPECT_EQ(sum_span(std::vector<int>{3, 4}), 7);

  int count = 0;
  auto non_void_callable = [&count](int x) -> int {
    count += x;
    return count;
  };
  FunctionRef<void(int)> void_ref(non_void_callable);
  void_ref(5);
  EXPECT_EQ(count, 5);
}

TEST(SentencePieceLiteStandaloneTest, ProcessorRoundTripWithoutAbseil) {
  const std::string model_data = BuildMinimalStandaloneModel();
  ASSERT_FALSE(model_data.empty());

  SentencePieceLiteProcessor processor(model_data);
  ASSERT_EQ(processor.status(), StatusCode::kOk);

  std::vector<int> ids;
  ASSERT_EQ(processor.Encode("Hello world", &ids), StatusCode::kOk);
  ASSERT_FALSE(ids.empty());

  std::string decoded;
  ASSERT_EQ(processor.Decode(ids, &decoded), StatusCode::kOk);
  EXPECT_EQ(decoded, "Hello world");

  std::string decoded_from_init_list;
  ASSERT_EQ(processor.Decode({ids.front()}, &decoded_from_init_list),
            StatusCode::kOk);
  EXPECT_FALSE(decoded_from_init_list.empty());

  std::string decoded_from_rvalue;
  ASSERT_EQ(processor.Decode(std::vector<int>(ids), &decoded_from_rvalue),
            StatusCode::kOk);
  EXPECT_EQ(decoded_from_rvalue, "Hello world");

  std::string normalized;
  ASSERT_EQ(processor.Normalize("Hello world", &normalized), StatusCode::kOk);
  size_t chunks = 0;
  auto chunk_counter = [&chunks](std::string_view) -> size_t {
    return ++chunks;
  };
  ASSERT_EQ(processor.PretokenizeAtSafeBoundaries(normalized, chunk_counter),
            StatusCode::kOk);
  EXPECT_GT(chunks, 0U);
}

}  // namespace
}  // namespace sentencepiece::lite

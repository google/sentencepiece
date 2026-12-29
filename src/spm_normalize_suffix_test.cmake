file(MAKE_DIRECTORY "${TEST_DIR}")
file(WRITE "${TEST_DIR}/corpus.txt" "hello world\nhello there\nworld hello\n")
file(WRITE "${TEST_DIR}/input.txt" "hello world\n")

execute_process(
  COMMAND "${SPM_TRAIN}" "--input=${TEST_DIR}/corpus.txt"
    "--model_prefix=${TEST_DIR}/suffix" --model_type=char --vocab_size=30
    --num_threads=1 --treat_whitespace_as_suffix=true
  RESULT_VARIABLE train_result
  ERROR_VARIABLE train_error)
if(NOT train_result STREQUAL "0")
  message(FATAL_ERROR "spm_train failed: ${train_result}\n${train_error}")
endif()

execute_process(
  COMMAND "${SPM_NORMALIZE}" "--model=${TEST_DIR}/suffix.model"
    --use_internal_normalization "${TEST_DIR}/input.txt"
  RESULT_VARIABLE normalize_result
  OUTPUT_VARIABLE normalized
  ENCODING UTF-8
  ERROR_VARIABLE normalize_error)
if(NOT normalize_result STREQUAL "0")
  message(FATAL_ERROR "spm_normalize failed: ${normalize_result}\n${normalize_error}")
endif()
if(NOT normalized STREQUAL "hello▁world▁\n")
  message(FATAL_ERROR "Expected a suffix whitespace marker, got: ${normalized}")
endif()

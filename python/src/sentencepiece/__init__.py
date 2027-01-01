import os
import csv
import io
import importlib.resources
from . import _sentencepiece

def _is_sequence(x):
    return hasattr(x, '__len__') and not isinstance(x, (str, bytes))

_protobuf_loaded = False
_sentencepiece_pb2 = None

def _load_protobuf():
    global _protobuf_loaded, _sentencepiece_pb2
    if not _protobuf_loaded:
        try:
            from sentencepiece import sentencepiece_pb2
            _sentencepiece_pb2 = sentencepiece_pb2
        except ImportError as e:
            raise ImportError(
                "protobuf is required when using out_type='proto'. "
                "Please install protobuf: pip install protobuf"
            ) from e
        _protobuf_loaded = True

_numpy_loaded = False
_numpy = None

def _load_numpy():
    global _numpy_loaded, _numpy
    if not _numpy_loaded:
        try:
            import numpy as np
            _numpy = np
        except ImportError as e:
            raise ImportError(
                "numpy is required when return_type='numpy'. "
                "Please install numpy: pip install numpy"
            ) from e
        _numpy_loaded = True
    return _numpy

def _to_spt(serialized):
    _load_protobuf()
    spt = _sentencepiece_pb2.SentencePieceText()
    spt.ParseFromString(serialized)
    return spt

def _to_nbest_spt(serialized):
    _load_protobuf()
    nbest_spt = _sentencepiece_pb2.NBestSentencePieceText()
    nbest_spt.ParseFromString(serialized)
    return nbest_spt

# Dispatch table for encoding.
# Map of (is_batch, return_type) -> C++ method name.
# - is_batch: True if input is a list of strings, False if input is a single string.
# - return_type: The requested output format (int, str, bytes, proto, etc.).
# Note: 'proto' return type is mapped to '_EncodeAsSerializedProto' because the C++
# wrapper returns a serialized string which is then parsed into a SentencePieceText proto in Python.
# 'numpy' return type is mapped to '_EncodeAsBuffer' which returns raw binary buffers.
_ENCODE_DISPATCH = {
    # Single string input
    False: {
        int: '_EncodeAsIds',
        str: '_EncodeAsPieces',
        bytes: '_EncodeAsPieces',
        'serialized_proto': '_EncodeAsSerializedProto',
        'proto': '_EncodeAsSerializedProto',
        'offset_mapping': '_EncodeAsOffsetMapping',
        'numpy': '_EncodeAsBuffer',
    },
    # Batch of strings input
    True: {
        int: '_EncodeAsIdsBatch',
        str: '_EncodeAsPiecesBatch',
        bytes: '_EncodeAsPiecesBatch',
        'serialized_proto': '_EncodeAsSerializedProtoBatch',
        'proto': '_EncodeAsSerializedProtoBatch',
        'offset_mapping': '_EncodeAsOffsetMappingBatch',
        'numpy': '_EncodeAsBufferBatch',
    }
}

# Dispatch table for decoding.
# Map of (input_is_pieces, is_batch) -> dict of {return_type: C++ method name}.
# - input_is_pieces: True if input contains pieces (str/bytes), False if it contains IDs (int).
# - is_batch: True if input is a batch (list of sequences), False if it is a single sequence.
# - return_type: The requested output format (str, bytes, proto, etc.).
# Note: 'proto' return type is mapped to '_Decode*AsSerializedProto' because C++
# returns a serialized string which we then parse into a SentencePieceText proto in Python.
_DECODE_DISPATCH = {
    # IDs input, single sequence (or single ID, which gets wrapped)
    (False, False): {
        str: '_DecodeIds',
        bytes: '_DecodeIdsAsBytes',
        'serialized_proto': '_DecodeIdsAsSerializedProto',
        'offset_mapping': '_DecodeAsOffsetMapping',
    },
    # IDs input, batch of sequences
    (False, True): {
        str: '_DecodeIdsBatch',
        bytes: '_DecodeIdsAsBytesBatch',
        'serialized_proto': '_DecodeIdsAsSerializedProtoBatch',
        'offset_mapping': '_DecodeAsOffsetMappingBatch',
    },
    # Pieces input, single sequence (or single piece, which gets wrapped)
    (True, False): {
        str: '_DecodePieces',
        bytes: '_DecodePiecesAsBytes',
        'serialized_proto': '_DecodePiecesAsSerializedProto',
        'offset_mapping': '_DecodeAsOffsetMapping',
    },
    # Pieces input, batch of sequences
    (True, True): {
        str: '_DecodePiecesBatch',
        bytes: '_DecodePiecesAsBytesBatch',
        'serialized_proto': '_DecodePiecesAsSerializedProtoBatch',
        'offset_mapping': '_DecodeAsOffsetMappingBatch',
    }
}

# Expose data classes and global functions directly
ThreadPool = _sentencepiece.ThreadPool

SetRandomGeneratorSeed = _sentencepiece.SetRandomGeneratorSeed
SetMinLogLevel = _sentencepiece.SetMinLogLevel
SetDataDir = _sentencepiece.SetDataDir

set_random_generator_seed = SetRandomGeneratorSeed
set_min_log_level = SetMinLogLevel
set_data_dir = SetDataDir


def _serialize(proto):
    """Returns a serialized proto: bytes, or bytes made from a bytes-like object."""
    if hasattr(proto, 'SerializeToString'):
        return proto.SerializeToString()
    if isinstance(proto, (bytearray, memoryview)):
        return bytes(proto)
    return proto


def ConvertToFlatbuffer(
    model_file=None,
    model_proto=None,
    serialized_model_proto=None,
    output_file=None,
    skip_char_bigrams=False,
    treat_null_byte_as_unused=False,
    allow_unsupported_model_type=False,
):
    """Converts a SentencePiece ModelProto into a FlatBuffers (.spm.fb) model.

    Note: WORD and CHAR models are not natively supported in FlatBuffers
    (.spm.fb) and raise a ValueError by default. Even when
    `allow_unsupported_model_type=True` is specified, they fall back to
    UNIGRAM at runtime in SentencePieceLiteProcessor.
    """
    num_inputs = sum(
        x is not None for x in (model_file, model_proto, serialized_model_proto)
    )
    if num_inputs != 1:
        raise ValueError(
            'Exactly one of model_file, model_proto, or serialized_model_proto must be specified.'
        )

    out_path = ''
    if output_file is not None:
        out_path = os.fsdecode(os.fspath(output_file))
        if not out_path:
            raise ValueError('output_file must not be empty.')

    if model_file is not None:
        model_path = os.fsdecode(os.fspath(model_file))
        if not model_path:
            raise ValueError('model_file must not be empty.')
        return _sentencepiece._ConvertFileToFlatbuffer(
            model_path,
            out_path,
            bool(skip_char_bigrams),
            bool(treat_null_byte_as_unused),
            bool(allow_unsupported_model_type),
        )

    if model_proto is not None:
        serialized = _serialize(model_proto)
        if not isinstance(serialized, bytes):
            raise TypeError('model_proto must be a ModelProto object or bytes.')
    else:
        serialized = _serialize(serialized_model_proto)
        if not isinstance(serialized, bytes):
            raise TypeError('serialized_model_proto must be bytes.')

    return _sentencepiece._ConvertSerializedProtoToFlatbuffer(
        serialized,
        out_path,
        bool(skip_char_bigrams),
        bool(treat_null_byte_as_unused),
        bool(allow_unsupported_model_type),
    )


convert_to_flatbuffer = ConvertToFlatbuffer

class SentencePieceProcessor:
    def __init__(self,
                 model_file=None,
                 model_proto=None,
                 out_type=None,
                 add_bos=False,
                 add_eos=False,
                 reverse=False,
                 emit_unk_piece=False,
                 enable_sampling=False,
                 nbest_size=-1,
                 alpha=0.1,
                 num_threads=-1,
                 return_type=None,
                 model_flatbuffer=None,
                 model_flatbuffer_view=None):
        self._processor = _sentencepiece.SentencePieceProcessor()
        self._flatbuffer_ref = None
        
        # Resolve return_type / out_type
        self._return_type = self._resolve_return_type(return_type, out_type, default=int)
        self._add_bos = add_bos
        self._add_eos = add_eos
        self._reverse = reverse
        self._emit_unk_piece = emit_unk_piece
        self._enable_sampling = enable_sampling
        self._nbest_size = nbest_size
        self._alpha = alpha
        self._num_threads = num_threads
        if (
            model_file is not None
            or model_proto is not None
            or model_flatbuffer is not None
            or model_flatbuffer_view is not None
        ):
            self.Load(model_file=model_file,
                      model_proto=model_proto,
                      model_flatbuffer=model_flatbuffer,
                      model_flatbuffer_view=model_flatbuffer_view)

    def _resolve_return_type(self, return_type, out_type, default=None):
        if out_type is not None:
            if return_type is not None:
                raise ValueError("Cannot specify both out_type and return_type. Use return_type instead.")
            return_type = out_type
        if return_type is None:
            return_type = default if default is not None else self._return_type
        if return_type == 'immutable_proto':
            raise ValueError("immutable_proto is deprecated and no longer supported. Use return_type='proto' instead.")
        valid_types = (int, str, bytes, 'proto', 'serialized_proto', 'numpy', 'offset_mapping')
        if return_type not in valid_types:
            raise ValueError("Invalid return_type: {}. Must be one of {}".format(return_type, valid_types))
        return return_type

    @classmethod
    def from_file(cls, model_file, **kwargs):
        """Creates a SentencePieceProcessor by loading a model file from disk."""
        if any(
            k in kwargs
            for k in (
                'model_file',
                'model_proto',
                'model_flatbuffer',
                'model_flatbuffer_view',
            )
        ):
            raise ValueError("model_file, model_proto, model_flatbuffer, and model_flatbuffer_view cannot be passed via kwargs when using from_file classmethod.")
        processor = cls(**kwargs)
        processor.LoadFromFile(model_file)
        return processor

    @classmethod
    def from_proto(cls, model_proto, **kwargs):
        """Creates a SentencePieceProcessor by loading a serialized model proto from memory."""
        if any(
            k in kwargs
            for k in (
                'model_file',
                'model_proto',
                'model_flatbuffer',
                'model_flatbuffer_view',
            )
        ):
            raise ValueError("model_file, model_proto, model_flatbuffer, and model_flatbuffer_view cannot be passed via kwargs when using from_proto classmethod.")
        processor = cls(**kwargs)
        processor.LoadFromSerializedProto(model_proto)
        return processor

    @classmethod
    def from_flatbuffer(cls, model_flatbuffer, **kwargs):
        """Creates a SentencePieceProcessor by loading a serialized FlatBuffer from memory."""
        if any(
            k in kwargs
            for k in (
                'model_file',
                'model_proto',
                'model_flatbuffer',
                'model_flatbuffer_view',
            )
        ):
            raise ValueError("model_file, model_proto, model_flatbuffer, and model_flatbuffer_view cannot be passed via kwargs when using from_flatbuffer classmethod.")
        processor = cls(**kwargs)
        processor.LoadFromSerializedFlatbuffer(model_flatbuffer)
        return processor

    @classmethod
    def from_flatbuffer_view(cls, model_flatbuffer_view, **kwargs):
        """Creates a SentencePieceProcessor by zero-copy loading a FlatBuffer view (e.g. mmap)."""
        if any(
            k in kwargs
            for k in (
                'model_file',
                'model_proto',
                'model_flatbuffer',
                'model_flatbuffer_view',
            )
        ):
            raise ValueError("model_file, model_proto, model_flatbuffer, and model_flatbuffer_view cannot be passed via kwargs when using from_flatbuffer_view classmethod.")
        processor = cls(**kwargs)
        processor.LoadFromFlatbufferView(model_flatbuffer_view)
        return processor

    def Load(self,
             model_file=None,
             model_proto=None,
             model_flatbuffer=None,
             model_flatbuffer_view=None):
        sources = [
            x for x in (model_file, model_proto, model_flatbuffer, model_flatbuffer_view)
            if x is not None
        ]
        if len(sources) > 1:
            raise ValueError(
                'model_file, model_proto, model_flatbuffer, and '
                'model_flatbuffer_view must be exclusive.'
            )
        if model_proto is not None:
            return self.LoadFromSerializedProto(model_proto)
        if model_flatbuffer is not None:
            return self.LoadFromSerializedFlatbuffer(model_flatbuffer)
        if model_flatbuffer_view is not None:
            return self.LoadFromFlatbufferView(model_flatbuffer_view)
        if model_file is not None:
            return self.LoadFromFile(model_file)
        raise ValueError(
            'Either model_file, model_proto, model_flatbuffer, or '
            'model_flatbuffer_view must be specified.'
        )

    def _release_flatbuffer_ref(self):
        ref = getattr(self, '_flatbuffer_ref', None)
        self._flatbuffer_ref = None
        if ref is not None:
            ref.release()

    def LoadFromFile(self, filename):
        try:
            result = self._processor.LoadFromFile(
                os.fsdecode(os.fspath(filename))
            )
        except TypeError:
            raise
        except BaseException:
            self._release_flatbuffer_ref()
            raise
        self._release_flatbuffer_ref()
        return result

    def LoadFromSerializedProto(self, serialized):
        serialized = _serialize(serialized)
        try:
            result = self._processor.LoadFromSerializedProto(serialized)
        except TypeError:
            raise
        except BaseException:
            self._release_flatbuffer_ref()
            raise
        self._release_flatbuffer_ref()
        return result

    def LoadFromSerializedFlatbuffer(self, serialized):
        try:
            result = self._processor.LoadFromSerializedFlatbuffer(serialized)
        except TypeError:
            raise
        except BaseException:
            self._release_flatbuffer_ref()
            raise
        self._release_flatbuffer_ref()
        return result

    def LoadFromFlatbufferView(self, buffer):
        """Loads a FlatBuffer model from `buffer` without copying (zero-copy).

        `buffer` may be any 1-D contiguous object supporting the buffer
        protocol, e.g. `mmap.mmap`, `SharedMemory.buf`, `memoryview`,
        `numpy.ndarray`, `bytes` or `bytearray`. Misaligned buffers are copied
        internally.

        While this processor references `buffer`, a buffer export is held, so
        `mmap.close()` / `SharedMemory.close()` raise `BufferError` (and
        `bytearray` / `numpy.ndarray` cannot be resized) instead of leaving a
        dangling pointer. To release `buffer`, delete this processor or load
        another model first.
        """
        view = memoryview(buffer)
        try:
            result = self._processor.LoadFromFlatbufferView(view)
        except BaseException:
            # The C++ processor has been reset. Release the export explicitly,
            # since the traceback may keep `view` alive.
            self._release_flatbuffer_ref()
            view.release()
            raise
        self._release_flatbuffer_ref()
        self._flatbuffer_ref = view
        return result

    def Encode(self,
               input,
               add_bos=None,
               add_eos=None,
               reverse=None,
               emit_unk_piece=None,
               enable_sampling=None,
               nbest_size=None,
               alpha=None,
               num_threads=None,
               thread_pool=None,
               return_type=None,
               out_type=None,
               return_bytes=None):
        return_type = self._resolve_return_type(return_type, out_type)
        if return_bytes is not None and return_type != 'offset_mapping':
            raise ValueError("return_bytes is only supported when return_type='offset_mapping'")
        if add_bos is None:
            add_bos = self._add_bos
        if add_eos is None:
            add_eos = self._add_eos
        if reverse is None:
            reverse = self._reverse
        if emit_unk_piece is None:
            emit_unk_piece = self._emit_unk_piece
        if enable_sampling is None:
            enable_sampling = self._enable_sampling
        if nbest_size is None:
            nbest_size = self._nbest_size
        if alpha is None:
            alpha = self._alpha
        if num_threads is None:
            num_threads = self._num_threads

        if enable_sampling is True and (nbest_size is None or nbest_size == 0 or
                                         nbest_size == 1 or alpha is None):
            raise ValueError(
                'When enable_sampling is True, We must specify "nbest_size > 1" or "nbest_size = -1", '
                'and "alpha". "nbest_size" is enabled only on unigram mode ignored in BPE-dropout. '
                'when "nbest_size = -1" , this method samples from all candidates on the lattice '
                'instead of nbest segmentations.'
            )

        if num_threads is None or not isinstance(num_threads, int):
            raise TypeError('num_threads must be int')

        is_batch = isinstance(input, (list, tuple))
        if is_batch and isinstance(input, tuple):
            input = list(input)

        # Dispatch to C++ method
        methods = _ENCODE_DISPATCH.get(is_batch)
        if not methods or return_type not in methods:
            raise ValueError('unknown return_type={}'.format(return_type))

        method_name = methods[return_type]
        method = getattr(self._processor, method_name)

        # Build arguments dynamically.
        # CRITICAL: The order of elements in `args` must exactly match the positional
        # argument order expected by the pybind11 C++ methods in sentencepiece_pybind.cc.
        is_pieces_method = return_type in (str, bytes)
        has_unk = is_pieces_method or return_type in ('serialized_proto', 'proto', 'offset_mapping')
        if is_batch:
            args = [input, num_threads, thread_pool, enable_sampling, nbest_size, alpha, add_bos, add_eos, reverse]
        else:
            args = [input, enable_sampling, nbest_size, alpha, add_bos, add_eos, reverse]
        if has_unk:
            args.append(emit_unk_piece)
        if is_pieces_method:
            return_bytes_val = (return_type is bytes)
            args.append(return_bytes_val)
        elif return_type == 'offset_mapping':
            if return_bytes is None:
                # Default to matching input type
                return_bytes_val = isinstance(input, bytes) or bool(
                    isinstance(input, (list, tuple)) and input and isinstance(input[0], bytes)
                )
            else:
                return_bytes_val = return_bytes
            args.append(return_bytes_val)

        raw_res = method(*args)

        # Post-process results:
        # C++ returns raw types (like buffers or serialized strings) to keep
        # the binary extension independent of NumPy and Protobuf libraries.
        # We wrap/deserialize them here in Python to return high-level types.
        if return_type == 'numpy':
            # Convert raw C++ buffers to numpy arrays
            np = _load_numpy()
            if is_batch:
                return [np.frombuffer(buf, dtype=np.int32) for buf in raw_res]
            return np.frombuffer(raw_res, dtype=np.int32)
        elif return_type == 'proto':
            # Deserialize C++ serialized protobuf bytes into Python Protobuf objects
            if is_batch:
                return [_to_spt(s) for s in raw_res]
            return _to_spt(raw_res)

        return raw_res

    def EncodeAsPieces(self, input, **kwargs):
        return self.Encode(input=input, return_type=str, **kwargs)

    def EncodeAsIds(self, input, **kwargs):
        return self.Encode(input=input, return_type=int, **kwargs)

    def EncodeAsNumpy(self, input, **kwargs):
        return self.Encode(input=input, return_type='numpy', **kwargs)

    def EncodeAsProto(self, input, **kwargs):
        return self.Encode(input=input, return_type='proto', **kwargs)

    def EncodeAsOffsetMapping(self, input, **kwargs):
        return self.Encode(input=input, return_type='offset_mapping', **kwargs)

    def SampleEncodeAsPieces(self, input, nbest_size=None, alpha=None, **kwargs):
        return self.Encode(input=input, nbest_size=nbest_size, alpha=alpha,
                           return_type=str, enable_sampling=True, **kwargs)

    def SampleEncodeAsIds(self, input, nbest_size=None, alpha=None, **kwargs):
        return self.Encode(input=input, nbest_size=nbest_size, alpha=alpha,
                           return_type=int, enable_sampling=True, **kwargs)

    def SampleEncodeAsNumpy(self, input, nbest_size=None, alpha=None, **kwargs):
        return self.Encode(input=input, nbest_size=nbest_size, alpha=alpha,
                           return_type='numpy', enable_sampling=True, **kwargs)

    def SampleEncodeAsProto(self, input, nbest_size=None, alpha=None, **kwargs):
        return self.Encode(input=input, nbest_size=nbest_size, alpha=alpha,
                           return_type='proto', enable_sampling=True, **kwargs)

    @staticmethod
    def _warn_nbest_deprecated():
        import warnings
        warnings.warn(
            'NBestEncode/nbest_encode is deprecated; use Encode/encode with '
            'enable_sampling=True instead.',
            DeprecationWarning,
            stacklevel=3,
        )

    def _NBestEncodeImpl(self,
                         input,
                         add_bos=None,
                         add_eos=None,
                         reverse=None,
                         emit_unk_piece=None,
                         nbest_size=None,
                         return_type=None,
                         out_type=None):
        return_type = self._resolve_return_type(return_type, out_type)
        if add_bos is None:
            add_bos = self._add_bos
        if add_eos is None:
            add_eos = self._add_eos
        if reverse is None:
            reverse = self._reverse
        if emit_unk_piece is None:
            emit_unk_piece = self._emit_unk_piece
        if nbest_size is None:
            nbest_size = self._nbest_size

        if nbest_size <= 0:
            nbest_size = 1

        if return_type == 'numpy':
            np = _load_numpy()

            def _encode_np(text):
                raw_buffers = self._processor._NBestEncodeAsBuffer(
                    text, nbest_size, add_bos, add_eos, reverse)
                return [np.frombuffer(buf, dtype=np.int32) for buf in raw_buffers]

            if isinstance(input, (list, tuple)):
                return [_encode_np(n) for n in input]
            return _encode_np(input)

        def _encode(text):
            if return_type is int:
                return self._processor._NBestEncodeAsIds(
                    text, nbest_size, add_bos, add_eos, reverse)
            if return_type is str or return_type is bytes:
                return_bytes = (return_type is bytes)
                return self._processor._NBestEncodeAsPieces(
                    text, nbest_size, add_bos, add_eos, reverse, emit_unk_piece, return_bytes)
            if return_type == 'serialized_proto':
                return self._processor._NBestEncodeAsSerializedProto(
                    text, nbest_size, add_bos, add_eos, reverse, emit_unk_piece)
            if return_type == 'proto':
                serialized = self._processor._NBestEncodeAsSerializedProto(
                    text, nbest_size, add_bos, add_eos, reverse, emit_unk_piece)
                return _to_nbest_spt(serialized)
            raise ValueError('unknown return_type={}'.format(return_type))

        if isinstance(input, (list, tuple)):
            return [_encode(n) for n in input]
        return _encode(input)

    def NBestEncode(self,
                    input,
                    add_bos=None,
                    add_eos=None,
                    reverse=None,
                    emit_unk_piece=None,
                    nbest_size=None,
                    return_type=None,
                    out_type=None):
        self._warn_nbest_deprecated()
        return self._NBestEncodeImpl(
            input=input,
            add_bos=add_bos,
            add_eos=add_eos,
            reverse=reverse,
            emit_unk_piece=emit_unk_piece,
            nbest_size=nbest_size,
            return_type=return_type,
            out_type=out_type,
        )

    def NBestEncodeAsPieces(self, input, nbest_size=None, **kwargs):
        self._warn_nbest_deprecated()
        return self._NBestEncodeImpl(input=input, nbest_size=nbest_size, return_type=str, **kwargs)

    def NBestEncodeAsIds(self, input, nbest_size=None, **kwargs):
        self._warn_nbest_deprecated()
        return self._NBestEncodeImpl(input=input, nbest_size=nbest_size, return_type=int, **kwargs)

    def NBestEncodeAsNumpy(self, input, nbest_size=None, **kwargs):
        self._warn_nbest_deprecated()
        return self._NBestEncodeImpl(input=input, nbest_size=nbest_size, return_type='numpy', **kwargs)

    def NBestEncodeAsProto(self, input, nbest_size=None, **kwargs):
        self._warn_nbest_deprecated()
        return self._NBestEncodeImpl(input=input, nbest_size=nbest_size, return_type='proto', **kwargs)

    def ParallelEncode(self,
                       input,
                       add_bos=None,
                       add_eos=None,
                       reverse=None,
                       emit_unk_piece=None,
                       chunk_len=None,
                       num_threads=None,
                       thread_pool=None,
                       return_type=None,
                       out_type=None):
        return_type = self._resolve_return_type(return_type, out_type)
        if add_bos is None:
            add_bos = self._add_bos
        if add_eos is None:
            add_eos = self._add_eos
        if reverse is None:
            reverse = self._reverse
        if emit_unk_piece is None:
            emit_unk_piece = self._emit_unk_piece
        if num_threads is None:
            num_threads = self._num_threads

        if num_threads is None or not isinstance(num_threads, int):
            raise TypeError('num_threads must be int')
        if chunk_len is None or not isinstance(chunk_len, int) or chunk_len <= 0:
            raise ValueError('chunk_len must be positive.')

        if return_type == 'numpy':
            np = _load_numpy()

            def _encode_np(text):
                buf = self._processor._ParallelEncodeAsBuffer(
                    text, chunk_len, num_threads, thread_pool, add_bos, add_eos, reverse)
                return np.frombuffer(buf, dtype=np.int32)

            if isinstance(input, (list, tuple)):
                return [_encode_np(n) for n in input]
            return _encode_np(input)

        def _encode(text):
            if return_type is int:
                return self._processor._ParallelEncodeAsIds(
                    text, chunk_len, num_threads, thread_pool, add_bos, add_eos, reverse)
            if return_type is str or return_type is bytes:
                return_bytes = (return_type is bytes)
                return self._processor._ParallelEncodeAsPieces(
                    text, chunk_len, num_threads, thread_pool, add_bos, add_eos, reverse, emit_unk_piece, return_bytes)
            if return_type == 'serialized_proto':
                return self._processor._ParallelEncodeAsSerializedProto(
                    text, chunk_len, num_threads, thread_pool, add_bos, add_eos, reverse, emit_unk_piece)
            if return_type == 'proto':
                serialized = self._processor._ParallelEncodeAsSerializedProto(
                    text, chunk_len, num_threads, thread_pool, add_bos, add_eos, reverse, emit_unk_piece)
                return _to_spt(serialized)
            raise ValueError('unknown return_type={}'.format(return_type))

        if isinstance(input, (list, tuple)):
            return [_encode(n) for n in input]
        return _encode(input)

    def ParallelEncodeAsPieces(self, input, **kwargs):
        return self.ParallelEncode(input=input, return_type=str, **kwargs)

    def ParallelEncodeAsIds(self, input, **kwargs):
        return self.ParallelEncode(input=input, return_type=int, **kwargs)

    def ParallelEncodeAsNumpy(self, input, **kwargs):
        return self.ParallelEncode(input=input, return_type='numpy', **kwargs)

    def ParallelEncodeAsProto(self, input, **kwargs):
        return self.ParallelEncode(input=input, return_type='proto', **kwargs)

    def Decode(self, input, return_type=None, out_type=None, num_threads=None, thread_pool=None, return_bytes=None):
        return_type = self._resolve_return_type(return_type, out_type, default=str)
        if return_bytes is not None and return_type != 'offset_mapping':
            raise ValueError("return_bytes is only supported when return_type='offset_mapping'")
        if num_threads is None:
            num_threads = self._num_threads
        if num_threads is None or not isinstance(num_threads, int):
            raise TypeError('num_threads must be int')

        return_bytes_val = bool(return_bytes) if return_type == 'offset_mapping' else False
        cpp_return_type = 'serialized_proto' if return_type == 'proto' else return_type
        raw_val = self._decode_raw(input, cpp_return_type, num_threads, thread_pool, return_bytes=return_bytes_val)

        if return_type == 'proto':
            if isinstance(raw_val, list):
                return [_to_spt(s) for s in raw_val]
            return _to_spt(raw_val)
        return raw_val

    def _decode_raw(self, input, return_type, num_threads, thread_pool, return_bytes=False):
        # Normalize empty input to an empty id sequence and fall through to the
        # regular dispatch below, so that the result comes from the C++ method
        # and is typed according to return_type (e.g. bytes for
        # return_type=bytes or 'serialized_proto'), matching non-empty inputs.
        if input is None:
            input = []
        elif isinstance(input, (str, bytes)) and len(input) == 0:
            input = []

        # Helper to determine if a sequence contains pieces (str/bytes)
        def _is_pieces(seq):
            if len(seq) == 0:
                return False
            if hasattr(seq, 'dtype'):  # NumPy array is never pieces
                return False
            return isinstance(seq[0], (str, bytes))

        # Normalize single element to single-element list
        is_single = not _is_sequence(input)
        if is_single:
            input = [input]

        # Determine if it is a batch
        if hasattr(input, 'ndim'):
            is_batch = input.ndim > 1
        else:
            is_batch = len(input) > 0 and _is_sequence(input[0])

        # Determine if input contains pieces (str/bytes).
        # An empty sequence (no ids / no pieces) is ambiguous, so for a batch we
        # infer the element type from the first non-empty inner sequence.
        # Without this, a piece batch that starts with an empty sentence (e.g.
        # produced by encoding an empty string) is mistaken for an id batch and
        # decode() fails with an unrelated TypeError.
        if is_batch:
            input_is_pieces = False
            for item in input:
                if _is_sequence(item) and len(item) > 0:
                    input_is_pieces = _is_pieces(item)
                    break
        else:
            input_is_pieces = _is_pieces(input)

        # Dispatch to the correct C++ method
        methods = _DECODE_DISPATCH.get((input_is_pieces, is_batch))
        if not methods or return_type not in methods:
            raise ValueError('unknown return_type={} or input type'.format(return_type))

        method_name = methods[return_type]
        method = getattr(self._processor, method_name)

        if return_type == 'offset_mapping':
            if is_batch:
                return method(input, num_threads, thread_pool, return_bytes)
            else:
                return method(input, return_bytes)
        else:
            if is_batch:
                return method(input, num_threads, thread_pool)
            else:
                return method(input)

    def DecodePieces(self, input, return_type=None, **kwargs):
        return self.Decode(input=input, return_type=return_type, **kwargs)

    def DecodeIds(self, input, return_type=None, **kwargs):
        return self.Decode(input=input, return_type=return_type, **kwargs)

    def DecodePiecesAsProto(self, input, **kwargs):
        return self.Decode(input=input, return_type='proto', **kwargs)

    def DecodeIdsAsProto(self, input, **kwargs):
        return self.Decode(input=input, return_type='proto', **kwargs)

    def Normalize(self, input, with_offsets=None):
        if isinstance(input, (list, tuple)):
            if with_offsets:
                return [self._processor._NormalizeWithOffsets(x) for x in input]
            return [self._processor._Normalize(x) for x in input]
        if with_offsets:
            return self._processor._NormalizeWithOffsets(input)
        return self._processor._Normalize(input)

    def GetPieceSize(self):
        return self._processor.GetPieceSize()

    def PieceToId(self, piece):
        return self._processor.PieceToId(piece)

    def IdToPiece(self, id):
        return self._processor.IdToPiece(id)

    def GetScore(self, id):
        return self._processor.GetScore(id)

    def IsUnknown(self, id):
        return self._processor.IsUnknown(id)

    def IsControl(self, id):
        return self._processor.IsControl(id)

    def IsUnused(self, id):
        return self._processor.IsUnused(id)

    def IsByte(self, id):
        return self._processor.IsByte(id)

    def unk_id(self):
        return self._processor.unk_id()

    def bos_id(self):
        return self._processor.bos_id()

    def eos_id(self):
        return self._processor.eos_id()

    def pad_id(self):
        return self._processor.pad_id()

    def serialized_model_proto(self):
        return self._processor.serialized_model_proto()

    def serialized_flatbuffer(self):
        return self._processor.serialized_flatbuffer()

    piece_size = GetPieceSize
    vocab_size = GetPieceSize

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_processor', None)
        state.pop('_flatbuffer_ref', None)
        state['model_proto'] = self.serialized_model_proto()
        return state

    def __setstate__(self, state):
        # Pickles written by older versions hold only the serialized model.
        if not isinstance(state, dict):
            state = {'model_proto': state}
        else:
            state = state.copy()
        state.pop('_flatbuffer_ref', None)
        SentencePieceProcessor.__init__(self)
        self.LoadFromSerializedProto(state.pop('model_proto'))
        self.__dict__.update(state)

    def __len__(self):
        return self.GetPieceSize()

    def __getitem__(self, piece):
        return self.PieceToId(piece)


class _LogStream:
    def __init__(self, ostream=None):
        self.ostream = ostream
        if self.ostream is not None:
            # The C++ code logs to file descriptor 2. Do not ask sys.stderr for
            # it: Jupyter and pytest replace sys.stderr, and the fileno() of the
            # replacement raises or returns another descriptor.
            self.orig_stream_fileno = 2

    def __enter__(self):
        if self.ostream is not None:
            ostream_fileno = self.ostream.fileno()
            self.orig_stream_dup = os.dup(self.orig_stream_fileno)
            try:
                os.dup2(ostream_fileno, self.orig_stream_fileno)
            except Exception:
                os.close(self.orig_stream_dup)
                raise

    def __exit__(self, type, value, traceback):
        if self.ostream is not None:
            os.dup2(self.orig_stream_dup, self.orig_stream_fileno)
            os.close(self.orig_stream_dup)
            self.ostream.flush()


class SentencePieceTrainer:
    @staticmethod
    def _Train(arg=None, **kwargs):
        if arg is not None:
            if not isinstance(arg, str):
                raise TypeError(f'arg must be a str, got {type(arg).__name__}')
            if kwargs:
                raise ValueError(
                    'keyword arguments cannot be combined with an argument string: '
                    + ', '.join(kwargs))
            return _sentencepiece.SentencePieceTrainer._TrainFromString(arg)

        def _encode(value):
            if isinstance(value, (list, tuple)):
                f = io.StringIO()
                writer = csv.writer(f, lineterminator='')
                writer.writerow([str(v) for v in value])
                return f.getvalue()
            else:
                return str(value)

        sentence_iterator = None
        pretokenizer = None
        allow_inconsistent_pretokenization = False
        model_writer = None
        normalizer = None
        new_kwargs = {}
        for key, value in kwargs.items():
            if key in ['sentence_iterator', 'sentence_reader']:
                sentence_iterator = value
            elif key == 'pretokenizer':
                pretokenizer = value
            elif key == 'allow_inconsistent_pretokenization':
                allow_inconsistent_pretokenization = bool(value)
            elif key in ['model_writer']:
                model_writer = value
            elif key in ['normalizer']:
                normalizer = value
            else:
                new_kwargs[key] = _encode(value)

        if normalizer:
            new_kwargs['_serialized_normalizer_spec'] = normalizer.serialized_normalizer_spec()

        res = _sentencepiece.SentencePieceTrainer._TrainFromMap(
            new_kwargs,
            sentence_iterator=sentence_iterator,
            pretokenizer=pretokenizer,
            allow_inconsistent_pretokenization=allow_inconsistent_pretokenization,
            return_model_proto=(model_writer is not None)
        )
        if model_writer and res is not None:
            model_writer.write(res)
            return None
        return None

    @staticmethod
    def Train(arg=None, logstream=None, **kwargs):
        with _LogStream(ostream=logstream):
            return SentencePieceTrainer._Train(arg=arg, **kwargs)


class SentencePieceNormalizer:
    def __init__(self,
                 model_file=None,
                 model_proto=None,
                 normalizer_spec=None,
                 rule_tsv=None,
                 rule_name=None,
                 norm_map=None,
                 add_dummy_prefix=None,
                 escape_whitespaces=None,
                 remove_extra_whitespaces=None):
        self._normalizer = _sentencepiece.SentencePieceNormalizer()

        if model_file:
            self._normalizer.LoadFromFile(os.fsdecode(os.fspath(model_file)))
        elif model_proto:
            self._normalizer.LoadFromSerializedProto(_serialize(model_proto))
        elif normalizer_spec:
            self._normalizer.LoadFromSerializedNormalizerSpec(
                _serialize(normalizer_spec))
        elif rule_tsv:
            self._normalizer.LoadFromRuleTSV(os.fsdecode(os.fspath(rule_tsv)))
        elif rule_name:
            self._normalizer.LoadFromRuleName(rule_name)
        elif norm_map:
            self._normalizer.LoadFromMap(norm_map)
        else:
            raise ValueError('no model is specified')

        # Only override flags the caller actually passed. Defaults used to be
        # False and always clobbered values loaded from model/spec (#1334).
        if add_dummy_prefix is not None:
            self._normalizer._SetProtoField('add_dummy_prefix', add_dummy_prefix)
        if escape_whitespaces is not None:
            self._normalizer._SetProtoField('escape_whitespaces', escape_whitespaces)
        if remove_extra_whitespaces is not None:
            self._normalizer._SetProtoField('remove_extra_whitespaces',
                                           remove_extra_whitespaces)

    def Decompile(self):
        return self._normalizer.Decompile()

    def serialized_model_proto(self):
        return self._normalizer.serialized_model_proto()

    def serialized_normalizer_spec(self):
        return self._normalizer.serialized_normalizer_spec()

    def Normalize(self, input, with_offsets=None):
        if isinstance(input, (list, tuple)):
            if with_offsets:
                return [self._normalizer._NormalizeWithOffsets(x) for x in input]
            return [self._normalizer._Normalize(x) for x in input]
        if with_offsets:
            return self._normalizer._NormalizeWithOffsets(input)
        return self._normalizer._Normalize(input)

    def __getstate__(self):
        return self._normalizer.serialized_model_proto()

    def __setstate__(self, serialized_model_proto):
        self._normalizer = _sentencepiece.SentencePieceNormalizer()
        self._normalizer.LoadFromSerializedProto(serialized_model_proto)


# Helpers for snake_case aliases
def _add_snake_case(classname):
    import re
    snake_map = {}
    for k, v in classname.__dict__.items():
        if re.match(r'^[A-Z]+', k):
            snake = re.sub(r'(?<!^)(?=[A-Z])', '_', k).lower().replace('n_best', 'nbest')
            snake_map[snake] = v
    for k, v in snake_map.items():
        setattr(classname, k, v)


# Apply aliases and snake_case on classes
SentencePieceProcessor.Tokenize = SentencePieceProcessor.Encode
SentencePieceProcessor.Detokenize = SentencePieceProcessor.Decode

_add_snake_case(SentencePieceProcessor)
_add_snake_case(SentencePieceTrainer)
_add_snake_case(SentencePieceNormalizer)

# Global variables and initialization
from ._version import __version__

try:
    SetDataDir(os.path.join(str(importlib.resources.files('sentencepiece')), 'package_data'))
except Exception:
    pass

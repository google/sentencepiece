import os
import unittest
import sentencepiece as spm

try:
    import numpy as np
    has_numpy = True
except ImportError:
    has_numpy = False

@unittest.skipIf(not has_numpy, "numpy is not installed")
class TestNumpyIntegration(unittest.TestCase):
    def setUp(self):
        self.model_path = os.path.join(os.path.dirname(__file__), 'botchan_en_unigram_1000.model')
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)

    def test_encode_numpy_single(self):
        text = "This is a test sentence."
        
        # Standard list output
        ids_list = self.sp.encode(text, return_type=int)
        self.assertIsInstance(ids_list, list)
        self.assertTrue(all(isinstance(x, int) for x in ids_list))
        
        # NumPy output
        ids_np = self.sp.encode(text, return_type='numpy')
        self.assertIsInstance(ids_np, np.ndarray)
        self.assertEqual(ids_np.dtype, np.int32)
        self.assertEqual(ids_np.ndim, 1)
        
        # Check values match
        self.assertEqual(ids_np.tolist(), ids_list)
        
        # Check read-only
        with self.assertRaises(ValueError):
            ids_np[0] = 999

    def test_encode_numpy_batch(self):
        texts = ["Hello world", "This is another test."]
        
        # Standard list output
        ids_list = self.sp.encode(texts, return_type=int)
        
        # NumPy output
        ids_np_list = self.sp.encode(texts, return_type='numpy')
        self.assertIsInstance(ids_np_list, list)
        self.assertEqual(len(ids_np_list), len(texts))
        
        for ids_np, ids_l in zip(ids_np_list, ids_list):
            self.assertIsInstance(ids_np, np.ndarray)
            self.assertEqual(ids_np.dtype, np.int32)
            self.assertEqual(ids_np.tolist(), ids_l)
            # Check read-only
            with self.assertRaises(ValueError):
                ids_np[0] = 999

    def test_return_type_validation_and_compat(self):
        text = "This is a test sentence."
        
        # Verify return_type='numpy' works
        ids_np = self.sp.encode(text, return_type='numpy')
        self.assertIsInstance(ids_np, np.ndarray)
        
        # Verify out_type='numpy' works as alias
        ids_np_alias = self.sp.encode(text, out_type='numpy')
        self.assertIsInstance(ids_np_alias, np.ndarray)
        self.assertEqual(ids_np.tolist(), ids_np_alias.tolist())

        # Verify passing both raises ValueError
        with self.assertRaises(ValueError):
            self.sp.encode(text, return_type='numpy', out_type='numpy')
            
        with self.assertRaises(ValueError):
            self.sp.encode(text, return_type='numpy', out_type=int)
            
        # Verify invalid return_type raises ValueError
        with self.assertRaises(ValueError):
            self.sp.encode(text, return_type='invalid_type')

    def test_decode_numpy_single_32(self):
        text = "This is a test sentence."
        ids_np = self.sp.encode(text, return_type='numpy')
        
        # Decode from np.int32 array
        self.assertEqual(ids_np.dtype, np.int32)
        decoded = self.sp.decode(ids_np)
        self.assertEqual(decoded, text)

    def test_decode_numpy_single_64(self):
        text = "This is a test sentence."
        ids_list = self.sp.encode(text, return_type=int)
        
        # Create np.int64 array (default on many platforms for np.array)
        ids_np64 = np.array(ids_list, dtype=np.int64)
        self.assertEqual(ids_np64.dtype, np.int64)
        
        # Decode from np.int64 array (should trigger safe downcast in C++)
        decoded = self.sp.decode(ids_np64)
        self.assertEqual(decoded, text)

    def test_decode_numpy_batch_list(self):
        texts = ["Hello world", "This is another test."]
        ids_np_list = self.sp.encode(texts, return_type='numpy')
        
        # Decode from list of numpy arrays
        decoded = self.sp.decode(ids_np_list)
        self.assertEqual(decoded, texts)

    def test_decode_numpy_batch_2d(self):
        # To test 2D array, we need sequences of same length (or pad them).
        # We can just encode same text twice to get same length.
        text = "Hello world"
        ids = self.sp.encode(text, return_type=int)
        
        # Create 2D array
        ids_2d = np.array([ids, ids], dtype=np.int32)
        self.assertEqual(ids_2d.ndim, 2)
        
        decoded = self.sp.decode(ids_2d)
        self.assertEqual(decoded, [text, text])

        # Test 2D array with int64
        ids_2d_64 = np.array([ids, ids], dtype=np.int64)
        decoded_64 = self.sp.decode(ids_2d_64)
        self.assertEqual(decoded_64, [text, text])

    def test_decode_numpy_non_contiguous(self):
        text = "This is a test sentence."
        ids = self.sp.encode(text, return_type=int)

        for dtype in (np.int32, np.int64):
            arr = np.array(ids, dtype=dtype)

            # Reversed view: negative stride, data pointer at the last element.
            reversed_view = arr[::-1]
            self.assertFalse(reversed_view.flags['C_CONTIGUOUS'])
            self.assertEqual(self.sp.decode(reversed_view),
                             self.sp.decode(list(ids[::-1])))

            # Strided slice: stride larger than itemsize.
            strided = arr[::2]
            self.assertFalse(strided.flags['C_CONTIGUOUS'])
            self.assertEqual(self.sp.decode(strided),
                             self.sp.decode(list(ids[::2])))

    def test_decode_numpy_invalid_types(self):
        # Float array should fail
        ids_float = np.array([1.0, 2.0], dtype=np.float32)
        with self.assertRaises(TypeError):
            self.sp.decode(ids_float)

        # 3D array should fail
        ids_3d = np.array([[[1]]], dtype=np.int32)
        with self.assertRaises(TypeError):
            self.sp.decode(ids_3d)

    def test_parallel_encode_numpy(self):
        text = "This is a test sentence for parallel encode."
        
        # Single input
        ids_list = self.sp.ParallelEncode(text, return_type=int, chunk_len=5, num_threads=2)
        ids_np = self.sp.ParallelEncode(text, return_type='numpy', chunk_len=5, num_threads=2)
        self.assertIsInstance(ids_np, np.ndarray)
        self.assertEqual(ids_np.dtype, np.int32)
        self.assertEqual(ids_np.tolist(), ids_list)

        # Batch input
        texts = ["Hello world", "This is another test."]
        ids_list_batch = self.sp.ParallelEncode(texts, return_type=int, chunk_len=5, num_threads=2)
        ids_np_batch = self.sp.ParallelEncode(texts, return_type='numpy', chunk_len=5, num_threads=2)
        self.assertIsInstance(ids_np_batch, list)
        self.assertEqual(len(ids_np_batch), len(texts))
        for ids_n, ids_l in zip(ids_np_batch, ids_list_batch):
            self.assertIsInstance(ids_n, np.ndarray)
            self.assertEqual(ids_n.dtype, np.int32)
            self.assertEqual(ids_n.tolist(), ids_l)

    def test_nbest_encode_numpy(self):
        text = "This is a test sentence."
        
        # Single input (returns list of np.ndarray)
        nbest_list = self.sp.NBestEncode(text, return_type=int, nbest_size=5)
        nbest_np = self.sp.NBestEncode(text, return_type='numpy', nbest_size=5)
        self.assertIsInstance(nbest_np, list)
        self.assertEqual(len(nbest_np), 5)
        for ids_n, ids_l in zip(nbest_np, nbest_list):
            self.assertIsInstance(ids_n, np.ndarray)
            self.assertEqual(ids_n.dtype, np.int32)
            self.assertEqual(ids_n.tolist(), ids_l)

        # Batch input (returns list of list of np.ndarray)
        texts = ["Hello world", "This is another test."]
        nbest_list_batch = self.sp.NBestEncode(texts, return_type=int, nbest_size=5)
        nbest_np_batch = self.sp.NBestEncode(texts, return_type='numpy', nbest_size=5)
        self.assertIsInstance(nbest_np_batch, list)
        self.assertEqual(len(nbest_np_batch), len(texts))
        for nbest_n, nbest_l in zip(nbest_np_batch, nbest_list_batch):
            self.assertIsInstance(nbest_n, list)
            self.assertEqual(len(nbest_n), 5)
            for ids_n, ids_l in zip(nbest_n, nbest_l):
                self.assertIsInstance(ids_n, np.ndarray)
                self.assertEqual(ids_n.dtype, np.int32)
                self.assertEqual(ids_n.tolist(), ids_l)

    def test_numpy_memory_safety(self):
        # Create a processor local to this scope
        local_sp = spm.SentencePieceProcessor(model_file=self.model_path)
        ids_np = local_sp.encode("Hello world", return_type='numpy')
        
        # Verify base object is present
        self.assertIsNotNone(ids_np.base)
        # Verify it is our custom VectorBuffer inside memoryview
        self.assertEqual(type(ids_np.base.obj).__name__, "VectorBuffer")
        
        # Verify that memory addresses match (zero-copy verification)
        np_address = ids_np.__array_interface__['data'][0]
        cpp_address = ids_np.base.obj.data_address()
        self.assertEqual(np_address, cpp_address)
        
        # Delete processor
        del local_sp
        
        # Force garbage collection
        import gc
        gc.collect()
        
        # Access the array values. Should not segfault!
        self.assertEqual(ids_np.tolist(), self.sp.encode("Hello world", return_type=int))

    def test_numpy_empty_input(self):
        # Empty string encode
        empty_np = self.sp.encode("", return_type='numpy')
        self.assertIsInstance(empty_np, np.ndarray)
        self.assertEqual(len(empty_np), 0)
        
        # Empty array decode
        decoded = self.sp.decode(np.array([], dtype=np.int32))
        self.assertEqual(decoded, "")

    def test_decode_invalid_ids_numpy(self):
        # kOutOfRange should map to IndexError for numpy inputs
        with self.assertRaises(IndexError):
            self.sp.decode(np.array([10000], dtype=np.int32))
        with self.assertRaises(IndexError):
            self.sp.decode(np.array([0, 10000], dtype=np.int32))
        with self.assertRaises(IndexError):
            self.sp.decode([np.array([10000], dtype=np.int32)])

    def test_decode_numpy_batch_mixed(self):
        texts = ["Hello world", "This is another test."]
        ids_list = self.sp.encode(texts, return_type=int)
        
        # Mix of read-only and writable numpy arrays in a list
        arr1 = np.array(ids_list[0], dtype=np.int32)
        arr1.flags.writeable = False
        arr2 = np.array(ids_list[1], dtype=np.int32)
        
        decoded = self.sp.decode([arr1, arr2])
        self.assertEqual(decoded, texts)

    def test_native_batch_id_to_piece_numpy(self):
        vocab_size = self.sp.vocab_size()
        # Batch valid (numpy)
        ids = np.array([0, 1, 2], dtype=np.int32)
        pieces = self.sp.IdToPiece(ids)
        self.assertIsInstance(pieces, list)
        self.assertEqual(len(pieces), len(ids))
        for i, p in zip(ids, pieces):
            self.assertEqual(p, self.sp.IdToPiece(int(i)))

        # Invalid ID in numpy array
        with self.assertRaises(IndexError):
            self.sp.IdToPiece(np.array([0, -1], dtype=np.int32))
        with self.assertRaises(IndexError):
            self.sp.IdToPiece(np.array([0, vocab_size], dtype=np.int32))

    def test_native_batch_other_id_methods_numpy(self):
        vocab_size = self.sp.vocab_size()
        methods = [
            self.sp.GetScore,
            self.sp.IsUnknown,
            self.sp.IsControl,
            self.sp.IsUnused,
            self.sp.IsByte
        ]
        for method in methods:
            # Batch valid (numpy)
            res_numpy = method(np.array([0, 1], dtype=np.int32))
            self.assertIsInstance(res_numpy, list)
            self.assertEqual(len(res_numpy), 2)
            
            # Batch invalid (numpy)
            with self.assertRaises(IndexError):
                method(np.array([0, -1], dtype=np.int32))
            with self.assertRaises(IndexError):
                method(np.array([0, vocab_size], dtype=np.int32))

    def test_decode_non_native_endian_numpy(self):
        text = "Hello world! This is a test."
        ids = self.sp.encode(text, return_type=int)
        expected_pieces = self.sp.IdToPiece(ids)

        for order in ("<", ">"):
            for base in ("i2", "u2", "i4", "u4", "i8", "u8"):
                dt = np.dtype(order + base)
                arr = np.array(ids, dtype=dt)
                self.assertEqual(self.sp.decode(arr), text)
                self.assertEqual(self.sp.IdToPiece(arr), expected_pieces)

                # Read-only array (guards the zero-copy i4 path)
                ro = arr.copy()
                ro.flags.writeable = False
                self.assertEqual(self.sp.decode(ro), text)
                self.assertEqual(self.sp.IdToPiece(ro), expected_pieces)

                # Strided and reversed (negative-stride) slices
                padded = np.zeros(len(ids) * 2, dtype=dt)
                padded[::2] = arr
                self.assertEqual(self.sp.decode(padded[::2]), text)
                self.assertEqual(
                    self.sp.decode(arr[::-1]), self.sp.decode(ids[::-1])
                )

                # Empty non-native-endian array
                self.assertEqual(self.sp.decode(np.array([], dtype=dt)), "")

                # memoryview over non-native-endian array (single and batch)
                mv = memoryview(arr)
                self.assertEqual(self.sp.decode(mv), text)
                self.assertEqual(self.sp.decode([mv]), [text])
                self.assertEqual(self.sp.IdToPiece(mv), expected_pieces)

                # 2D batch
                batch = np.array([ids, ids], dtype=dt)
                self.assertEqual(self.sp.decode(batch), [text, text])

            # Negative and out-of-range non-native-endian IDs (including values
            # that would wrap mod 2^32 to valid IDs) still raise IndexError
            for bad_dt in (order + "i2", order + "i4", order + "i8"):
                with self.assertRaises(IndexError):
                    self.sp.decode(np.array([-1], dtype=bad_dt))
            for bad_dt in (order + "u4", order + "u8"):
                with self.assertRaises(IndexError):
                    self.sp.decode(
                        np.array([self.sp.vocab_size()], dtype=bad_dt)
                    )
            with self.assertRaises(IndexError):
                self.sp.decode(np.array([0x80000000], dtype=order + "u4"))
            with self.assertRaises(IndexError):
                self.sp.decode(np.array([1 << 32], dtype=order + "u8"))
            with self.assertRaises(IndexError):
                self.sp.decode(np.array([1 << 32], dtype=order + "i8"))
            with self.assertRaises(IndexError):
                self.sp.decode(np.array([-(1 << 32)], dtype=order + "i8"))

        # Multi-field structured dtype must be rejected as non-scalar
        struct_arr = np.array([(1, 2)], dtype=[("a", ">i2"), ("b", ">i2")])
        with self.assertRaises(TypeError):
            self.sp.decode(struct_arr)

if __name__ == '__main__':
    unittest.main()

import io
import unittest
from log_archive import emit_archive, decode_archive


class TransferTests(unittest.TestCase):
    def encoded(self, data):
        out = io.StringIO()
        emit_archive(data, emit=lambda line, **kw: print('platform-prefix '+line, file=out))
        return out.getvalue()

    def test_roundtrip_multichunk_binary(self):
        data = bytes(range(256))*1000
        self.assertEqual(decode_archive(self.encoded(data))[0], data)

    def test_missing_chunk_rejected(self):
        text = self.encoded(b'x'*9000)
        text = '\n'.join(x for x in text.splitlines() if '"i": 1,' not in x)
        with self.assertRaises(ValueError):
            decode_archive(text)

    def test_truncated_log_rejected(self):
        text = self.encoded(b'abc').split('EVAL_ARCHIVE_END')[0]
        with self.assertRaises(ValueError):
            decode_archive(text)

    def test_digest_corruption_rejected(self):
        text = self.encoded(b'abc').replace('YWJj', 'ZGVm')
        with self.assertRaises(ValueError):
            decode_archive(text)


if __name__ == '__main__':
    unittest.main()
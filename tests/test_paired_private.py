"""CPU-only checks for private Flux checkpoint delivery; no live network or GPU."""
import io
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run3_eval_bundle'))
import paired


class PrivateDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.root = Path('/workspace')
        cls.mount = 'run3-straight-new172-results'
        if not (cls.root / 'run3-straight-baseline-results/model_final.pt').exists():
            raise unittest.SkipTest('Private checkpoint fixtures are intentionally not in Git')
        cls.output = cls.root / ('run3-paired-private-cpu-tests-' + uuid.uuid4().hex[:8])
        cls.output.mkdir(exist_ok=False)
        cls.baseline = (cls.root / 'run3-straight-baseline-results/model_final.pt').read_bytes()

    def url(self, host='limx-gradmotion.oss-cn-beijing.aliyuncs.com', expires=None):
        expires = expires or int(time.time() + 7200)
        return f'https://{host}/fake-test-object.pt?OSSAccessKeyId=FAKE&Expires={expires}&Signature=FAKE'

    def stage(self, url, destination, mount=None):
        return paired.stage_private_inputs(self.root, mount or self.mount, url, self.output / destination)

    def test_private_delivery_hashes_and_actors(self):
        response = io.BytesIO(self.baseline)
        response.status = 200
        with patch.object(paired.urllib.request, 'build_opener') as opener:
            opener.return_value.open.return_value = response
            paths = self.stage(self.url(), 'success')
        self.assertEqual(set(paths), {'baseline', 'yaw_tight'})
        for variant, path in paths.items():
            self.assertEqual(paired.digest(path), paired.MODELS[variant]['sha256'])

    def test_wrong_host_rejected_before_network(self):
        with patch.object(paired.urllib.request, 'build_opener') as opener:
            with self.assertRaises(ValueError):
                self.stage(self.url(host='example.com'), 'bad-host')
            opener.assert_not_called()

    def test_expired_grant_rejected(self):
        with self.assertRaises(ValueError):
            self.stage(self.url(expires=int(time.time()) - 1), 'expired')

    def test_unexpected_query_rejected(self):
        with self.assertRaises(ValueError):
            self.stage(self.url() + '&unexpected=1', 'query')

    def test_missing_mount_rejected(self):
        with self.assertRaises(ValueError):
            self.stage(self.url(), 'mount', mount='definitely-missing-paired-checkpoint-mount')

    def test_network_failure_does_not_expose_url(self):
        with patch.object(paired.urllib.request, 'build_opener') as opener:
            opener.return_value.open.side_effect = RuntimeError('contains ' + self.url())
            with self.assertRaises(RuntimeError) as error:
                self.stage(self.url(), 'network-failure')
        self.assertNotIn('Signature', str(error.exception))
        self.assertNotIn('https:', str(error.exception))

    def test_corrupt_download_rejected(self):
        response = io.BytesIO(b'not-the-trusted-model')
        response.status = 200
        with patch.object(paired.urllib.request, 'build_opener') as opener:
            opener.return_value.open.return_value = response
            with self.assertRaises(ValueError):
                self.stage(self.url(), 'corrupt')


if __name__ == '__main__':
    unittest.main()
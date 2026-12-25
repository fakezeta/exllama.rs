import tempfile
import unittest
from pathlib import Path

from qwen35_cupti_summary import load_trace


class CuptiSummaryTest(unittest.TestCase):
    def test_activity_counts_and_complete_summary(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'trace.tsv'
            path.write_text('kernel\t10\t20\t1\t1\t1\t32\t1\t1\tgemv\n'
                            'api\t11\t15\tdriver\tcuLaunchKernel\n'
                            'memory\t12\t1\t3\t4096\t1\n'
                            'summary\tdropped\t0\tcallback_error\t0\n', encoding='utf-8')
            kernels, apis, memory = load_trace(path)
            self.assertEqual(kernels['gemv'], [1, 10])
            self.assertEqual(apis[('driver', 'cuLaunchKernel')], [1, 4])
            self.assertEqual(memory[(1, 3, 1)], 1)

    def test_dropped_or_empty_activity_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'trace.tsv'
            path.write_text('summary\tdropped\t1\tcallback_error\t0\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_trace(path)


if __name__ == '__main__':
    unittest.main()

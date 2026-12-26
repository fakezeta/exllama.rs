import unittest
from qwen35_exact_mtp_summary import first_differences


def row(ids, logprob=-0.1, reason='length'):
    return {'ids':ids,'reason':reason,'logprobs':[{'token_id':token,'logprob':logprob} for token in ids]}


class ExactMtpSummaryTest(unittest.TestCase):
    def test_equal_and_first_id_difference(self):
        self.assertEqual(first_differences([row([1,2])],[row([1,2])]),[])
        self.assertEqual(first_differences([row([1,2])],[row([1,3])]),[(0,'ids',1)])

    def test_logprobs_and_finish_reason(self):
        self.assertEqual(first_differences([row([1])],[row([1],-0.2)]),[(0,'logprobs',0)])
        self.assertEqual(first_differences([row([1])],[row([1],reason='stop')]),[(0,'reason',None)])

    def test_count_mismatch(self):
        with self.assertRaises(ValueError):
            first_differences([row([1])],[])


if __name__ == '__main__':
    unittest.main()

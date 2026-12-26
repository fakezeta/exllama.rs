import unittest
from qwen35_mcg_head_promotion_summary import first_difference


def row(ids, alternatives=(), reason='length'):
    return {'ids':ids,'reason':reason,'logprobs':[{'logprob':-0.1,'top_logprobs':[
        {'token_id':token,'logprob':logprob} for token,logprob in alternatives]} for _ in ids]}


class PromotionSummaryTest(unittest.TestCase):
    def test_equal_and_finish_reason(self):
        self.assertIsNone(first_difference(row([1]),row([1])))
        self.assertEqual(first_difference(row([1]),row([1],reason='stop'))['kind'],'finish_reason')

    def test_near_separated_and_unlisted(self):
        for logprob,kind in [(-0.14,'near'),(-0.3,'separated')]:
            diff=first_difference(row([1],[(2,logprob)]),row([2]))
            self.assertEqual(diff['kind'],kind)
        self.assertEqual(first_difference(row([1]),row([2]))['kind'],'unknown')

    def test_length(self):
        self.assertEqual(first_difference(row([1,2]),row([1]))['kind'],'length')


if __name__ == '__main__':
    unittest.main()

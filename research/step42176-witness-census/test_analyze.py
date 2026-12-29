import unittest
from analyze import occurrences, pack, category

class AccountingTests(unittest.TestCase):
    def test_occurrences_non_overlapping(self):
        self.assertEqual(list(occurrences(b'aaaaa',b'aa')),[0,2])
        self.assertEqual(list(occurrences(b'abc',b'xy')),[])
    def test_native_capacity_and_padding(self):
        self.assertEqual(pack([8,8,4],4),(2,20))
        with self.assertRaises(ValueError):pack([32],4)
    def test_range_parent_attribution(self):
        row={'source_tags':['range-prepared-source-v1'],'range':{'owner':'a'}}
        self.assertEqual(category(row,{'a':['rescale-forward-witness-v1','remainder']}),('range_bit','rescale-forward-witness-v1/remainder'))
    def test_virtual_bits_are_range(self):
        self.assertEqual(category({'source_tags':['range-bit-source-v1'],'range':None},{})[0],'range_bit')
if __name__=='__main__':unittest.main()

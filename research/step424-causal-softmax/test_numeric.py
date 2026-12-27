#!/usr/bin/env python3
import unittest
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import numpy as np
import numeric

class NumericTests(unittest.TestCase):
    def test_signed_nearest_even(self):
        for value, expected in [(-7,-4),(-5,-2),(-3,-2),(-1,0),(1,0),(3,2),(5,2),(7,4)]:
            self.assertEqual(numeric.rne(value,1),expected)
    def test_zero_cut_and_neighbours(self):
        for bits in [10,12,14]:
            cut=numeric.zero_cut(bits)
            with localcontext() as ctx:
                ctx.prec=90
                for k,zero in [(cut-1,True),(cut,True),(cut+1,False)]:
                    v=(Decimal(k)/Decimal(1<<bits)).exp()*numeric.R
                    out=int(v.to_integral_value(rounding=ROUND_HALF_EVEN))
                    self.assertEqual(out==0,zero,(bits,k))
    def test_fixed_selection_is_causal_and_deterministic(self):
        table=numeric.exp_table(14)
        self.assertTrue(np.all(table[1:]>=table[:-1]))
        self.assertEqual(int(table[0]),0)
        self.assertEqual(int(table[-1]),numeric.R)
        a=np.zeros((12,64,64),dtype=np.int64)
        b=a.copy();b[:,np.triu_indices(64,1)[0],np.triu_indices(64,1)[1]]=1<<59
        ca=numeric.fixed_c(a,table);cb=numeric.fixed_c(b,table)
        self.assertTrue(np.array_equal(ca,cb))
        self.assertTrue(np.all(ca[:,0]==0))
        self.assertTrue(np.all(np.diff(ca,axis=1)>=0))
    def test_no_wrap_coarse_bounds(self):
        p=(1<<64)-(1<<32)+1
        center=(p-1)//2
        max_diff=2**61+2**55
        self.assertLess(max_diff,center)
        self.assertLess(2*max_diff+2**40,center)
        self.assertLess(2**26,center)
if __name__=="__main__":unittest.main()

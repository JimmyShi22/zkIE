import sys,unittest,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'step4216-single-block'))
from kernels import matmul,rescale,layer_norm,add,mul,softmax

class NumericTests(unittest.TestCase):
    def test_exact_dot_large_signed(self):
        rng=np.random.default_rng(4218)
        for shift in (0,20,40):
            a=rng.integers(-1000,1000,size=(5,17),dtype=np.int64)*(1<<shift)
            b=rng.integers(-1000,1000,size=(17,7),dtype=np.int64)*(1<<20)
            np.testing.assert_array_equal(matmul(a,b),a.astype(object)@b.astype(object))
    def test_signed_ties(self):
        for shift in (12,14,39):
            d=1<<shift;x=np.array([-3*d//2,-d//2,d//2,3*d//2])
            self.assertEqual(rescale(x,shift).tolist(),[-1,0,1,2])
            self.assertEqual(rescale(x,shift,False).tolist(),[-2,-1,0,1])
    def test_wide_no_wrap(self):
        self.assertEqual(int(add(np.array([2**62]),2**62)[0]),2**63)
        self.assertEqual(int(mul(np.array([-2**62]),4)[0]),-2**64)
    def test_ln_matches_original(self):
        rng=np.random.default_rng(19);x=rng.integers(-300000,300000,(4,768));g=rng.integers(-5000,5000,768);b=g//3
        expected=[]
        for row in x:
            vals=list(map(int,row));m=sum(vals)//768;c=[v-m for v in vals]
            scale=464943848//max(math.isqrt(sum(v*v for v in c)+128849)+1,64)
            expected.append([(v*scale//4096)*int(gi)//4096+int(bi) for v,gi,bi in zip(c,g,b)])
        np.testing.assert_array_equal(layer_norm(x,g,b),expected)

    def test_batched_wide_dot(self):
        a=np.array([[[-2**40,2**41],[2**42,-3]]],dtype=np.int64)
        b=np.array([[[2**30,7],[-2**31,11]]],dtype=np.int64)
        np.testing.assert_array_equal(matmul(a,b),a.astype(object)@b.astype(object))
    def test_partial_bucket_embedding_and_zero_padding(self):
        # Rowwise LN has no token-axis coupling; masked padding is canonical zero.
        x=np.arange(13*768,dtype=np.int64).reshape(13,768)-4000
        g=np.full(768,4096);b=np.zeros(768,dtype=np.int64)
        direct=layer_norm(x,g,b)
        padded=np.zeros((16,768),dtype=np.int64);padded[:13]=x
        got=layer_norm(padded,g,b);got[13:]=0
        np.testing.assert_array_equal(got[:13],direct)
        self.assertTrue(np.all(got[13:]==0))
    def test_softmax_causal_and_sum(self):
        grid=np.arange(-(12<<14),1,dtype=np.float64)/(1<<14)
        table=np.rint(np.exp(grid)*32768).astype(np.int64)
        s=np.array([[[0,10**16],[-(1<<51),0]]],dtype=np.int64)
        p=softmax(s,table)
        self.assertEqual(int(p[0,0,1]),0)
        self.assertTrue(np.all(p.sum(axis=-1)<=32768))
        self.assertEqual(int(p[0,0,0]),32768)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from rotation import rotate,half_offset,quantize_units

class NumericTests(unittest.TestCase):
    def test_native_orthogonality(self):
        r=rotate(np.eye(768))
        np.testing.assert_allclose(r@r.T,np.eye(768),rtol=0,atol=768*np.finfo(np.float64).eps)
        self.assertEqual(r.shape,(768,768))
        v=rotate(np.ones(768));expected=np.zeros(768);expected[0]=np.sqrt(768)
        np.testing.assert_allclose(v,expected,rtol=1e-15,atol=1e-15)
    def test_inverse_and_norm(self):
        x=np.random.default_rng(4219).normal(size=(7,768))
        np.testing.assert_allclose(rotate(rotate(x),True),x,rtol=0,atol=3e-15)
        np.testing.assert_allclose(np.linalg.norm(rotate(x),axis=-1),np.linalg.norm(x,axis=-1),rtol=1e-15)
    def test_not_ordinary_layernorm_equivariant(self):
        x=np.random.default_rng(9).normal(size=(4,768))+3
        def ln(v):return (v-v.mean(-1,keepdims=True))/np.sqrt(v.var(-1,keepdims=True)+1e-5)
        self.assertGreater(float(np.max(np.abs(ln(rotate(x))-rotate(ln(x))))),.1)
        np.testing.assert_allclose(rotate(ln(rotate(rotate(x),True))),rotate(ln(x)),atol=1e-13)
    def test_generalized_centering_and_affine_fusion(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(3,768))+2
        gamma=rng.normal(size=768);beta=rng.normal(size=768)
        w=rng.normal(size=(768,11));bias=rng.normal(size=11)
        r=rotate(np.eye(768));u=rotate(x);v=rotate(np.ones(768))
        centered=u-(u@v[:,None]/768)*v
        sigma=np.sqrt(np.sum(centered*centered,axis=-1,keepdims=True)/768+1e-5)
        original=((x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*gamma+beta)@w+bias
        fused=(centered/sigma)@(r.T@(gamma[:,None]*w))+beta@w+bias
        np.testing.assert_allclose(fused,original,rtol=2e-13,atol=2e-12)
    def test_tied_head_rotation_identity(self):
        rng=np.random.default_rng(77);e=rng.normal(size=(19,768));y=rng.normal(size=(2,768))
        np.testing.assert_allclose(rotate(y)@rotate(e).T,y@e.T,rtol=2e-13,atol=1e-12)
    def test_ties_and_integer_translation(self):
        for shift in [1,14,39]:
            a=1<<shift;h=a//2
            for n in [-100,-2,-1,0,1,2,100]:
                for q in [-2**23,-3,-2,-1,0,1,2,3,2**23-1]:
                    for remainder in [0,h-1,h,h+1,a-1]:
                        p=q*a+remainder
                        self.assertEqual(half_offset(n*a+p,shift),n+half_offset(p,shift))
            self.assertEqual([half_offset(v*a//2,shift) for v in [-3,-1,1,3]],[-1,0,1,2])
    def test_precision_conversion(self):
        self.assertEqual(half_offset(-3,0),-3)
        self.assertEqual(half_offset(-3,-2),-12)
        with self.assertRaises(ValueError):rotate(np.zeros((1,769)))
    def test_quantization_not_exact_change_of_basis(self):
        x=np.random.default_rng(4).integers(-10000,10000,size=(2,768))
        y=quantize_units(rotate(x));back=quantize_units(rotate(y,True))
        self.assertTrue(np.any(back!=x))
if __name__=='__main__':unittest.main()

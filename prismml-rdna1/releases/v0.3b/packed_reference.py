"""Independent CPU model for the experimental two-lane packed-32 contract."""
import numpy as np


def packed32_reference(a, b, c, bk):
    # Input binary16 values are exact in float64. Simulate one round-to-half
    # per fused product+accumulator, then two float32 additions per group.
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    acc = np.asarray(c, dtype=np.float32).copy()
    k = a.shape[-1]
    assert b.shape[-2] == k and bk > 0 and k % bk == 0
    with np.errstate(over="ignore", invalid="ignore"):
        for tile in range(0, k, bk):
            for start in range(tile, tile + bk, 32):
                end = min(start + 32, tile + bk)
                p = [np.zeros_like(acc, dtype=np.float16) for _ in range(2)]
                for i in range(start, end):
                    lane = (i-start) % 2
                    p[lane] = (a[..., :, i, None] * b[..., None, i, :]
                               + p[lane].astype(np.float64)).astype(np.float16)
                partial = p[0].astype(np.float32) + p[1].astype(np.float32)
                acc = acc + partial
    return acc


def self_test():
    for k, bk in ((16,16),(32,32),(64,64),(128,32),(128,64)):
        a = np.full((2,3,k), .5, dtype=np.float16)
        b = np.full((2,k,4), .25, dtype=np.float16)
        c = np.full((2,3,4), .125, dtype=np.float32)
        assert np.all(packed32_reference(a,b,c,bk) == .125*k+.125)
        b[:, 1::2, :] *= -1
        assert np.array_equal(packed32_reference(a,b,c,bk), c)
    # Force group merge; 16 per lane exceed binary16 only after group boundary
    # if group reset is omitted. Each legal partial remains finite.
    a = np.full((1,1,64), 64, dtype=np.float16)
    b = np.full((1,64,1), 32, dtype=np.float16)
    c = np.zeros((1,1,1), dtype=np.float32)
    assert packed32_reference(a,b,c,64).item() == 131072
    a.fill(65504)
    b.fill(65504)
    assert np.isinf(packed32_reference(a,b,c,64)).all()
    # Verify a real rounding difference from FP32 on an exact-input example.
    a = np.ones((1,1,32),dtype=np.float16)
    b = np.full((1,32,1),2**-13,dtype=np.float16)
    b[:,0:2,:] = 1
    assert packed32_reference(a,b,c,32).item() == 2.0
    assert (a.astype(np.float64)@b.astype(np.float64)).item() > 2.0
    print("CPU PACKED32 REFERENCE: PASS")


if __name__ == "__main__":
    self_test()

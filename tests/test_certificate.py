import mpmath as mp
from src.response_certificate import enclosure


def test_narrow_rational_enclosure():
    with mp.workdps(80):
        z=mp.sqrt(mp.mpf(".5"))
        q=1+1j*z*mp.sqrt(mp.pi)*mp.exp(-z*z)*mp.erfc(-1j*z)
        for digits in [12,16,30]:
            box=enclosure(digits)
            for key,value in [("real",q.real),("imag",q.imag)]:
                lo,hi=box[key+"_numerators"]
                assert lo < value*box["decimal_scale"] < hi
                assert hi-lo == 1


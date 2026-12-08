"""Exact-rational enclosure of d0^2 Q at the nominal crossover."""
from fractions import Fraction as F
from math import factorial, isqrt


def alternating_atan(inv, n):
    terms = [F((-1)**j,(2*j+1)*inv**(2*j+1)) for j in range(n+2)]
    a = sum(terms[:-1])
    return sorted([a,a+terms[-1]])


def enclosure(digits=16):
    if not 1 <= digits <= 30:
        raise ValueError("choose 1 to 30 decimal places")
    n = 50
    lo5,hi5 = alternating_atan(5,n)
    lo239,hi239 = alternating_atan(239,n)
    pi_lo,pi_hi = 16*lo5-4*hi239,16*hi5-4*lo239
    terms = [F((-1)**j,2**j*factorial(j)) for j in range(n+2)]
    exp_lo,exp_hi = sorted([sum(terms[:-1]),sum(terms)])
    def moment(j):
        return F(1,2**j*factorial(j)*(2*j+1))
    int_lo = sum(moment(j) for j in range(n+1))
    int_hi = int_lo+2*moment(n+1)
    re_lo, re_hi = 1-exp_hi*int_hi, 1-exp_lo*int_lo
    scale=10**digits
    def floor_sqrt(x):
        return isqrt(x.numerator*scale**2//x.denominator)
    return {
        "decimal_scale":scale,
        "real_numerators":[int(re_lo*scale), -((-re_hi*scale)//1)],
        "imag_numerators":[floor_sqrt(pi_lo*exp_lo**2/2),
                           floor_sqrt(pi_hi*exp_hi**2/2)+1],
        "series_last_index":n,
        "quantity":"d0^2 Q at a=k_parallel=t=1",
    }


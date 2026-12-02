import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "model"))
from coefficients import classical
from certify import c4_interval
import mpmath as mp
mp.mp.dps = 55
p = classical(1)
c = c4_interval(1)
print('classical:', {k: mp.nstr(v, 20) for k,v in p.items()})
print('c4 interval:', c)
print('-c4/a_prime:', -c / mp.iv.mpf(str(p['a_prime'])))
print('b4/a_prime:', mp.nstr(p['b4']/p['a_prime'], 16))


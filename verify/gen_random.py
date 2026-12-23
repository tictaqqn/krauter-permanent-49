"""Write a random bordered test matrix:  gen_random.py n d s [equal_pairs] [seed] > file"""
import random, sys
from testlib import gen_bordered, to_text
n, d, s = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
eq = int(sys.argv[4]) if len(sys.argv) > 4 else 0
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
sys.stdout.write(to_text(gen_bordered(random.Random(seed), n, d, s, equal_pairs=eq)))

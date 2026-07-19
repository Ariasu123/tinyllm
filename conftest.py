import os
import sys

# 让 tests/ 下的用例可以直接 import model / dataset / trainer / eval。
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

"""python status.py <name> ...: what Kaggle says of these experiments' runs"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "gpu"), os.path.join(os.path.dirname(os.path.dirname(HERE)), ".pylib_kaggle")]
os.environ["PYTHONPATH"] = sys.path[1]
import kaggle_run as K

owner = K.user()
for n in sys.argv[1:]:
    print(n, K.kaggle("kernels", "status", f"{owner}/bodyscan-exp-{n}")[1].split("KernelWorkerStatus.")[-1][:60])

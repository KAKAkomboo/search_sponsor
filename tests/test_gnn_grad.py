# Запуск з кореня: PYTHONPATH=. python tests/test_gnn_grad.py
import numpy as np, copy
from src.gnn import SageLinkPredictor
r = np.random.RandomState(1)
N, F = 12, 6
X = r.randn(N, F); A = (r.rand(N, N) > .7).astype(float); A = np.maximum(A, A.T); A /= np.maximum(A.sum(1, keepdims=True), 1)
c = r.randint(0, 6, 10); e = r.randint(6, 12, 10); y = r.randint(0, 2, 10).astype(float)
m = SageLinkPredictor(hidden=5, out=4); m._init(F)
# зробимо ReLU "жвавішим" та зсунемо b1
loss, G = m._loss_grads(X, A, c, e, y)
worst = 0
for k, p in m.P.items():
    num = np.zeros_like(p)
    for idx in np.ndindex(p.shape):
        P1 = copy.deepcopy(m.P); P2 = copy.deepcopy(m.P)
        P1[k][idx] += 1e-5; P2[k][idx] -= 1e-5
        num[idx] = (m._loss_grads(X, A, c, e, y, P1)[0] - m._loss_grads(X, A, c, e, y, P2)[0]) / 2e-5
    err = np.max(np.abs(num - G[k])); worst = max(worst, err)
    print(f"{k:4s} max|num-analytic| = {err:.2e}")
print("OK" if worst < 1e-6 else "FAIL")

"""Train an integer-table next-byte model from residual_probe count output."""
from pathlib import Path
import numpy as np
import sys
import cupy as cp

counts = np.fromfile(sys.argv[1], dtype="<u8").reshape(1031, 256)
out = Path(sys.argv[2])
rng = np.random.default_rng(128)
idx = np.arange(len(counts))
# Four record families and seven distinct structural fields.
features = np.column_stack([np.eye(11)[np.where(idx < 1024, idx // 256, idx - 1020)],
                            np.eye(16)[idx // 16 % 16], np.eye(16)[idx % 16]])
x = cp.array(features, dtype="f")
y = cp.array(counts, dtype="f")
w = cp.sqrt(y.sum(1, keepdims=True))
w /= w.sum()
y /= cp.maximum(1, y.sum(1, keepdims=True))


def init(a, b):
    return cp.asarray(rng.normal(0, (2/a)**.5, (a, b)), dtype="f")


params = [init(43, 96), init(96, 96), init(96, 256)]
m = [cp.zeros_like(p) for p in params]
v = [p.copy() for p in m]
for i in range(801):
    a = cp.maximum(0, x @ params[0])
    b = cp.maximum(0, a @ params[1])
    z = b @ params[2]
    p = cp.exp(z-z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    if i in (0, 800):
        print(i, float(-(cp.log2(p+1e-35)*y*w).sum()), flush=True)
    if i == 800:
        break
    e = (p-y)*w
    g = (e @ params[2].T)*(b > 0)
    h = (g @ params[1].T)*(a > 0)
    for j, grad in enumerate([x.T @ h, a.T @ g, b.T @ e]):
        m[j] = .9*m[j]+.1*grad
        v[j] = .999*v[j]+.001*grad**2
        params[j] -= (.005 if i < 600 else .001)*m[j]/(cp.sqrt(v[j])+1e-9)


def export(name, probabilities):
    result = []
    for row in probabilities:
        expected = row.astype(float) / row.sum() * 4096
        f = np.maximum(1, np.floor(expected).astype(int))
        while f.sum() != 4096:
            diff = 4096-f.sum()
            if diff > 0:
                f[np.argsort(f-expected, kind="stable")[:diff]] += 1
            else:
                ids = np.where(f > 1)[0]
                f[ids[np.argsort((expected-f)[ids], kind="stable")[:-diff]]] -= 1
        result.append(f)
    np.array(result, dtype="<u2").tofile(out/name)


net = cp.asnumpy(p)
net[counts.sum(1) == 0] = 1/256
export("net.bin", net)
export("empirical.bin", counts.astype(float)+.5)
# Control: same structural predictor, no learned literal probabilities.
net[:1024] = 1/256
export("structure.bin", net)

# Only the final seven contexts of each fitted table are used by GC10.
(out/"positions.bin").write_bytes(b"".join(
    (out/name).read_bytes()[1024*512:] for name in ("net.bin", "empirical.bin")
))

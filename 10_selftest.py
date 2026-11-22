#!/usr/bin/env python3
"""
10_selftest  mtreml.py 的自检（模拟数据，不需要真实数据和 DMU）

  1) 解析梯度与数值差分是否一致
  2) 模拟数据上参数能否估回真值附近
  3) 约束检验：真值相等时 LRT 小，真值不等时 LRT 大；LRT 不为负
用法:  python3 10_selftest.py        （8 线程约 3–5 分钟）
"""
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from mtreml import MTReml  # noqa: E402

rng = np.random.default_rng(20261113)
n_sire, n_dam, n, m = 10, 100, 500, 3000

# ---- 模拟家系基因型：10 头公猪、100 头母猪，后代数不均衡 ----
freq = rng.uniform(0.1, 0.9, m)
sire_h = rng.binomial(1, freq, (n_sire, 2, m))
dam_h = rng.binomial(1, freq, (n_dam, 2, m))
p_sire = rng.dirichlet(np.ones(n_sire) * 0.7)
sire = rng.choice(n_sire, n, p=p_sire)
dam = rng.integers(0, n_dam, n)
pick = lambda H, idx: H[idx[:, None], rng.integers(0, 2, (len(idx), m)), np.arange(m)]  # noqa: E731
geno = pick(sire_h, sire) + pick(dam_h, dam)
maf = geno.mean(0) / 2
keep = (maf > 0.05) & (maf < 0.95)
W = (geno[:, keep] - 2 * maf[keep]) / np.sqrt(2 * maf[keep] * (1 - maf[keep]))
G = W @ W.T / keep.sum()
K = G + 1e-3 * np.eye(n)

pen = rng.integers(0, 30, n)
Zp = (pen[:, None] == np.arange(30)[None, :]).astype(float)
Zl = (dam[:, None] == np.arange(n_dam)[None, :]).astype(float)
names = ["S", "R", "L", "US"]


def simulate(Rg):
    sd_g = np.array([3.5, 2.6, 3.0, 2.5])
    Sg = Rg * np.outer(sd_g, sd_g)
    Sp = np.diag([3.0, 2.0, 1.0, 0.8])
    Se = np.array([[20, 4, 3, 3], [4, 18, 5, 4], [3, 5, 8, 3], [3, 4, 3, 6.0]])
    sl = 1.2
    Lk = np.linalg.cholesky(K)
    g = Lk @ rng.standard_normal((n, 4)) @ np.linalg.cholesky(Sg).T
    u_pen = Zp @ (rng.standard_normal((30, 4)) @ np.linalg.cholesky(Sp).T)
    e = rng.standard_normal((n, 4)) @ np.linalg.cholesky(Se).T
    sex = rng.integers(0, 2, n)
    Y = 20 + 1.5 * sex[:, None] + g + u_pen + e
    Y[:, 3] += Zl @ rng.normal(0, np.sqrt(sl), n_dam)
    Y[rng.integers(0, n), 0] = np.nan                      # 一个缺失值
    X = np.column_stack([np.ones(n), sex])
    return Y, X, Sg


def build(Y, X):
    return MTReml(Y, X, [("g", K, [0, 1, 2, 3]), ("pen", Zp @ Zp.T, [0, 1, 2, 3]),
                         ("litter", Zl @ Zl.T, [3])], names, verbose=False)


ok = True

# ---------- 1) 梯度 ----------
Rg_diff = np.array([[1, .4, .4, .4], [.4, 1, .75, .7], [.4, .75, 1, .85], [.4, .7, .85, 1.0]])
Y, X, Sg = simulate(Rg_diff)
mod = build(Y, X)
x = mod.default_start() + rng.normal(0, 0.05, mod.nx)
f0, g0 = mod.negll(x)
num = np.zeros(mod.nx)
for k in range(mod.nx):
    xp, xm = x.copy(), x.copy()
    xp[k] += 1e-5
    xm[k] -= 1e-5
    num[k] = (mod.negll(xp)[0] - mod.negll(xm)[0]) / 2e-5
err = np.abs(num - g0).max() / np.abs(g0).max()
print(f"[1] 梯度检查: 解析与数值的最大相对差 = {err:.2e}  {'通过' if err < 1e-4 else '失败'}")
ok &= err < 1e-4

# ---------- 2) 参数估回 ----------
t0 = time.time()
fit = mod.fit()
sig = mod.sigmas(fit["x"])
sd = np.sqrt(np.diag(sig["g"]))
Rhat = sig["g"] / np.outer(sd, sd)
th, lab = mod.theta(fit["x"])
C, singular = mod.theta_cov(fit["x"])
se = np.sqrt(np.diag(C))
print(f"[2] 无约束拟合 {time.time() - t0:.0f} s，{mod.neval} 次似然计算，logL = {fit['ll']:.3f}，"
      f"最大梯度 {fit['grad_max']:.1e}")
print("    遗传方差  真值:", np.round(np.diag(Sg), 2), " 估计:", np.round(np.diag(sig["g"]), 2))
print("    遗传相关  真值:", np.round(Rg_diff[np.triu_indices(4, 1)], 2))
print("              估计:", np.round(Rhat[np.triu_indices(4, 1)], 2))
z = [(th[i] - Sg[a, b]) / se[i] for i, (nm, a, b) in enumerate(lab) if nm == "g"]
print(f"    G 元素 (估计-真值)/SE 的范围: {min(z):.2f} ~ {max(z):.2f}（|z| 大多应 < 2–3）")
ok &= fit["converged"] and max(abs(v) for v in z) < 4

# ---------- 3) 约束检验 ----------
c1 = mod.fit_equal_corr("g", [(3, 0), (3, 2)], fit["x"])
lrt1 = 2 * (fit["ll"] - c1["ll"])
print(f"[3a] 真值 r(US,S)=0.40 ≠ r(US,L)=0.85: LRT = {lrt1:.2f}, P = {stats.chi2.sf(max(lrt1, 0), 1):.2e}")
ok &= lrt1 > -1e-4

Rg_same = np.array([[1, .5, .6, .7], [.5, 1, .75, .7], [.6, .75, 1, .7], [.7, .7, .7, 1.0]])
lrts = []
for rep in range(2):
    Y2, X2, _ = simulate(Rg_same)
    m2 = build(Y2, X2)
    f2 = m2.fit()
    c2 = m2.fit_equal_corr("g", [(3, 0), (3, 2)], f2["x"])
    c3 = m2.fit_equal_corr("g", [(3, 0), (3, 1), (3, 2)], f2["x"])
    l2, l3 = 2 * (f2["ll"] - c2["ll"]), 2 * (f2["ll"] - c3["ll"])
    lrts.append(l2)
    print(f"[3b] 重复 {rep + 1}: 真值相等时 1 自由度 LRT = {l2:.2f}；三者相等 2 自由度 LRT = {l3:.2f}")
    ok &= l2 > -1e-4 and l3 >= l2 - 1e-4
print(f"     原假设成立时 LRT 均值 = {np.mean(lrts):.2f}（期望约 1）")

print("\n自检" + ("通过" if ok else "未通过 —— 请把以上输出发给我"))
sys.exit(0 if ok else 1)

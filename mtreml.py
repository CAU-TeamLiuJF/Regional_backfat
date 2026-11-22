#!/usr/bin/env python3
"""
mtreml —— 多性状 REML（稠密矩阵实现，供 10 步调用）

模型（每个性状各有一套固定效应系数）
    y_a = X b_a + Σ_r u_{r,a} + e_a
    u_r ~ N(0, Σ_r ⊗ K_r)      r = 加性遗传（K = G）、栏（K = ZZ'）、窝（K = ZZ'）……
    e   ~ N(0, Σ_e ⊗ I)
某个随机效应可以只作用于一部分性状（例如窝效应只给 B 超背膘）。有缺失的记录直接从 V 中去掉。

为什么不直接全用 DMU：DMU 可以给出不加约束的估计值，但不能加“两个遗传相关相等”这样的
非线性约束；这里的实现用来做带约束的似然比检验，并用 DMU 的无约束结果互相核对。

实现要点
  * 每个协方差矩阵用 Cholesky 因子参数化（Σ = LL'），保证半正定，边界解不会出错
  * 目标函数为 REML 对数似然  ℓ = -½[log|V| + log|X'V⁻¹X| + y'Py]，梯度为解析梯度
  * 无约束：BFGS；等式约束（r_ab = r_cd）：SLSQP（失败时退回 trust-constr）
  * 标准误：收敛点处的平均信息（AI）矩阵求逆，派生量（h²、rg、特征值等）用 delta 法或抽样
  * 拟合前各性状除以 OLS 残差标准差，结果再换算回原单位
规模：n≈500、4 个性状时 V 约 2000×2000，一次似然计算不到 1 秒。
"""
import numpy as np
from scipy import linalg, optimize


def vech_index(d):
    """下三角（含对角线）元素的 (行, 列)，行优先。"""
    return [(i, j) for i in range(d) for j in range(i + 1)]


class MTReml:
    def __init__(self, Y, X, effects, trait_names, verbose=True):
        """
        Y        n × t，缺失为 NaN
        X        n × p 固定效应设计矩阵（含截距；各性状共用同一个 X）
        effects  [(名称, K(n×n), [作用的性状下标]), ...]；残差自动追加，不要写进来
        """
        Y = np.asarray(Y, float)
        X = np.asarray(X, float)
        self.n, self.t = Y.shape
        self.names = list(trait_names)
        self.verbose = verbose
        self.obs = [np.flatnonzero(np.isfinite(Y[:, a])) for a in range(self.t)]
        sizes = [len(o) for o in self.obs]
        off = np.concatenate([[0], np.cumsum(sizes)])
        self.sl = [slice(off[a], off[a + 1]) for a in range(self.t)]
        self.N = int(off[-1])

        # 尺度：各性状 OLS 残差标准差
        self.scale = np.ones(self.t)
        ys = []
        for a in range(self.t):
            Xa, ya = X[self.obs[a]], Y[self.obs[a], a]
            res = ya - Xa @ np.linalg.lstsq(Xa, ya, rcond=None)[0]
            self.scale[a] = res.std(ddof=Xa.shape[1])
            ys.append(ya / self.scale[a])
        self.y = np.concatenate(ys)
        p = X.shape[1]
        self.Xb = np.zeros((self.N, p * self.t))
        for a in range(self.t):
            self.Xb[self.sl[a], a * p:(a + 1) * p] = X[self.obs[a]]

        # 随机效应（最后一个是残差）
        self.eff = []
        for name, K, tr in list(effects) + [("e", None, list(range(self.t)))]:
            tr = list(tr)
            blocks = {}
            for ia, a in enumerate(tr):
                for ib, b in enumerate(tr):
                    if K is None:
                        m = (self.obs[a][:, None] == self.obs[b][None, :]).astype(float)
                    else:
                        m = np.ascontiguousarray(K[np.ix_(self.obs[a], self.obs[b])], dtype=float)
                    blocks[(ia, ib)] = m
            self.eff.append({"name": name, "traits": tr, "d": len(tr), "blocks": blocks,
                             "vech": vech_index(len(tr))})
        self.npar = [len(e["vech"]) for e in self.eff]
        self.pos = np.concatenate([[0], np.cumsum(self.npar)])
        self.nx = int(self.pos[-1])
        self.neval = 0

    # ---------- 参数打包 ----------
    def _L(self, x):
        Ls = []
        for k, e in enumerate(self.eff):
            L = np.zeros((e["d"], e["d"]))
            for v, (i, j) in zip(x[self.pos[k]:self.pos[k + 1]], e["vech"]):
                L[i, j] = v
            Ls.append(L)
        return Ls

    def sigmas_scaled(self, x):
        return [L @ L.T for L in self._L(x)]

    def sigmas(self, x):
        """原单位下的协方差矩阵，{效应名: d×d}。"""
        out = {}
        for e, S in zip(self.eff, self.sigmas_scaled(x)):
            s = self.scale[e["traits"]]
            out[e["name"]] = S * np.outer(s, s)
        return out

    def x_from_sigmas(self, sig):
        """由原单位协方差矩阵得到参数向量（用于给定初值）。"""
        x = np.zeros(self.nx)
        for k, e in enumerate(self.eff):
            s = self.scale[e["traits"]]
            S = np.asarray(sig[e["name"]], float) / np.outer(s, s)
            w, v = np.linalg.eigh(S)
            S = (v * np.clip(w, 1e-8, None)) @ v.T
            L = np.linalg.cholesky(S)
            x[self.pos[k]:self.pos[k + 1]] = [L[i, j] for i, j in e["vech"]]
        return x

    def default_start(self):
        share = {"e": 0.5}
        x = np.zeros(self.nx)
        for k, e in enumerate(self.eff):
            sh = share.get(e["name"], 0.3 if k == 0 else 0.1)
            for q, (i, j) in enumerate(e["vech"]):
                if i == j:
                    x[self.pos[k] + q] = np.sqrt(sh)
        return x

    # ---------- 似然与梯度 ----------
    def _core(self, Ss):
        V = np.zeros((self.N, self.N))
        for e, S in zip(self.eff, Ss):
            for (ia, ib), m in e["blocks"].items():
                if S[ia, ib] != 0.0:
                    V[self.sl[e["traits"][ia]], self.sl[e["traits"][ib]]] += S[ia, ib] * m
        try:
            c = linalg.cho_factor(V, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return None
        logdet = 2 * np.log(np.diag(c[0])).sum()
        Vi = linalg.cho_solve(c, np.eye(self.N), check_finite=False)
        ViX = Vi @ self.Xb
        A = self.Xb.T @ ViX
        try:
            ca = linalg.cho_factor(A, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return None
        P = Vi - ViX @ linalg.cho_solve(ca, ViX.T, check_finite=False)
        q = P @ self.y
        ll = -0.5 * (logdet + 2 * np.log(np.diag(ca[0])).sum() + self.y @ q)
        return ll, P, q

    def _D(self, P, q):
        """dℓ/dΣ_r（对整个对称矩阵逐元素求导）。"""
        Ds = []
        for e in self.eff:
            D = np.zeros((e["d"], e["d"]))
            for (ia, ib), m in e["blocks"].items():
                if ib > ia:
                    continue
                a, b = e["traits"][ia], e["traits"][ib]
                tr = np.einsum("ij,ij->", P[self.sl[a], self.sl[b]], m)
                qq = q[self.sl[a]] @ (m @ q[self.sl[b]])
                D[ia, ib] = D[ib, ia] = -0.5 * (tr - qq)
            Ds.append(D)
        return Ds

    def negll(self, x):
        self.neval += 1
        Ls = self._L(x)
        r = self._core([L @ L.T for L in Ls])
        if r is None:
            return 1e12, np.zeros(self.nx)
        ll, P, q = r
        g = np.zeros(self.nx)
        for k, (e, L, D) in enumerate(zip(self.eff, Ls, self._D(P, q))):
            GL = 2 * D @ L
            g[self.pos[k]:self.pos[k + 1]] = [GL[i, j] for i, j in e["vech"]]
        return -ll, -g

    def ll_and_D(self, Ss):
        """给定各效应的协方差矩阵（内部标准化尺度），返回 (logL, [dℓ/dΣ_r])；V 非正定时返回 None。"""
        r = self._core(Ss)
        if r is None:
            return None
        ll, P, q = r
        return ll, self._D(P, q)

    def fit_unit_corr(self, effect, a, b, x_start, gtol=1e-5, maxiter=2000):
        """
        约束：效应 effect 中性状 a、b 的相关等于 1（用于 rg = 1 的似然比检验）。
        r = 1 等价于 u_b = c·u_a，所以把该效应的协方差写成 Σ = (M L)(M L)'：
        L 是去掉性状 b 后的 Cholesky 因子，M 把性状 b 那一行设为 c × 性状 a 那一行。
        这样约束被直接写进参数化，不需要在参数空间边界上做带约束的优化。
        """
        k = [e["name"] for e in self.eff].index(effect)
        e = self.eff[k]
        loc = {t: i for i, t in enumerate(e["traits"])}
        ia, ib = loc[a], loc[b]
        d = e["d"]
        rest = [i for i in range(d) if i != ib]
        ja = rest.index(ia)
        vech_r = vech_index(d - 1)
        Ls0 = self._L(x_start)
        S0 = Ls0[k] @ Ls0[k].T
        Sr = S0[np.ix_(rest, rest)]
        w, v = np.linalg.eigh(Sr)
        Lr0 = np.linalg.cholesky((v * np.clip(w, 1e-8, None)) @ v.T)
        c0 = np.sqrt(S0[ib, ib] / S0[ia, ia])
        other = np.concatenate([x_start[self.pos[j]:self.pos[j + 1]] for j in range(len(self.eff)) if j != k])
        z0 = np.concatenate([[Lr0[i, j] for i, j in vech_r], [c0], other])
        nr = len(vech_r)

        def unpack(z):
            Lr = np.zeros((d - 1, d - 1))
            for val, (i, j) in zip(z[:nr], vech_r):
                Lr[i, j] = val
            c = z[nr]
            M = np.zeros((d, d - 1))
            for row, i in enumerate(rest):
                M[i, row] = 1.0
            M[ib, ja] = c
            x = np.zeros(self.nx)
            p = nr + 1
            for j in range(len(self.eff)):
                if j != k:
                    x[self.pos[j]:self.pos[j + 1]] = z[p:p + self.npar[j]]
                    p += self.npar[j]
            return Lr, c, M, x

        def obj(z):
            Lr, c, M, x = unpack(z)
            Ls = self._L(x)
            A = M @ Lr
            Ss = [L @ L.T for L in Ls]
            Ss[k] = A @ A.T
            r = self.ll_and_D(Ss)
            if r is None:
                return 1e12, np.zeros(len(z))
            ll, Ds = r
            g = np.zeros(len(z))
            GA = 2 * Ds[k] @ A                                  # dℓ/dA
            GL = M.T @ GA
            g[:nr] = [GL[i, j] for i, j in vech_r]
            g[nr] = GA[ib, :] @ Lr[ja, :]
            p = nr + 1
            for j in range(len(self.eff)):
                if j != k:
                    G2 = 2 * Ds[j] @ Ls[j]
                    g[p:p + self.npar[j]] = [G2[i, jj] for i, jj in self.eff[j]["vech"]]
                    p += self.npar[j]
            return -ll, -g

        res = optimize.minimize(obj, z0, jac=True, method="BFGS", options={"gtol": gtol, "maxiter": maxiter})
        gn = float(np.abs(res.jac).max())
        if self.verbose:
            print(f"    约束 {effect} r({a},{b}) = 1: logL = {-res.fun:.4f}，最大梯度 {gn:.1e}")
        return {"ll": -res.fun, "grad_max": gn, "c": float(res.x[nr]), "obj": obj, "z": res.x}

    def loglik(self, x):
        r = self._core(self.sigmas_scaled(x))
        return -np.inf if r is None else r[0]

    # ---------- 拟合 ----------
    def fit(self, x0=None, gtol=1e-5, maxiter=2000):
        x0 = self.default_start() if x0 is None else x0
        res = optimize.minimize(self.negll, x0, jac=True, method="BFGS",
                                options={"gtol": gtol, "maxiter": maxiter})
        gn = float(np.abs(res.jac).max())
        if self.verbose:
            print(f"    无约束: logL = {-res.fun:.4f}, 迭代 {res.nit}, 最大梯度 {gn:.2e}")
        return {"x": res.x, "ll": -res.fun, "grad_max": gn, "converged": gn < 1e-3, "nit": res.nit}

    def _corr_fun(self, k, ia, ib):
        e = self.eff[k]

        def f(x):
            L = np.zeros((e["d"], e["d"]))
            for v, (i, j) in zip(x[self.pos[k]:self.pos[k + 1]], e["vech"]):
                L[i, j] = v
            S = L @ L.T
            return S[ia, ib] / np.sqrt(S[ia, ia] * S[ib, ib])
        return f

    def fit_equal_corr(self, effect, pairs, x_start, maxiter=500):
        """
        约束：效应 effect 中若干对性状的相关相等。
        pairs = [(a, b), (c, d), ...]（性状下标）→ r_ab = r_cd = ...，约束个数 = len(pairs) - 1
        """
        k = [e["name"] for e in self.eff].index(effect)
        loc = {a: i for i, a in enumerate(self.eff[k]["traits"])}
        fs = [self._corr_fun(k, loc[a], loc[b]) for a, b in pairs]
        cons = [{"type": "eq", "fun": (lambda x, f=f: f(x) - fs[0](x))} for f in fs[1:]]

        # 初值：把无约束解里相关的那几个值拉到它们的均值，使起点满足约束
        sig = self.sigmas(x_start)
        S = sig[effect].copy()
        sd = np.sqrt(np.diag(S))
        R = S / np.outer(sd, sd)
        rbar = np.mean([R[loc[a], loc[b]] for a, b in pairs])
        for a, b in pairs:
            R[loc[a], loc[b]] = R[loc[b], loc[a]] = rbar
        sig[effect] = R * np.outer(sd, sd)
        x0 = self.x_from_sigmas(sig)

        def viol(x):
            return max(abs(c["fun"](x)) for c in cons)

        best = None
        for method, opts in (("SLSQP", {"ftol": 1e-12, "maxiter": maxiter}),
                             ("trust-constr", {"gtol": 1e-6, "xtol": 1e-10, "maxiter": 3000})):
            res = optimize.minimize(self.negll, x0, jac=True, method=method, constraints=cons, options=opts)
            cand = {"x": res.x, "ll": -res.fun, "violation": viol(res.x), "method": method,
                    "success": bool(res.success), "common_r": float(fs[0](res.x))}
            if cand["violation"] < 1e-6 and (best is None or cand["ll"] > best["ll"]):
                best = cand
            if best is not None and res.success:
                break
        if best is None:
            raise RuntimeError("带约束的 REML 未能得到满足约束的解")
        if self.verbose:
            print(f"    约束 {effect} {pairs}: logL = {best['ll']:.4f}（{best['method']}），"
                  f"共同相关 = {best['common_r']:.3f}")
        return best

    # ---------- 标准误 ----------
    def theta(self, x):
        """原单位下全部协方差元素（各效应依次 vech）及标签。"""
        sig = self.sigmas(x)
        th, lab = [], []
        for e in self.eff:
            for i, j in e["vech"]:
                th.append(sig[e["name"]][i, j])
                lab.append((e["name"], e["traits"][i], e["traits"][j]))
        return np.array(th), lab

    def sig_from_theta(self, th):
        out, p = {}, 0
        for e in self.eff:
            S = np.zeros((e["d"], e["d"]))
            for i, j in e["vech"]:
                S[i, j] = S[j, i] = th[p]
                p += 1
            out[e["name"]] = S
        return out

    def theta_cov(self, x):
        """协方差元素估计值的渐近抽样协方差矩阵（AI 矩阵的逆，原单位）。"""
        r = self._core(self.sigmas_scaled(x))
        _, P, q = r
        F, sc = [], []
        for e in self.eff:
            for i, j in e["vech"]:
                a, b = e["traits"][i], e["traits"][j]
                f = np.zeros(self.N)
                f[self.sl[a]] += e["blocks"][(i, j)] @ q[self.sl[b]]
                if i != j:
                    f[self.sl[b]] += e["blocks"][(j, i)] @ q[self.sl[a]]
                F.append(f)
                sc.append(self.scale[a] * self.scale[b])
        F = np.array(F).T
        AI = 0.5 * F.T @ (P @ F)
        sc = np.array(sc)
        w = np.linalg.eigvalsh(AI)
        singular = w.min() < 1e-8 * w.max()
        C = np.linalg.pinv(AI) if singular else np.linalg.inv(AI)
        return C * np.outer(sc, sc), singular


def delta_se(fun, th, C, h=1e-5):
    """fun(theta) → 向量；返回 (估计值, delta 法标准误)。数值雅可比。"""
    f0 = np.atleast_1d(fun(th))
    J = np.zeros((len(f0), len(th)))
    for k in range(len(th)):
        step = h * max(abs(th[k]), 1e-3)
        tp, tm = th.copy(), th.copy()
        tp[k] += step
        tm[k] -= step
        J[:, k] = (np.atleast_1d(fun(tp)) - np.atleast_1d(fun(tm))) / (2 * step)
    return f0, np.sqrt(np.clip(np.einsum("ik,kl,il->i", J, C, J), 0, None))

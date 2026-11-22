#!/usr/bin/env python3
"""
03  亲缘矩阵、PCA、系谱核对，以及窝/栏随机效应校正
    输入: $OUT/qc/geno_qc.*、$OUT/qc/prune.prune.in、$OUT/pheno/pheno_clean.tsv
    输出: $OUT/grm/K_all.txt（GEMMA 用亲缘矩阵，VanRaden 方法 1）
          $OUT/grm/K_loco_<chr>.txt、snps_<chr>.txt（LOCO=1 时）
          $OUT/grm/pca.tsv、pca_variance.tsv
          $OUT/grm/pedigree_check.tsv、pedigree_flagged_pairs.tsv
          $OUT/gemma_in/pheno.txt、trait_index.tsv、cov_w.txt、cov_nw.txt
          $OUT/gemma_in/variance_components.tsv

GEMMA 只能拟合一个随机效应（亲缘矩阵），所以窝和栏效应在这里处理：
  y = Xb + g + litter + pen + e，REML 估计方差组分；
  窝、栏各用似然比检验（LRT，0.5χ²₁ 混合分布），显著才保留；
  校正后表型 = y − 窝 BLUP − 栏 BLUP，固定效应留给 GEMMA 作为协变量。
"""
import os

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

OUT = os.environ["OUT"]
TRAITS = os.environ["TRAITS"].split()
WEIGHT_TRAITS = set(os.environ["WEIGHT_TRAITS"].split())
N_PC = int(os.environ.get("N_PC", "0"))
LOCO = os.environ.get("LOCO", "1") == "1"
LRT_P = float(os.environ.get("LRT_P", "0.05"))
QC = f"{OUT}/qc/geno_qc"
for d in ("grm", "gemma_in"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)


# =========================== 基因型 ===========================
def read_bed(prefix):
    """读 PLINK bed（SNP-major），返回 n×m 的 A1 等位基因计数（float32，缺失为 NaN）。"""
    fam = pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, dtype=str)
    bim = pd.read_csv(prefix + ".bim", sep=r"\s+", header=None, dtype={0: str, 1: str},
                      names=["chr", "snp", "cm", "pos", "a1", "a2"])
    n, m = len(fam), len(bim)
    nb = (n + 3) // 4
    raw = np.fromfile(prefix + ".bed", dtype=np.uint8)
    if raw[:3].tolist() != [0x6C, 0x1B, 0x01]:
        raise SystemExit("bed 文件不是 SNP-major 格式")
    raw = raw[3:].reshape(m, nb)
    # 00 = A1 纯合(2)，01 = 缺失，10 = 杂合(1)，11 = A2 纯合(0)
    code = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float32)
    lut = np.stack([code[(np.arange(256) >> (2 * k)) & 3] for k in range(4)], axis=1)
    geno = lut[raw].reshape(m, nb * 4)[:, :n].T
    return fam, bim, geno


fam, bim, X = read_bed(QC)
n, m = X.shape
iids = fam[1].tolist()
print(f"[03] 读入 {n} 个体 × {m} SNP")

p = np.nanmean(X, axis=0) / 2
miss = np.isnan(X)
X[miss] = np.take(2 * p, np.where(miss)[1])          # 缺失用均值填充
W = X - 2 * p                                        # 中心化
two_pq = 2 * p * (1 - p)


def grm_parts(idx):
    Wi = W[:, idx]
    return Wi @ Wi.T, two_pq[idx].sum()


num_all, den_all = grm_parts(np.arange(m))
G = num_all / den_all
np.savetxt(f"{OUT}/grm/K_all.txt", G, fmt="%.6f")
print(f"[03] G 矩阵: 对角线均值 {np.diag(G).mean():.3f}，非对角均值 {G[np.triu_indices(n, 1)].mean():.4f}")

if LOCO:
    for c in sorted(bim["chr"].unique(), key=lambda s: int(s) if s.isdigit() else 99):
        idx = np.where(bim["chr"].to_numpy() == c)[0]
        num_c, den_c = grm_parts(idx)
        np.savetxt(f"{OUT}/grm/K_loco_{c}.txt", (num_all - num_c) / (den_all - den_c), fmt="%.6f")
        bim.loc[idx, "snp"].to_csv(f"{OUT}/grm/snps_{c}.txt", index=False, header=False)
    print(f"[03] 已生成 {bim['chr'].nunique()} 个 LOCO 亲缘矩阵")

# ---------- PCA（剪枝后 SNP，标准化基因型） ----------
prune_file = f"{OUT}/qc/prune.prune.in"
if os.path.exists(prune_file):
    keep_snp = bim["snp"].isin(set(pd.read_csv(prune_file, header=None)[0])).to_numpy()
else:
    print("[03] 未找到 prune.prune.in，PCA 使用全部 SNP")
    keep_snp = np.ones(m, bool)
Z = W[:, keep_snp] / np.sqrt(np.maximum(two_pq[keep_snp], 1e-8))
U, S, _ = np.linalg.svd(Z, full_matrices=False)
pcs = U[:, :10] * S[:10]
var_exp = S ** 2 / np.sum(S ** 2)
pd.DataFrame(pcs, columns=[f"PC{i + 1}" for i in range(10)]).assign(IID=iids).to_csv(
    f"{OUT}/grm/pca.tsv", sep="\t", index=False, float_format="%.6f")
pd.DataFrame({"PC": range(1, 11), "var_explained": var_exp[:10]}).to_csv(
    f"{OUT}/grm/pca_variance.tsv", sep="\t", index=False, float_format="%.5f")
del Z, U, X, W

# =========================== 表型 ===========================
ph = pd.read_csv(f"{OUT}/pheno/pheno_clean.tsv", sep="\t", dtype={"IID": str, "pen": str,
                                                                  "litter": str, "sire": str})
ph = ph.set_index("IID").reindex(iids)
if ph["sex"].isna().any():
    raise SystemExit("[03] geno_qc.fam 中有个体没有表型/协变量，请检查 02 步的 --keep")

# ---------- 系谱核对（方案 4.2） ----------
sire, dam = ph["sire"].to_numpy(), ph["litter"].to_numpy()
iu = np.triu_indices(n, 1)
same_s, same_d = sire[iu[0]] == sire[iu[1]], dam[iu[0]] == dam[iu[1]]
rel = np.select([same_s & same_d, same_s, same_d], ["full_sib", "paternal_half_sib", "maternal_half_sib"],
                "other")
gij = G[iu]
pairs = pd.DataFrame({"id1": np.array(iids)[iu[0]], "id2": np.array(iids)[iu[1]], "pedigree": rel, "G": gij})
pairs.groupby("pedigree")["G"].describe().round(3).to_csv(f"{OUT}/grm/pedigree_check.tsv", sep="\t")
# 杂交群体中 G 的绝对水平随等位基因频率口径而变，所以用本群体的同胞中位数作参照：
#   全同胞对 G 低于半同胞中位数 → 可疑；非同胞对 G 高于（全同胞 + 半同胞中位数）/ 2 → 可疑
# 非同胞对出现 0.2 左右的 G 是正常的（母猪之间、公猪之间本身有亲缘）。逐个体判断见 07 步。
med_fs = np.median(gij[rel == "full_sib"])
med_hs = np.median(gij[rel == "paternal_half_sib"])
flag = ((rel == "full_sib") & (gij < med_hs)) | ((rel == "other") & (gij > (med_fs + med_hs) / 2))
pairs[flag].sort_values("G").to_csv(f"{OUT}/grm/pedigree_flagged_pairs.tsv", sep="\t", index=False,
                                    float_format="%.3f")
print("[03] 系谱 vs 基因组亲缘（期望：全同胞≈0.5，半同胞≈0.25）")
print(pairs.groupby("pedigree")["G"].agg(["count", "mean"]).round(3).to_string())
print(f"[03] 与系谱不符的个体对: {flag.sum()}（见 pedigree_flagged_pairs.tsv）")


# =========================== 协变量 ===========================
def design(with_weight):
    cols = {"intercept": np.ones(n), "sex": ph["sex"].to_numpy(float)}
    for lv in sorted(ph["end_date"].unique())[1:]:
        cols[f"date_{lv}"] = (ph["end_date"] == lv).to_numpy(float)
    if with_weight:
        cols["weight"] = ph["weight"].to_numpy(float)
    for i in range(N_PC):
        cols[f"PC{i + 1}"] = pcs[:, i]
    Xd = pd.DataFrame(cols)
    if np.linalg.matrix_rank(Xd.to_numpy()) < Xd.shape[1]:
        raise SystemExit("[03] 协变量矩阵不满秩")
    return Xd


X_w, X_nw = design(True), design(False)
X_w.to_csv(f"{OUT}/gemma_in/cov_w.txt", sep=" ", index=False, header=False, float_format="%.6f")
X_nw.to_csv(f"{OUT}/gemma_in/cov_nw.txt", sep=" ", index=False, header=False, float_format="%.6f")


def incidence(labels):
    lv, inv = np.unique(labels, return_inverse=True)
    Zm = np.zeros((len(labels), len(lv)))
    Zm[np.arange(len(labels)), inv] = 1
    return Zm @ Zm.T


K_litter, K_pen = incidence(dam), incidence(ph["pen"].to_numpy())


# =========================== REML ===========================
def reml_fit(y, Xm, Ks):
    """REML: V = Σ σ²_k K_k + σ²_e I。返回 (方差组分, 对数似然, P·y)。"""
    nn = len(y)
    vy = np.var(y)

    def parts(theta):
        s = np.exp(theta)
        V = s[-1] * np.eye(nn)
        for sk, K in zip(s[:-1], Ks):
            V += sk * K
        L = linalg.cho_factor(V, lower=True)
        VX, Vy = linalg.cho_solve(L, Xm), linalg.cho_solve(L, y)
        XVX = Xm.T @ VX
        Lx = linalg.cho_factor(XVX, lower=True)
        Py = Vy - VX @ linalg.cho_solve(Lx, Xm.T @ Vy)
        ll = -0.5 * (2 * np.log(np.diag(L[0])).sum() + 2 * np.log(np.diag(Lx[0])).sum() + y @ Py)
        return ll, Py

    def neg(theta):
        try:
            return -parts(theta)[0]
        except linalg.LinAlgError:
            return 1e12

    k = len(Ks) + 1
    lo, hi = np.log(1e-6 * vy), np.log(10 * vy)
    best = None
    for start in (np.full(k, np.log(vy / k)), np.r_[np.full(k - 1, np.log(vy / 10)), np.log(vy * 0.7)]):
        r = optimize.minimize(neg, start, method="L-BFGS-B", bounds=[(lo, hi)] * k)
        if best is None or r.fun < best.fun:
            best = r
    s = np.exp(best.x)
    s[s < 1e-5 * vy] = 0.0
    ll, Py = parts(np.log(np.maximum(s, 1e-6 * vy)))
    return s, ll, Py


def lrt_p(ll_full, ll_red):
    d = max(2 * (ll_full - ll_red), 0.0)
    return 0.5 * stats.chi2.sf(d, 1)


ph_adj = pd.DataFrame(index=iids)
rows = []
for t in TRAITS:
    ok = ph[t].notna().to_numpy()
    y = ph[t].to_numpy(float)[ok]
    Xm = (X_w if t in WEIGHT_TRAITS else X_nw).to_numpy()[ok]
    Gs, Ls, Ps = G[np.ix_(ok, ok)], K_litter[np.ix_(ok, ok)], K_pen[np.ix_(ok, ok)]

    s_full, ll_full, _ = reml_fit(y, Xm, [Gs, Ls, Ps])
    _, ll_nolit, _ = reml_fit(y, Xm, [Gs, Ps])
    _, ll_nopen, _ = reml_fit(y, Xm, [Gs, Ls])
    _, ll_nog, _ = reml_fit(y, Xm, [Ls, Ps])
    p_lit, p_pen, p_g = lrt_p(ll_full, ll_nolit), lrt_p(ll_full, ll_nopen), lrt_p(ll_full, ll_nog)

    keep_lit, keep_pen = p_lit < LRT_P, p_pen < LRT_P
    Ks, names = [Gs], ["g"]
    if keep_lit:
        Ks.append(Ls); names.append("litter")
    if keep_pen:
        Ks.append(Ps); names.append("pen")
    s_fin, _, Py = reml_fit(y, Xm, Ks)
    adj = y.copy()
    for sk, K, nm in zip(s_fin[:-1], Ks, names):
        if nm != "g":
            adj -= sk * K @ Py
    col = np.full(n, np.nan)
    col[ok] = adj
    ph_adj[t] = col

    tot = s_full.sum()
    rows.append({"trait": t, "n": int(ok.sum()), "weight_cov": t in WEIGHT_TRAITS,
                 "var_g": s_full[0], "var_litter": s_full[1], "var_pen": s_full[2], "var_e": s_full[3],
                 "h2": s_full[0] / tot, "c2_litter": s_full[1] / tot, "pen2": s_full[2] / tot,
                 "p_g": p_g, "p_litter": p_lit, "p_pen": p_pen,
                 "adjusted_for": "+".join(x for x in names if x != "g") or "none"})
    print(f"[03] {t:<18} n={ok.sum():3d}  h2={s_full[0] / tot:.2f}  c2={s_full[1] / tot:.2f}  "
          f"pen={s_full[2] / tot:.2f}  p(litter)={p_lit:.3g}  p(pen)={p_pen:.3g}  -> 校正 {rows[-1]['adjusted_for']}")

vc = pd.DataFrame(rows)
vc.to_csv(f"{OUT}/gemma_in/variance_components.tsv", sep="\t", index=False, float_format="%.4g")
ph_adj.to_csv(f"{OUT}/gemma_in/pheno.txt", sep=" ", index=False, header=False, na_rep="NA",
              float_format="%.6f")
pd.DataFrame({"trait": TRAITS, "gemma_n": range(1, len(TRAITS) + 1),
              "cov": ["cov_w.txt" if t in WEIGHT_TRAITS else "cov_nw.txt" for t in TRAITS]}).to_csv(
    f"{OUT}/gemma_in/trait_index.tsv", sep="\t", index=False)
print("[03] 完成。注意：这里的 h2 只用于决定校正哪些随机效应；论文中的遗传参数用 DMU/HIBLUP 正式估计。")

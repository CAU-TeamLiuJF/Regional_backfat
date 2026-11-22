#!/usr/bin/env python3
"""
06  GWAS 结果汇总
    输出（$OUT/summary/）:
      lambda.tsv                每个性状的 λ、检验 SNP 数、显著/提示性 SNP 数
      lead_snps.tsv             每个区域的主效 SNP（±LEAD_WIN_KB 内取 P 最小者）
      site_effects.tsv          背膘主效 SNP 在三个部位的效应并列（方案 6.3 部位特异性）
      <trait>_manhattan_qq.png  单性状曼哈顿图 + QQ 图
      fig3_backfat_manhattan.png 三部位 + 多性状上下堆叠曼哈顿图（论文图 3 草图）
阈值: 显著 0.05/M_eff，提示 1/M_eff；M_eff 来自 02 步的 LD 剪枝 SNP 数。
"""
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = os.environ["OUT"]
TRAITS = os.environ["TRAITS"].split()
MV_TRAITS = os.environ["MV_TRAITS"].split()
WIN = int(os.environ.get("LEAD_WIN_KB", "1000")) * 1000
SUM = f"{OUT}/summary"
os.makedirs(SUM, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def read_assoc(path):
    d = pd.read_csv(path, sep="\t", dtype={"chr": str, "rs": str})
    d["chr_n"] = pd.to_numeric(d["chr"], errors="coerce")
    d = d.dropna(subset=["chr_n", "p_wald"]).sort_values(["chr_n", "ps"]).reset_index(drop=True)
    log = path.replace(".assoc.txt", ".log.txt")
    n = np.nan
    if os.path.exists(log):
        mt = re.search(r"number of analyzed individuals\s*=\s*(\d+)", open(log).read())
        n = int(mt.group(1)) if mt else np.nan
    d.attrs["n"] = n
    return d


results = {}
for t in TRAITS:
    f = f"{OUT}/gwas_lmm/{t}.assoc.txt"
    if os.path.exists(f):
        results[t] = read_assoc(f)
mv_file = f"{OUT}/gwas_mvlmm/mv_backfat.assoc.txt"
if os.path.exists(mv_file):
    results["mv_backfat"] = read_assoc(mv_file)
if not results:
    raise SystemExit("[06] 没有找到任何 GWAS 结果")

n_tested = len(next(iter(results.values())))
meff_file = f"{OUT}/qc/meff.txt"
meff = int(open(meff_file).read().strip()) if os.path.exists(meff_file) else n_tested
P_SIG, P_SUG = 0.05 / meff, 1 / meff
print(f"[06] M_eff = {meff}；显著阈值 {P_SIG:.2e}（-log10 = {-np.log10(P_SIG):.2f}），"
      f"提示阈值 {P_SUG:.2e}（-log10 = {-np.log10(P_SUG):.2f}）")


def gc_lambda(p):
    return np.median(stats.chi2.isf(p, 1)) / stats.chi2.ppf(0.5, 1)


def xpos(d):
    """各染色体首尾相接的横坐标，以及染色体中点（标刻度用）。"""
    chrs = sorted(d["chr_n"].unique())
    off, ticks, cur = {}, [], 0
    for c in chrs:
        mx = d.loc[d["chr_n"] == c, "ps"].max()
        off[c] = cur
        ticks.append(cur + mx / 2)
        cur += mx + 5e6
    return d["ps"] + d["chr_n"].map(off), chrs, ticks


def manhattan(ax, d, title):
    x, chrs, ticks = xpos(d)
    lp = -np.log10(d["p_wald"])
    col = np.where(d["chr_n"] % 2 == 1, "#3b6ea8", "#9aa5b1")
    ax.scatter(x, lp, c=col, s=4, linewidths=0, rasterized=True)
    hit = d["p_wald"] < P_SUG
    ax.scatter(x[hit], lp[hit], c="#d1495b", s=8, linewidths=0)
    ax.axhline(-np.log10(P_SIG), color="#d1495b", lw=0.8, ls="--")
    ax.axhline(-np.log10(P_SUG), color="#9aa5b1", lw=0.8, ls=":")
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(c)) for c in chrs], fontsize=7)
    ax.set_xlim(x.min() - 5e6, x.max() + 5e6)
    ax.set_ylim(0, max(lp.max(), -np.log10(P_SIG)) * 1.08)
    ax.set_ylabel(r"$-\log_{10}P$")
    ax.set_title(title, loc="left", fontsize=9)


def qq(ax, p, lam):
    p = np.sort(p)
    e = -np.log10((np.arange(1, len(p) + 1) - 0.5) / len(p))
    ax.scatter(e, -np.log10(p), s=4, c="#3b6ea8", linewidths=0, rasterized=True)
    lim = max(e.max(), -np.log10(p).max()) * 1.05
    ax.plot([0, lim], [0, lim], c="#9aa5b1", lw=0.8)
    ax.set_xlabel(r"Expected $-\log_{10}P$")
    ax.set_ylabel(r"Observed $-\log_{10}P$")
    ax.text(0.05, 0.92, f"λ = {lam:.3f}", transform=ax.transAxes)


def leads(d, trait):
    sub = d[d["p_wald"] < P_SUG].sort_values("p_wald")
    out, used = [], np.zeros(len(sub), bool)
    for i, (_, r) in enumerate(sub.iterrows()):
        if used[i]:
            continue
        near = (sub["chr_n"] == r["chr_n"]).to_numpy() & (np.abs(sub["ps"] - r["ps"]) <= WIN).to_numpy()
        used |= near
        reg = sub[near]
        row = {"trait": trait, "chr": int(r["chr_n"]), "ps": int(r["ps"]), "rs": r["rs"], "af": r["af"],
               "p_wald": r["p_wald"], "level": "significant" if r["p_wald"] < P_SIG else "suggestive",
               "n_snps_region": len(reg), "region_start": int(reg["ps"].min()), "region_end": int(reg["ps"].max())}
        if "beta" in r:
            N, maf = d.attrs["n"], r["af"]
            v = 2 * r["beta"] ** 2 * maf * (1 - maf)
            row.update(beta=r["beta"], se=r["se"],
                       pve=v / (v + r["se"] ** 2 * 2 * N * maf * (1 - maf)) if N == N else np.nan)
        out.append(row)
    return out


lam_rows, lead_rows = [], []
for t, d in results.items():
    lam = gc_lambda(d["p_wald"].to_numpy())
    lam_rows.append({"trait": t, "n_individuals": d.attrs["n"], "n_snps": len(d), "lambda": lam,
                     "n_sig": int((d["p_wald"] < P_SIG).sum()), "n_suggestive": int((d["p_wald"] < P_SUG).sum()),
                     "min_p": d["p_wald"].min()})
    lead_rows += leads(d, t)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [4, 1]})
    manhattan(a1, d, t)
    qq(a2, d["p_wald"].to_numpy(), lam)
    fig.tight_layout()
    fig.savefig(f"{SUM}/{t}_manhattan_qq.png", dpi=200)
    plt.close(fig)

lam_df = pd.DataFrame(lam_rows)
lam_df.to_csv(f"{SUM}/lambda.tsv", sep="\t", index=False, float_format="%.4g")
lead_df = pd.DataFrame(lead_rows)
lead_df.to_csv(f"{SUM}/lead_snps.tsv", sep="\t", index=False, float_format="%.4g")
print(lam_df.to_string(index=False))
if len(lead_df):
    print(lead_df[["trait", "chr", "ps", "rs", "p_wald", "level", "n_snps_region"]].to_string(index=False))
else:
    print("[06] 没有达到提示性阈值的 SNP")

# ---------- 部位特异性：背膘主效 SNP 在三个部位的效应并列 ----------
bf_sets = [t for t in MV_TRAITS + ["bf_mean", "mv_backfat"] if t in results]
if len(lead_df) and all(t in results for t in MV_TRAITS):
    snps = lead_df[lead_df["trait"].isin(bf_sets)][["rs", "trait"]].drop_duplicates("rs")
    rows = []
    for _, s in snps.iterrows():
        row = {"rs": s["rs"], "found_in": s["trait"]}
        for t in MV_TRAITS:
            r = results[t].loc[results[t]["rs"] == s["rs"]]
            if len(r):
                r = r.iloc[0]
                row.update({"chr": int(r["chr_n"]), "ps": int(r["ps"]), f"beta_{t}": r["beta"],
                            f"se_{t}": r["se"], f"p_{t}": r["p_wald"]})
        rows.append(row)
    site = pd.DataFrame(rows)
    # 效应差异的粗略检验：各部位 beta 两两差异的 z 检验（未考虑部位间残差相关，仅作筛查）
    for i, a in enumerate(MV_TRAITS):
        for b in MV_TRAITS[i + 1:]:
            z = (site[f"beta_{a}"] - site[f"beta_{b}"]) / np.sqrt(site[f"se_{a}"] ** 2 + site[f"se_{b}"] ** 2)
            site[f"p_diff_{a}_vs_{b}"] = 2 * stats.norm.sf(np.abs(z))
    site.to_csv(f"{SUM}/site_effects.tsv", sep="\t", index=False, float_format="%.4g")

# ---------- 论文图 3 草图：三部位 + 多性状 ----------
panels = [t for t in MV_TRAITS + ["mv_backfat"] if t in results]
if panels:
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.2 * len(panels)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, panels):
        manhattan(ax, results[t], t)
    axes[-1].set_xlabel("Chromosome")
    fig.tight_layout()
    fig.savefig(f"{SUM}/fig3_backfat_manhattan.png", dpi=300)
    plt.close(fig)
print(f"[06] 结果已写入 {SUM}")

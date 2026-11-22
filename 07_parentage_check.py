#!/usr/bin/env python3
"""
07  逐个体系谱核对（比 03 步的“个体对”检查更直接）
    对每头猪，计算它与每头公猪的后代群、每一窝的平均基因组亲缘 G，
    看记录的父本/窝是不是与它亲缘最高的那个。
    输入: $OUT/grm/K_all.txt、$OUT/qc/geno_qc.fam、$OUT/pheno/pheno_clean.tsv
    输出: $OUT/grm/parentage_check.tsv（全部个体）、parentage_flagged.tsv（可疑个体）
判断标准（可用环境变量调整）:
    父本: 最佳父本 ≠ 记录父本，且平均 G 高出 SIRE_GAP（默认 0.08，约为半同胞与无亲缘之差的一半）
    窝:   最佳窝 ≠ 记录窝，且平均 G 高出 LITTER_GAP（默认 0.15）
"""
import os
import warnings

import numpy as np
import pandas as pd

OUT = os.environ["OUT"]
SIRE_GAP = float(os.environ.get("SIRE_GAP", "0.08"))
LITTER_GAP = float(os.environ.get("LITTER_GAP", "0.15"))
ALONE_G = float(os.environ.get("ALONE_G", "0.35"))   # 单头窝：与其他窝平均 G 超过此值才可疑
warnings.filterwarnings("ignore", category=RuntimeWarning)

G = np.loadtxt(f"{OUT}/grm/K_all.txt")
iids = pd.read_csv(f"{OUT}/qc/geno_qc.fam", sep=r"\s+", header=None, dtype=str)[1].tolist()
ph = pd.read_csv(f"{OUT}/pheno/pheno_clean.tsv", sep="\t", dtype=str).set_index("IID").reindex(iids)
n = len(iids)
np.fill_diagonal(G, np.nan)                    # 不算自己


def group_means(labels):
    """返回 n×k 矩阵：个体 i 与第 k 组（不含自己）的平均 G，以及组名。"""
    lv = np.unique(labels)
    M = np.full((n, len(lv)), np.nan)
    for j, g in enumerate(lv):
        idx = np.where(labels == g)[0]
        with np.errstate(all="ignore"):
            M[:, j] = np.nanmean(G[:, idx], axis=1)
    return M, lv


rows = []
for kind, col, gap in (("sire", "sire", SIRE_GAP), ("litter", "litter", LITTER_GAP)):
    lab = ph[col].to_numpy()
    M, lv = group_means(lab)
    rec_j = np.searchsorted(lv, lab)
    rec = M[np.arange(n), rec_j]
    Mfill = np.where(np.isnan(M), -9, M)
    best_j = Mfill.argmax(axis=1)
    best = Mfill[np.arange(n), best_j]
    for i in range(n):
        if np.isnan(rec[i]):        # 这一窝只有它一头：只有和别的窝达到全同胞水平才算可疑
            bad = best[i] > ALONE_G
        else:
            bad = (lv[best_j[i]] != lab[i]) and (best[i] - rec[i] > gap)
        rows.append({"IID": iids[i], "check": kind, "recorded": lab[i], "G_recorded": rec[i],
                     "best": lv[best_j[i]], "G_best": best[i], "flag": bad})

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/grm/parentage_check.tsv", sep="\t", index=False, float_format="%.3f")
flag = res[res["flag"]].copy()

# 两头猪互为对方的“最佳父本/窝” → 很可能是耳号或样品对调
sire_flag = flag[flag["check"] == "sire"].set_index("IID")
swaps = []
for a in sire_flag.index:
    for b in sire_flag.index:
        if a < b and sire_flag.at[a, "best"] == sire_flag.at[b, "recorded"] \
                and sire_flag.at[b, "best"] == sire_flag.at[a, "recorded"]:
            swaps.append(f"{a} <-> {b}")
flag["note"] = ""
for s in swaps:
    a, b = s.split(" <-> ")
    flag.loc[flag["IID"].isin([a, b]), "note"] = "疑似与另一头对调: " + s
flag.to_csv(f"{OUT}/grm/parentage_flagged.tsv", sep="\t", index=False, float_format="%.3f")

print(f"[07] 父本可疑 {int((flag['check'] == 'sire').sum())} 头，窝可疑 {int((flag['check'] == 'litter').sum())} 头")
print("[07] 提示：对调个体会连带让原窝的同胞也被标记；先改正对调，再重跑本脚本看剩余问题。")
if len(flag):
    print(flag.to_string(index=False))
print("[07] 记录父本的平均 G 分布（正常应在半同胞水平附近）:")
print(res[res["check"] == "sire"]["G_recorded"].describe().round(3).to_string())

#!/usr/bin/env python3
"""
08  SSC7 VRTN 区域核对：眼肌厚等信号是不是通过肋骨数（椎骨数）起作用
    VRTN 插入突变位于 SSC7:97,615,880（Sscrofa11.1；Zhang et al. 2020, BMC Genomics 21:337），
    其 QTL 区间约 96.1–98.2 Mb。
    做两件事（只扫 SSC7，全基因组亲缘矩阵）：
      1) 肋骨数本身做 GWAS —— 该区域应当显著，确认是 VRTN 信号
      2) WEIGHT_TRAITS 中各性状：协变量加 / 不加肋骨数，比较区域内最小 P
    输出: $OUT/vrtn_check/vrtn_region_compare.tsv
"""
import os
import subprocess

import numpy as np
import pandas as pd

OUT = os.environ["OUT"]
GEMMA = os.environ["GEMMA"]
MAF, MISS = os.environ.get("QC_MAF", "0.05"), os.environ.get("QC_GENO", "0.1")
REGION = tuple(float(x) * 1e6 for x in os.environ.get("VRTN_REGION_MB", "96,99").split(","))
VRTN_POS = 97615880
D = f"{OUT}/vrtn_check"
os.makedirs(D, exist_ok=True)
BFILE = f"{OUT}/qc/geno_qc"
IN = f"{OUT}/gemma_in"

# ---------- 肋骨数，按 fam 顺序 ----------
fam = pd.read_csv(BFILE + ".fam", sep=r"\s+", header=None, dtype=str)
id_col = os.environ.get("ID_COL", "个体号")
sl = pd.read_csv(os.environ["PHENO_SLAUGHTER"], sep="\t", dtype=str)
if id_col not in sl.columns:
    tst = pd.read_excel(os.environ["PHENO_TEST"], dtype=str)
    sl = sl.merge(tst[["个体号", id_col]], on="个体号")
rib = pd.to_numeric(sl.set_index(id_col)["肋骨数"], errors="coerce").reindex(fam[1])
print(f"[08] 肋骨数: {rib.notna().sum()} 头有记录，分布 {rib.value_counts().sort_index().to_dict()}")

# 协变量加肋骨数（缺失用众数补，只影响极少数个体）
cov = np.loadtxt(f"{IN}/cov_w.txt")
cov_rib = np.column_stack([cov, rib.fillna(rib.mode()[0]).to_numpy()])
np.savetxt(f"{D}/cov_w_rib.txt", cov_rib, fmt="%.6f")
# 肋骨数作为表型；协变量用不含体重的那套
pd.Series(rib.to_numpy()).to_csv(f"{D}/rib_pheno.txt", index=False, header=False, na_rep="NA")

bim = pd.read_csv(BFILE + ".bim", sep=r"\s+", header=None, dtype={0: str, 1: str})
bim[bim[0] == "7"][1].to_csv(f"{D}/snps_chr7.txt", index=False, header=False)


def gemma(pheno, n, cov_file, tag):
    subprocess.run([GEMMA, "-bfile", BFILE, "-p", pheno, "-n", str(n), "-c", cov_file,
                    "-k", f"{OUT}/grm/K_all.txt", "-snps", f"{D}/snps_chr7.txt",
                    "-lmm", "4", "-maf", MAF, "-miss", MISS, "-outdir", D, "-o", tag],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r = pd.read_csv(f"{D}/{tag}.assoc.txt", sep="\t")
    return r[(r["ps"] >= REGION[0]) & (r["ps"] <= REGION[1])]


rows = []
reg = gemma(f"{D}/rib_pheno.txt", 1, f"{IN}/cov_nw.txt", "rib_number")
top = reg.loc[reg["p_wald"].idxmin()]
rows.append({"trait": "rib_number", "covariate": "-", "top_snp": top["rs"], "top_ps": int(top["ps"]),
             "dist_to_VRTN_kb": round((top["ps"] - VRTN_POS) / 1e3, 1), "top_beta": top["beta"],
             "top_p": top["p_wald"]})

idx = pd.read_csv(f"{IN}/trait_index.tsv", sep="\t")
for _, t in idx[idx["cov"] == "cov_w.txt"].iterrows():
    for tag, cf in (("no_rib", f"{IN}/cov_w.txt"), ("with_rib", f"{D}/cov_w_rib.txt")):
        r = gemma(f"{IN}/pheno.txt", t["gemma_n"], cf, f"{t['trait']}_{tag}")
        tp = r.loc[r["p_wald"].idxmin()]
        # 同时给出肋骨数 GWAS 主效 SNP 在该性状中的 P，便于直接比较
        at = r.loc[r["rs"] == top["rs"], "p_wald"]
        rows.append({"trait": t["trait"], "covariate": tag, "top_snp": tp["rs"], "top_ps": int(tp["ps"]),
                     "dist_to_VRTN_kb": round((tp["ps"] - VRTN_POS) / 1e3, 1), "top_beta": tp["beta"],
                     "top_p": tp["p_wald"], "p_at_rib_lead": at.iloc[0] if len(at) else np.nan})

res = pd.DataFrame(rows)
res.to_csv(f"{D}/vrtn_region_compare.tsv", sep="\t", index=False, float_format="%.4g")
print(res.to_string(index=False))
print("[08] 读法：若肋骨数在 VRTN 附近显著，且某性状加入肋骨数后 P 明显变大，"
      "说明该性状的 SSC7 信号主要经由肋骨数（椎骨数）起作用。")

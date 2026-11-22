#!/usr/bin/env python3
"""
13  GEMMA 条件分析（与 04 步同一模型：LMM + K_all.txt）
    把一个 SNP 的基因型作为额外协变量重扫该染色体，看另一个 SNP 的信号是否还在。每对正反各跑一次。
    成对的 SNP 在 config.sh 的 COND_PAIRS 里指定（“性状:SNP1:SNP2”，空格分隔多对）。

    输出: $OUT/conditional/conditional_summary.tsv              条件前后 P 值、两个 SNP 间的 r²（论文用）
          $OUT/conditional/<性状>_cond_<SNP>.assoc.txt           整条染色体的条件扫描（SSC13 区域图 b 用）
    Bonferroni 阈值按实际完成的条件检验次数计算，写在汇总表的 bonf_threshold 列。
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bedio import read_bim, read_dosage, r2_with  # noqa: E402

OUT, GEMMA = os.environ["OUT"], os.environ["GEMMA"]
MAF, MISS = os.environ.get("QC_MAF", "0.05"), os.environ.get("QC_GENO", "0.1")
DEFAULT = ("bf_shoulder:SSv11.1_chr13_65018737:SSv11.1_chr13_69223353 "
           "bf_shoulder_ratio:SSv11.1_chr9_38500085:SSv11.1_chr9_31697937 "
           "bf_lumbar:SSv11.1_chr1_6883077:SSv11.1_chr1_20528214")
PAIRS = [p.split(":") for p in os.environ.get("COND_PAIRS", DEFAULT).split()]
D = f"{OUT}/conditional"
os.makedirs(D, exist_ok=True)
BFILE = f"{OUT}/qc/geno_qc"
bim = read_bim(BFILE)
pos = pd.Series(bim.index.to_numpy(), index=bim["rs"])
tidx = pd.read_csv(f"{OUT}/gemma_in/trait_index.tsv", sep="\t", header=None, dtype=str)
tidx = tidx[tidx[0] != "trait"].set_index(0)                 # 有无表头都能读


def short(s):
    return s.replace("SSv11.1_", "")


def dosage(rs):
    x = read_dosage(BFILE, [pos[rs]])[:, 0]
    x[np.isnan(x)] = np.nanmean(x)
    return x


rows = []
for trait, a, b in PAIRS:
    miss = [s for s in (a, b) if s not in pos.index]
    if miss or trait not in tidx.index:
        print(f"[13] 跳过 {trait}:{a}:{b}（{'SNP 不在质控后数据中: ' + ','.join(miss) if miss else '性状不在 trait_index.tsv'}）")
        continue
    base = pd.read_csv(f"{OUT}/gwas_lmm/{trait}.assoc.txt", sep="\t", dtype={"rs": str}).set_index("rs")
    r2 = float(r2_with(dosage(a), dosage(b)[:, None])[0])
    for cond, test in ((a, b), (b, a)):
        chrom = bim.at[pos[cond], "chr"]
        tag = f"{trait}_cond_{short(cond)}"
        Cm = np.loadtxt(f"{OUT}/gemma_in/{tidx.at[trait, 2]}")
        np.savetxt(f"{D}/cov_{tag}.txt", np.column_stack([Cm, dosage(cond)]), fmt="%.6f")
        bim.loc[bim["chr"] == chrom, "rs"].to_csv(f"{D}/snps_chr{chrom}.txt", index=False, header=False)
        p = subprocess.run([GEMMA, "-bfile", BFILE, "-p", f"{OUT}/gemma_in/pheno.txt", "-n", str(tidx.at[trait, 1]),
                            "-c", f"{D}/cov_{tag}.txt", "-k", f"{OUT}/grm/K_all.txt", "-snps", f"{D}/snps_chr{chrom}.txt",
                            "-lmm", "4", "-maf", MAF, "-miss", MISS, "-outdir", D, "-o", tag],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        open(f"{D}/{tag}.stdout", "w").write(p.stdout)
        f = f"{D}/{tag}.assoc.txt"
        if not os.path.exists(f):
            print(f"[13] GEMMA 没有输出 {tag}，见 {D}/{tag}.stdout:\n" + "\n".join(p.stdout.splitlines()[-5:]))
            continue
        c = pd.read_csv(f, sep="\t", dtype={"rs": str}).set_index("rs")
        if test not in c.index or test not in base.index:
            print(f"[13] {test} 不在 {trait} 的扫描结果里，跳过")
            continue
        tpos = int(bim.at[pos[test], "ps"])
        win = c[(c["ps"] - tpos).abs() <= 5e6].drop(index=cond, errors="ignore")
        rows.append({"trait": trait, "conditioned_on": cond, "tested_snp": test, "r2": r2,
                     "beta_base": base.at[test, "beta"], "p_base": base.at[test, "p_wald"],
                     "beta_cond": c.at[test, "beta"], "p_cond": c.at[test, "p_wald"],
                     "min_p_cond_pm5Mb": win["p_wald"].min(), "min_p_snp": win["p_wald"].idxmin()})
        print(f"[13] {trait} | 条件于 {cond} | 检验 {test} 完成")

S = pd.DataFrame(rows)
if len(S):
    S["bonf_threshold"] = 0.05 / len(S)
    S["still_associated"] = S["p_cond"] < S["bonf_threshold"]
S.to_csv(f"{D}/conditional_summary.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 220)
print(S.to_string(index=False))
print(f"[13] 完成：{D}/conditional_summary.tsv")

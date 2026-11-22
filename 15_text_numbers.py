#!/usr/bin/env python3
"""
15  正文里零散引用的数字，以及补充表 S2（全部性状的提示性区域及其基因）

    输出（$OUT/summary/）:
      text_numbers.tsv                 MC4R Asp298Asn（SSC1:160,773,437）在各性状中的 P 值、效应和等位基因频率；
                                       PPARG（SSC13:68.30–68.43 Mb）两侧 100 kb 内肩部背膘的最小 P；
                                       各性状全基因组显著 / 提示性位点数
      suggestive_regions_annotated.tsv 全部性状的主效 SNP 按 LEAD_WIN_KB 合并成区域；
                                       区域首尾关联 SNP 两侧 500 kb 内的蛋白编码基因（补充表 S2）
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gtfio import read_genes, genes_in  # noqa: E402

OUT = os.environ["OUT"]
TRAITS = os.environ["TRAITS"].split()
WIN = int(os.environ.get("LEAD_WIN_KB", "2000")) * 1000
MC4R = (1, 160773437)
PPARG = (13, 68.30e6, 68.43e6)
FLANK = 100e3
SUM = f"{OUT}/summary"
meff = int(open(f"{OUT}/qc/meff.txt").read().split()[0])
P_SIG, P_SUG = 0.05 / meff, 1 / meff


def assoc(t):
    f = f"{OUT}/gwas_mvlmm/mv_backfat.assoc.txt" if t == "mv_backfat" else f"{OUT}/gwas_lmm/{t}.assoc.txt"
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f, sep="\t", dtype={"chr": str, "rs": str})
    d["chr_n"] = pd.to_numeric(d["chr"], errors="coerce")
    return d


rows = []
A = {t: assoc(t) for t in TRAITS + ["mv_backfat"]}
for t, d in A.items():
    if d is None:
        continue
    h = d[(d["chr_n"] == MC4R[0]) & (d["ps"] == MC4R[1])]
    if len(h):
        r = h.iloc[0]
        rows.append({"item": "MC4R_Asp298Asn", "trait": t, "rs": r["rs"], "allele1": r["allele1"], "allele0": r["allele0"],
                     "af_allele1": r["af"], "beta": r.get("beta", np.nan), "se": r.get("se", np.nan), "p": r["p_wald"]})
    else:
        rows.append({"item": "MC4R_Asp298Asn", "trait": t, "rs": "not in QC'd data"})
d = A.get("bf_shoulder")
if d is not None:
    reg = d[(d["chr_n"] == PPARG[0]) & d["ps"].between(PPARG[1] - FLANK, PPARG[2] + FLANK)]
    if len(reg):
        r = reg.loc[reg["p_wald"].idxmin()]
        rows.append({"item": f"PPARG_pm100kb_min_p (n_snps={len(reg)})", "trait": "bf_shoulder", "rs": r["rs"],
                     "beta": r["beta"], "se": r["se"], "p": r["p_wald"]})
    else:
        rows.append({"item": "PPARG_pm100kb_min_p", "trait": "bf_shoulder", "rs": "no SNP in window"})

lead = pd.read_csv(f"{SUM}/lead_snps.tsv", sep="\t", dtype={"rs": str})
for t, g in lead.groupby("trait"):
    rows.append({"item": "n_loci", "trait": t, "rs": f"significant={int((g['level'] == 'significant').sum())};"
                                                     f"suggestive_total={len(g)}"})
pd.DataFrame(rows).to_csv(f"{SUM}/text_numbers.tsv", sep="\t", index=False, float_format="%.4g")
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string(index=False))

# ---------- 补充表 S2：全部性状的提示性区域 ----------
GENES = read_genes(os.environ.get("GTF", ""))
lead = lead.sort_values(["chr", "region_start"]).reset_index(drop=True)
regions = []
for r in lead.itertuples():
    R = regions[-1] if regions else None
    if R is not None and R["chr"] == r.chr and r.region_start <= R["end"] + WIN:
        R["end"] = max(R["end"], r.region_end)
        R["traits"].append((r.trait, r.p_wald, r.rs, r.level))
    else:
        regions.append({"chr": r.chr, "start": r.region_start, "end": r.region_end,
                        "traits": [(r.trait, r.p_wald, r.rs, r.level)]})
out = []
for R in regions:
    best = min(R["traits"], key=lambda x: x[1])
    row = {"chr": R["chr"], "start": R["start"], "end": R["end"], "top_trait": best[0], "top_snp": best[2],
           "min_p": best[1], "level": "significant" if best[1] < P_SIG else "suggestive",
           "traits": ";".join(f"{t}({p:.1e})" for t, p, _, _ in sorted(R["traits"], key=lambda x: x[1]))}
    if GENES is not None:
        g = genes_in(GENES, R["chr"], R["start"] - 5e5, R["end"] + 5e5)
        row.update(n_genes_pm500kb=len(g), genes_pm500kb=";".join(g))
    out.append(row)
S2 = pd.DataFrame(out)
S2.to_csv(f"{SUM}/suggestive_regions_annotated.tsv", sep="\t", index=False, float_format="%.4g")
print(f"[15] 提示性区域（全部性状合并）: {len(S2)} 个，其中全基因组显著 {int((S2['level'] == 'significant').sum())} 个；"
      f"{'已注释基因' if GENES is not None else '没有找到 GTF，未注释基因'}")
print(f"[15] 结果: {SUM}/text_numbers.tsv、{SUM}/suggestive_regions_annotated.tsv")

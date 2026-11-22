#!/usr/bin/env python3
"""
12  位点效应在三个部位间是否相等（论文式 9 的 P_het），以及表 3 需要的各列

    位点集合按明确的规则确定，不再手工挑选：
      1) 取 06 步 lead_snps.tsv 中“发现性状”（HET_DISCOVERY）的全部主效 SNP（达到提示阈值 1/M_eff）；
      2) 同一染色体上相距 ≤ LEAD_WIN_KB 的主效 SNP 合并为一个位点，以其中 P 最小的 SNP 为代表；
      3) 对每个位点的代表 SNP，用 mvLMM 的三部位效应 β 和完整的 3×3 抽样协方差 V 做 2 自由度 Wald 检验。
    多重检验：Bonferroni 阈值 = 0.05 / 位点数（全部位点），另给出只在全基因组显著位点内的阈值。

    同时给出标准化尺度下的 P_het：各部位效应除以该部位的表型标准差（三部位均值相差约三倍，
    以 mm 比较“效应相等”受尺度影响；两种尺度结论一致的位点更可信）。

    输入: $OUT/summary/lead_snps.tsv、$OUT/gwas_mvlmm/mv_backfat.assoc.txt、$OUT/gwas_lmm/<部位>.assoc.txt、
          $OUT/qc/geno_qc.*、$OUT/qc/meff.txt；可选 $OUT/mt/h2.tsv（表型方差）、$OUT/qc/hwe_diagnostic.tsv、
          $GTF（基因注释：代表 SNP 所在基因、最近基因、r² ≥ 0.5 和 ≥ 0.8 的 LD 区间内的蛋白编码基因）
    输出: $OUT/summary/site_heterogeneity.tsv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bedio import read_bim, read_dosage, r2_with  # noqa: E402
from gtfio import read_genes, genes_in, nearest_gene  # noqa: E402

OUT = os.environ["OUT"]
MV = os.environ.get("MV_TRAITS", "bf_shoulder bf_lastrib bf_lumbar").split()
DISC = os.environ.get("HET_DISCOVERY", " ".join(MV) + " mv_backfat bf_shoulder_ratio").split()
WIN = int(os.environ.get("LEAD_WIN_KB", "2000")) * 1000
LD_WIN = float(os.environ.get("HET_LD_WIN_MB", "5")) * 1e6
SITE = ["S", "R", "L"]
meff = int(open(f"{OUT}/qc/meff.txt").read().split()[0])
P_SIG, P_SUG = 0.05 / meff, 1 / meff

lead = pd.read_csv(f"{OUT}/summary/lead_snps.tsv", sep="\t", dtype={"rs": str})
lead = lead[lead["trait"].isin(DISC)].sort_values("p_wald").reset_index(drop=True)
if lead.empty:
    sys.exit("[12] lead_snps.tsv 里没有发现性状的主效 SNP")

# ---------- 合并为位点 ----------
loci = []
for r in lead.itertuples():
    for L in loci:
        if L["chr"] == r.chr and abs(L["ps"] - r.ps) <= WIN:
            L["found"].append((r.trait, r.p_wald, r.rs))
            break
    else:
        loci.append({"chr": r.chr, "ps": r.ps, "rs": r.rs, "found": [(r.trait, r.p_wald, r.rs)]})

mv = pd.read_csv(f"{OUT}/gwas_mvlmm/mv_backfat.assoc.txt", sep="\t", dtype={"chr": str, "rs": str}).set_index("rs")
single = {t: pd.read_csv(f"{OUT}/gwas_lmm/{t}.assoc.txt", sep="\t", dtype={"rs": str}).set_index("rs") for t in MV}

# 表型标准差（标准化尺度用）：优先用四性状模型的 Vp，否则用清洗后表型的原始标准差
sd = None
if os.path.exists(f"{OUT}/mt/h2.tsv"):
    h = pd.read_csv(f"{OUT}/mt/h2.tsv", sep="\t").set_index("trait")
    if all(t in h.index for t in MV):
        sd = np.sqrt(h.loc[MV, "Vp"].to_numpy(float))
        sd_src = "four-trait model Vp"
if sd is None:
    ph = pd.read_csv(f"{OUT}/pheno/pheno_clean.tsv", sep="\t")
    sd = ph[MV].std().to_numpy(float)
    sd_src = "raw phenotypic SD"

hwe = {}
if os.path.exists(f"{OUT}/qc/hwe_diagnostic.tsv"):
    hd = pd.read_csv(f"{OUT}/qc/hwe_diagnostic.tsv", sep="\t", dtype={"rs": str})
    hwe = dict(zip(hd["rs"], hd["direction"]))

# 基因注释（表 3 的“区间内蛋白编码基因”一列）：GTF 路径取 config.sh 的 GTF
GENES = read_genes(os.environ.get("GTF", ""))
if GENES is None:
    print(f"[12] 没有找到 GTF（config.sh 里的 GTF = {os.environ.get('GTF', '未设置')}），不做基因注释")
bim = read_bim(f"{OUT}/qc/geno_qc")
C = np.array([[1.0, 0, -1], [0, 1, -1]])


def wald(b, V):
    cb = C @ b
    return stats.chi2.sf(cb @ np.linalg.solve(C @ V @ C.T, cb), 2)


rows = []
for L in loci:
    rs = L["rs"]
    if rs not in mv.index:
        print(f"[12] 警告: {rs} 不在 mvLMM 结果里，跳过")
        continue
    v = mv.loc[rs]
    b = np.array([v["beta_1"], v["beta_2"], v["beta_3"]], float)
    V = np.array([[v["Vbeta_1_1"], v["Vbeta_1_2"], v["Vbeta_1_3"]],
                  [v["Vbeta_1_2"], v["Vbeta_2_2"], v["Vbeta_2_3"]],
                  [v["Vbeta_1_3"], v["Vbeta_2_3"], v["Vbeta_3_3"]]], float)
    se = np.sqrt(np.diag(V))
    D = np.diag(1 / sd)
    af = float(v["af"])
    flip = -1.0 if af > 0.5 else 1.0                       # 表中效应统一指次等位基因
    bm = b * flip
    z = b / se
    best = min(L["found"], key=lambda x: x[1])
    pmin = best[1]
    # LD 区间：与代表 SNP 的 r² ≥ 0.5 / 0.8 的 SNP 的范围（代表 SNP 两侧 ±HET_LD_WIN_MB 内）
    reg = bim[(bim["chr"] == str(L["chr"])) & ((bim["ps"] - L["ps"]).abs() <= LD_WIN)]
    j = reg.index[reg["rs"] == rs]
    ld05 = ld08 = (np.nan, np.nan)
    if len(j):
        G = read_dosage(f"{OUT}/qc/geno_qc", reg.index.to_numpy())
        r2 = r2_with(G[:, list(reg.index).index(j[0])], G)
        for thr, name in ((0.5, "ld05"), (0.8, "ld08")):
            pos = reg["ps"].to_numpy()[r2 >= thr]
            if name == "ld05":
                ld05 = (pos.min() / 1e6, pos.max() / 1e6)
            else:
                ld08 = (pos.min() / 1e6, pos.max() / 1e6)
    row = {"chr": int(L["chr"]), "ps": int(L["ps"]), "rs": rs,
           "found_in": ";".join(f"{t}({p:.1e})" for t, p, _ in sorted(L["found"], key=lambda x: x[1])),
           "top_trait": best[0], "min_p": pmin, "level": "significant" if pmin < P_SIG else "suggestive",
           "minor_allele": v["allele1"] if af <= 0.5 else v["allele0"], "maf": min(af, 1 - af),
           "p_mvlmm": float(v["p_wald"])}
    for k, s in enumerate(SITE):
        row[f"beta_{s}"] = bm[k]
        row[f"se_{s}"] = se[k]
        row[f"p_single_{s}"] = float(single[MV[k]].at[rs, "p_wald"]) if rs in single[MV[k]].index else np.nan
        row[f"beta_sd_{s}"] = bm[k] / sd[k]
    row.update(p_het=wald(b, V), p_het_sd=wald(D @ b, D @ V @ D),
               max_site=SITE[int(np.argmax(np.abs(b)))],
               sign_pattern="/".join("+" if x > 0 else "-" for x in bm),
               n_sites_nominal=int((np.abs(z) > 1.96).sum()),
               opposite_nominal=bool((z > 1.96).any() and (z < -1.96).any()),
               ld05_start_mb=ld05[0], ld05_end_mb=ld05[1], ld08_start_mb=ld08[0], ld08_end_mb=ld08[1],
               hwe_flag=hwe.get(rs, ""))
    if GENES is not None:
        g05 = genes_in(GENES, L["chr"], ld05[0] * 1e6, ld05[1] * 1e6) if ld05[0] == ld05[0] else []
        g08 = genes_in(GENES, L["chr"], ld08[0] * 1e6, ld08[1] * 1e6) if ld08[0] == ld08[0] else []
        inside = genes_in(GENES, L["chr"], L["ps"], L["ps"])
        near, dist = nearest_gene(GENES, L["chr"], L["ps"])
        row.update(lead_in_gene=";".join(inside), nearest_gene=near, nearest_gene_kb=round(dist, 1),
                   n_genes_ld05=len(g05), genes_ld05=";".join(g05), n_genes_ld08=len(g08), genes_ld08=";".join(g08))
    rows.append(row)

T = pd.DataFrame(rows).sort_values(["level", "min_p"]).reset_index(drop=True)
n_all, n_sig = len(T), int((T["level"] == "significant").sum())
T["bonf_all"] = T["p_het"] < 0.05 / n_all
T["bonf_all_sd"] = T["p_het_sd"] < 0.05 / n_all
T["bonf_within_sig"] = (T["level"] == "significant") & (T["p_het"] < 0.05 / max(n_sig, 1))
T.to_csv(f"{OUT}/summary/site_heterogeneity.tsv", sep="\t", index=False, float_format="%.4g")

pd.set_option("display.width", 250)
print(f"[12] 发现性状: {DISC}")
print(f"[12] 位点数: {n_all}（全基因组显著 {n_sig}，其余为提示性）；标准差来源: {sd_src} = {np.round(sd, 2)}")
print(f"[12] Bonferroni 阈值: 全部位点 {0.05 / n_all:.2e}；仅显著位点 {0.05 / max(n_sig, 1):.2e}")
show = ["chr", "ps", "top_trait", "min_p", "level", "maf", "beta_S", "beta_R", "beta_L", "p_het", "p_het_sd",
        "bonf_all", "bonf_all_sd", "opposite_nominal", "hwe_flag"]
print(T[show].to_string(index=False))
print(f"[12] 效应不等（mm 尺度，Bonferroni）: {int(T['bonf_all'].sum())} / {n_all}；"
      f"标准化尺度下仍不等: {int((T['bonf_all'] & T['bonf_all_sd']).sum())}；"
      f"显著位点中: {int(T['bonf_within_sig'].sum())} / {n_sig}")
print(f"[12] 结果: {OUT}/summary/site_heterogeneity.tsv")

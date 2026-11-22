#!/usr/bin/env python3
"""
02b  HWE 诊断（由 02 步调用）
     读 PLINK2 在“只做个体过滤、未做任何 SNP 过滤”的数据上算出的 prefilter.vmiss / .afreq / .hardy，
     输出:
       $OUT/qc/qc_counts.tsv        逐步过滤的 SNP 数：缺失率 → （HWE，按 QC_HWE_REF）→ MAF，以及本次实际保留数
       $OUT/qc/hwe_diagnostic.tsv   缺失率和 MAF 都合格、但按 QC_HWE_REF 会被 HWE 删掉的 SNP：
                                    观测/期望杂合度、偏离方向（excess = 杂合过多，deficit = 杂合过少）
     三元杂交后代中，父本品种与母本之间等位基因频率差异大的位点会表现为杂合过多，这是真实信号而不是分型错误；
     杂合过少的位点更值得怀疑（例如探针区域有第二个变异导致等位基因丢失），清单里单独标出，便于核对。
"""
import os

import numpy as np
import pandas as pd

OUT = os.environ["OUT"]
QC = f"{OUT}/qc"
GENO, MAF = float(os.environ.get("QC_GENO", "0.1")), float(os.environ.get("QC_MAF", "0.05"))
REF = float(os.environ.get("QC_HWE_REF", "1e-10"))
USED = os.environ.get("QC_HWE", "").strip()


def rd(ext):
    d = pd.read_csv(f"{QC}/prefilter.{ext}", sep=r"\s+", dtype={"#CHROM": str, "ID": str})
    return d.rename(columns={"#CHROM": "chr"})


vm, af, hw = rd("vmiss"), rd("afreq"), rd("hardy")
need = {"vmiss": (vm, ["F_MISS"]), "afreq": (af, ["ALT_FREQS"]), "hardy": (hw, ["P", "O(HET_A1)", "E(HET_A1)"])}
for name, (d, cols) in need.items():
    miss = [c for c in cols if c not in d.columns]
    if miss:
        raise SystemExit(f"[02b] prefilter.{name} 缺少列 {miss}（实际列: {list(d.columns)}）")
if not (len(vm) == len(af) == len(hw)) or not ((vm["ID"] == af["ID"]).all() and (vm["ID"] == hw["ID"]).all()):
    raise SystemExit("[02b] 三个 prefilter 文件的 SNP 不一致")

d = pd.DataFrame({"chr": vm["chr"], "rs": vm["ID"], "f_miss": vm["F_MISS"],
                  "maf": np.minimum(pd.to_numeric(af["ALT_FREQS"], errors="coerce"),
                                    1 - pd.to_numeric(af["ALT_FREQS"], errors="coerce")),
                  "hwe_p": pd.to_numeric(hw["P"], errors="coerce"),
                  "het_obs": hw["O(HET_A1)"], "het_exp": hw["E(HET_A1)"]})
for c in ("HOM_A1_CT", "HET_A1_CT", "TWO_AX_CT"):
    if c in hw.columns:
        d[c.lower()] = hw[c]
pass_miss = d["f_miss"] <= GENO
pass_maf = d["maf"] >= MAF                       # 单态位点 maf = 0，也在这里被去掉
fail_hwe = d["hwe_p"] < REF

n0 = len(d)
rows = [("autosomal SNPs after sample filter", n0, 0),
        (f"call rate (missing > {GENO})", int(pass_miss.sum()), int((~pass_miss).sum()))]
# 方案 A：缺失率 → HWE → MAF（原先的顺序）
a_hwe = pass_miss & ~fail_hwe
rows.append((f"[with HWE] HWE (P < {REF:g})", int(a_hwe.sum()), int((pass_miss & fail_hwe).sum())))
rows.append((f"[with HWE] MAF (< {MAF})", int((a_hwe & pass_maf).sum()), int((a_hwe & ~pass_maf).sum())))
# 方案 B：缺失率 → MAF（不做 HWE）
rows.append((f"[no HWE] MAF (< {MAF})", int((pass_miss & pass_maf).sum()), int((pass_miss & ~pass_maf).sum())))
cnt = pd.DataFrame(rows, columns=["step", "snps_remaining", "snps_removed"])
bim = f"{QC}/geno_qc.bim"
if os.path.exists(bim):
    cnt.loc[len(cnt)] = [f"this run (QC_HWE={USED or 'none'}): geno_qc.bim", sum(1 for _ in open(bim)), np.nan]
cnt.to_csv(f"{QC}/qc_counts.tsv", sep="\t", index=False)

resc = d[pass_miss & pass_maf & fail_hwe].copy()
resc["direction"] = np.where(resc["het_obs"] > resc["het_exp"], "excess", "deficit")
resc["het_ratio"] = resc["het_obs"] / resc["het_exp"]
try:                                                # 补上物理位置
    pos = pd.read_csv(os.environ["GENO_PREFIX"] + ".bim", sep=r"\s+", header=None, dtype={0: str, 1: str})
    pos["key"] = np.where(pos[1] == ".", pos[0] + ":" + pos[3].astype(str), pos[1])
    resc["ps"] = resc["rs"].map(pos.drop_duplicates("key").set_index("key")[3])
except Exception as e:                              # noqa: BLE001
    print(f"[02b] 未能补上物理位置: {e}")
resc.sort_values("hwe_p").to_csv(f"{QC}/hwe_diagnostic.tsv", sep="\t", index=False, float_format="%.4g")

print(cnt.to_string(index=False))
ne, nd = int((resc["direction"] == "excess").sum()), int((resc["direction"] == "deficit").sum())
print(f"[02b] 缺失率、MAF 合格但 HWE P < {REF:g} 的 SNP: {len(resc)} 个（杂合过多 {ne}，杂合过少 {nd}）"
      f"{'；本次未过滤，这些 SNP 保留在分析中' if not USED else '；本次已按 QC_HWE 过滤'}")

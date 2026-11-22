#!/usr/bin/env python3
"""
11  两套质控方案的结果对照（敏感性分析）：本次结果 $OUT 对 参考结果 $REF_OUT
    典型用法：$OUT = 不做 HWE 过滤（gwas_nohwe），$REF_OUT = 原先带 HWE 过滤的结果（gwas）。

    输出（$OUT/compare_vs_ref/）:
      qc.tsv          SNP 数、M_eff、显著/提示阈值
      lambda.tsv      各性状 λ、显著/提示 SNP 数
      h2.tsv          09 步遗传力（主情景）
      rg.tsv          09 步遗传相关及 rg = 1 检验
      leads.tsv       两套结果中所有主效 SNP：在两边的 P 值和显著性级别；该 SNP 是否只存在于某一套；
                      以及以它为中心 ±LEAD_WIN_KB 内，本次结果里 P 最小的 SNP（是否为新增 SNP）
      mt_rg.tsv / mt_tests.tsv / mt_eigen.tsv   10 步四性状模型结果（两边都跑过才有）
      summary.txt     一页文字小结
"""
import os

import numpy as np
import pandas as pd

NEW, REF = os.environ["OUT"], os.environ["REF_OUT"]
TRAITS = os.environ["TRAITS"].split()
WIN = int(os.environ.get("LEAD_WIN_KB", "2000")) * 1000
SCEN = os.environ.get("GP_SCENARIOS", "weight").split()[0]
D = f"{NEW}/compare_vs_ref"
os.makedirs(D, exist_ok=True)
lines = [f"本次结果: {NEW}", f"参考结果: {REF}", ""]


def say(s=""):
    print(s)
    lines.append(s)


def both(rel, **kw):
    fs = [f"{REF}/{rel}", f"{NEW}/{rel}"]
    if not all(os.path.exists(f) for f in fs):
        say(f"（跳过 {rel}：两套结果里至少有一套没有这个文件）")
        return None
    try:
        return [pd.read_csv(f, sep="\t", **kw) for f in fs]
    except pd.errors.EmptyDataError:
        say(f"（跳过 {rel}：文件为空）")
        return None


def nlines(f):
    return sum(1 for _ in open(f)) if os.path.exists(f) else np.nan


# ---------- 质控 ----------
qc = []
thr = {}
for tag, o in (("ref", REF), ("new", NEW)):
    meff = int(open(f"{o}/qc/meff.txt").read().strip())
    thr[tag] = (0.05 / meff, 1 / meff)
    qc.append({"run": tag, "n_snps": nlines(f"{o}/qc/geno_qc.bim"), "n_animals": nlines(f"{o}/qc/geno_qc.fam"),
               "M_eff": meff, "p_significant": 0.05 / meff, "p_suggestive": 1 / meff})
qc = pd.DataFrame(qc)
qc.to_csv(f"{D}/qc.tsv", sep="\t", index=False, float_format="%.4g")
say("== 质控 ==")
say(qc.to_string(index=False))
bim = {tag: pd.read_csv(f"{o}/qc/geno_qc.bim", sep=r"\s+", header=None, dtype={0: str, 1: str})
       for tag, o in (("ref", REF), ("new", NEW))}
ids = {k: set(v[1]) for k, v in bim.items()}
say(f"只在本次结果中的 SNP: {len(ids['new'] - ids['ref'])}；只在参考结果中的 SNP: {len(ids['ref'] - ids['new'])}")

# ---------- λ ----------
r = both("summary/lambda.tsv")
if r:
    m = r[0].merge(r[1], on="trait", suffixes=("_ref", "_new"))
    m = m[["trait", "lambda_ref", "lambda_new", "n_sig_ref", "n_sig_new", "n_suggestive_ref", "n_suggestive_new"]]
    m.to_csv(f"{D}/lambda.tsv", sep="\t", index=False, float_format="%.4g")
    say("\n== 基因组膨胀系数与信号数 ==")
    say(m.round(3).to_string(index=False))

# ---------- 遗传参数（09 步）----------
r = both("gp/table_h2.tsv")
if r:
    a, b = [x[x["scenario"] == SCEN] for x in r]
    m = a.merge(b, on="trait", suffixes=("_ref", "_new"))
    m["h2_diff"] = m["h2_new"] - m["h2_ref"]
    m = m[["trait", "model_ref", "model_new", "h2_ref", "h2_se_ref", "h2_new", "h2_se_new", "h2_diff"]]
    m.to_csv(f"{D}/h2.tsv", sep="\t", index=False, float_format="%.4g")
    say(f"\n== 遗传力（09 步，{SCEN} 情景）==")
    say(m.round(3).to_string(index=False))
    if (m["model_ref"] != m["model_new"]).any():
        say("注意: 有性状保留的窝/栏效应在两套结果中不同（见 model 列）")
    say(f"遗传力变化的最大绝对值: {m['h2_diff'].abs().max():.3f}")

r = both("gp/table_rg.tsv")
if r:
    a, b = [x[x["scenario"] == SCEN] for x in r]
    m = a.merge(b, on=["trait1", "trait2"], suffixes=("_ref", "_new"))
    m["rg_diff"] = m["rg_new"] - m["rg_ref"]
    keep = ["trait1", "trait2", "rg_ref", "rg_se_ref", "rg_new", "rg_se_new", "rg_diff", "p_rg_eq_1_ref", "p_rg_eq_1_new"]
    m = m[[c for c in keep if c in m.columns]]
    m.to_csv(f"{D}/rg.tsv", sep="\t", index=False, float_format="%.4g")
    bf = [t for t in TRAITS if t.startswith("bf_") or t.startswith("us_")]
    sub = m[m["trait1"].isin(bf) & m["trait2"].isin(bf)]
    say("\n== 遗传相关（09 步；只列背膘和 B 超性状，完整结果见 rg.tsv）==")
    say(sub.round(3).to_string(index=False))
    say(f"全部性状对中 rg 变化的最大绝对值: {m['rg_diff'].abs().max():.3f}")
    if {"p_rg_eq_1_ref", "p_rg_eq_1_new"} <= set(m.columns):
        flip = m[(m["p_rg_eq_1_ref"] < 0.05) != (m["p_rg_eq_1_new"] < 0.05)]
        say(f"rg = 1 检验在 0.05 水平上结论改变的性状对: {len(flip)}"
            + ("" if flip.empty else "\n" + flip.round(4).to_string(index=False)))


# ---------- 主效 SNP ----------
def assoc(o, trait):
    f = f"{o}/gwas_mvlmm/mv_backfat.assoc.txt" if trait == "mv_backfat" else f"{o}/gwas_lmm/{trait}.assoc.txt"
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f, sep="\t", dtype={"chr": str, "rs": str})
    d["chr_n"] = pd.to_numeric(d["chr"], errors="coerce")
    return d


def level(p, t):
    if p != p:
        return "absent"
    return "significant" if p < t[0] else "suggestive" if p < t[1] else "ns"


r = both("summary/lead_snps.tsv", dtype={"rs": str})
if r:
    r[0]["lead_in"], r[1]["lead_in"] = "ref", "new"
    allr = pd.concat(r)
    lead = (allr.groupby(["trait", "rs"], as_index=False)
            .agg(chr=("chr", "first"), ps=("ps", "first"), lead_in=("lead_in", lambda s: "+".join(sorted(set(s))))))
    cache, rows = {}, []
    for _, s in lead.iterrows():
        t = s["trait"]
        if t not in cache:
            cache[t] = (assoc(REF, t), assoc(NEW, t))
        a, b = cache[t]
        row = s.to_dict()
        for tag, d in (("ref", a), ("new", b)):
            hit = d[d["rs"] == s["rs"]] if d is not None else []
            p = float(hit["p_wald"].iloc[0]) if len(hit) else np.nan
            row[f"p_{tag}"], row[f"level_{tag}"] = p, level(p, thr[tag])
            if len(hit) and "beta" in hit.columns:
                row[f"beta_{tag}"] = float(hit["beta"].iloc[0])
        if b is not None:
            reg = b[(b["chr_n"] == s["chr"]) & ((b["ps"] - s["ps"]).abs() <= WIN)]
            if len(reg):
                top = reg.loc[reg["p_wald"].idxmin()]
                row.update(region_top_rs_new=top["rs"], region_top_ps_new=int(top["ps"]), region_top_p_new=top["p_wald"],
                           region_top_is_added_snp=top["rs"] not in ids["ref"],
                           n_added_snps_in_region=int((~reg["rs"].isin(ids["ref"])).sum()))
        rows.append(row)
    L = pd.DataFrame(rows).sort_values(["trait", "chr", "ps"])
    L.to_csv(f"{D}/leads.tsv", sep="\t", index=False, float_format="%.4g")
    say("\n== 主效 SNP 在两套结果中的表现 ==")
    show = ["trait", "chr", "ps", "lead_in", "p_ref", "level_ref", "p_new", "level_new", "region_top_p_new",
            "region_top_is_added_snp"]
    bf = L[L["trait"].isin([t for t in TRAITS if t.startswith(("bf_", "us_"))] + ["mv_backfat"])]
    say(bf[[c for c in show if c in bf.columns]].to_string(index=False))
    chg = L[L["level_ref"] != L["level_new"]]
    say(f"显著性级别发生变化的（性状, SNP）组合: {len(chg)} / {len(L)}（全部性状；明细见 leads.tsv）")
    if "region_top_is_added_snp" in L.columns:
        say(f"区域内最强信号换成了新增 SNP 的位点: {int(L['region_top_is_added_snp'].fillna(False).sum())}")

# ---------- 四性状模型（10 步）----------
for rel, keys, name in (("mt/rg.tsv", ["trait1", "trait2"], "mt_rg"), ("mt/tests.tsv", ["test"], "mt_tests"),
                        ("mt/eigen.tsv", ["scale", "PC"], "mt_eigen")):
    r = both(rel)
    if not r:
        continue
    m = r[0].merge(r[1], on=keys, suffixes=("_ref", "_new"))
    m.to_csv(f"{D}/{name}.tsv", sep="\t", index=False, float_format="%.4g")
    cols = {"mt_rg": ["rg_ref", "rg_se_ref", "rg_new", "rg_se_new"], "mt_tests": ["LRT_ref", "P_ref", "LRT_new", "P_new"],
            "mt_eigen": ["share_ref", "share_new", "r_us_ref", "r_us_new"]}[name]
    say(f"\n== 四性状模型: {rel} ==")
    say(m[keys + [c for c in cols if c in m.columns]].round(4).to_string(index=False))

open(f"{D}/summary.txt", "w").write("\n".join(lines) + "\n")
print(f"\n[11] 对照结果已写入 {D}/（summary.txt 为以上文字）")

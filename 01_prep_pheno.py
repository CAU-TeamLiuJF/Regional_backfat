#!/usr/bin/env python3
"""
01  表型整理与清洗
    输入: 屠宰表型 txt、测定数据 xlsx、geno.fam
    输出: $OUT/pheno/pheno_clean.tsv   清洗后的分析性状 + 协变量 + 窝/栏
          $OUT/pheno/cleaning_log.tsv  每一条被置缺失的记录及原因
          $OUT/pheno/repeatability.tsv 肉质重复测定的重复力（ICC）
          $OUT/pheno/keep.txt          有表型且有基因型的个体（FID IID），供 02 步使用
清洗规则对应研究方案第 3 节。
"""
import os
import sys

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)   # 全缺失行的 nanmean 警告

OUT = os.environ["OUT"]
ID_COL = os.environ.get("ID_COL", "个体号")
Z_OUT = float(os.environ.get("Z_OUT", "5"))          # 稳健 z 分数阈值
REP_K = float(os.environ.get("REP_K", "4"))          # 重复测定离群阈值（重复间偏差 SD 的倍数）
os.makedirs(f"{OUT}/pheno", exist_ok=True)

# 单次测定的合理范围（方案 3.2 第 1 步）
REP_TRAITS = {            # 输出名: (原始列前缀, 下限, 上限)
    "ph": ("pH", 5.0, 7.2),
    "L":  ("肉色L", 30.0, 70.0),
    "a":  ("肉色A", -5.0, 10.0),
    "b":  ("肉色B", 0.0, 20.0),
}
SINGLE_TRAITS = {         # 输出名: 原始列
    "bf_shoulder": "背膘肩部最厚处_mm",
    "bf_lastrib":  "背膘最后肋骨处_mm",
    "bf_lumbar":   "背膘腰荐结合处_mm",
    "us_bf":       "结测背膘厚",
    "us_ld":       "结测眼肌厚",
}
log = []


def note(ind, trait, value, reason):
    log.append({"id": ind, "trait": trait, "value": value, "reason": reason})


# ---------------- 读入与合并 ----------------
slaughter = pd.read_csv(os.environ["PHENO_SLAUGHTER"], sep="\t", dtype={ID_COL: str})
test = pd.read_excel(os.environ["PHENO_TEST"], dtype={ID_COL: str})
keep_cols = [ID_COL, "栏", "结测日期", "结测日龄", "结测体重", "结测背膘厚", "结测眼肌厚"]
if ID_COL not in slaughter.columns:
    # 屠宰表只有“个体号”；若用耳缺号匹配基因型，通过测定表转换
    slaughter = slaughter.merge(test[["个体号", ID_COL]], on="个体号", how="left")
df = slaughter.merge(test[[c for c in keep_cols if c in test.columns]], on=ID_COL, how="left")
df[ID_COL] = df[ID_COL].astype(str).str.strip()
print(f"[01] 屠宰表 {len(slaughter)} 头，合并测定表后 {df['结测体重'].notna().sum()} 头有结测记录")

# ---------------- 与基因型匹配 ----------------
fam = pd.read_csv(os.environ["GENO_PREFIX"] + ".fam", sep=r"\s+", header=None,
                  names=["FID", "IID", "PAT", "MAT", "SEX", "PHE"], dtype=str)
matched = df[ID_COL].isin(fam["IID"])
print(f"[01] geno.fam {len(fam)} 个体；按 {ID_COL} 匹配上 {matched.sum()} 头")
if matched.mean() < 0.5:
    for alt in ["个体号", "耳缺号（耳牌号）"]:
        if alt in test.columns and alt != ID_COL:
            n_alt = test[alt].astype(str).isin(fam["IID"]).sum()
            print(f"      提示: 用 {alt} 可匹配 {n_alt} 头")
    sys.exit("[01] 匹配率不足 50%，请检查 config.sh 中的 ID_COL 或 fam 的 IID")
df = df[matched].copy()

# ---------------- 重复测定（pH、L*、a*、b*） ----------------
rep_rows = []
for out, (prefix, lo, hi) in REP_TRAITS.items():
    cols = [f"{prefix}{i}" for i in (1, 2, 3)]
    m = df[cols].astype(float).to_numpy().copy()
    # 1) 合理范围
    bad = (m < lo) | (m > hi)
    for r, c in zip(*np.where(bad)):
        note(df[ID_COL].iat[r], cols[c], m[r, c], f"超出合理范围 [{lo}, {hi}]")
    m[bad] = np.nan
    # 2) 与其余两次均值的偏差；每头最多剔除 1 次（偏差最大的那次）
    other_mean = np.stack([np.nanmean(np.delete(m, j, axis=1), axis=1) for j in range(3)], axis=1)
    dev = m - other_mean
    rsd = np.nanstd(dev)          # 重复间偏差的标准差（已去掉超范围值）
    absdev = np.where(np.isfinite(dev), np.abs(dev), -1)
    worst = absdev.argmax(axis=1)
    for r in range(len(m)):
        j = worst[r]
        if np.sum(np.isfinite(m[r])) == 3 and absdev[r, j] > REP_K * rsd:
            note(df[ID_COL].iat[r], cols[j], m[r, j], f"偏离另两次均值 {absdev[r, j]:.2f} > {REP_K}×{rsd:.3f}")
            m[r, j] = np.nan
    # 3) 至少 2 次有效才取均值
    nvalid = np.sum(np.isfinite(m), axis=1)
    with np.errstate(all="ignore"):
        mean = np.nanmean(m, axis=1)
    mean[nvalid < 2] = np.nan
    df[out] = mean
    # 4) 重复力 ICC(1)：只用 3 次都有效的个体
    full = m[nvalid == 3]
    k, n = 3, len(full)
    grand = full.mean()
    msb = k * np.sum((full.mean(axis=1) - grand) ** 2) / (n - 1)
    msw = np.sum((full - full.mean(axis=1, keepdims=True)) ** 2) / (n * (k - 1))
    rep_rows.append({"trait": out, "n_animals": n, "replicate_sd": np.sqrt(msw),
                     "ICC": (msb - msw) / (msb + (k - 1) * msw)})

# ---------------- 单次测定性状 ----------------
for out, col in SINGLE_TRAITS.items():
    df[out] = pd.to_numeric(df[col], errors="coerce")

# ---------------- 稳健 z 分数剔除极端值 ----------------
for out in list(SINGLE_TRAITS) + list(REP_TRAITS):
    x = df[out]
    med = x.median()
    mad = 1.4826 * (x - med).abs().median()
    z = (x - med) / mad
    for i in np.where(z.abs() > Z_OUT)[0]:
        note(df[ID_COL].iat[i], out, x.iat[i], f"稳健 z = {z.iat[i]:.1f}，超过 ±{Z_OUT}")
    df.loc[z.abs() > Z_OUT, out] = np.nan

# ---------------- 衍生性状 ----------------
sites = df[["bf_shoulder", "bf_lastrib", "bf_lumbar"]]
df["bf_mean"] = sites.mean(axis=1, skipna=False)
df["bf_shoulder_ratio"] = df["bf_shoulder"] / sites.sum(axis=1, skipna=False)

# ---------------- 协变量与随机效应标识 ----------------
df["sex"] = df["性别"].map({"公": 1, "母": 0})
df["weight"] = pd.to_numeric(df["结测体重"], errors="coerce")
df["end_date"] = pd.to_datetime(df["结测日期"]).dt.strftime("%Y-%m-%d")
df["litter"] = df["母亲"].astype(str)
df["pen"] = df["栏"].astype(str)
df["sire"] = df["父亲"].astype(str)
miss_cov = df[["sex", "weight", "end_date", "pen"]].isna().any(axis=1)
if miss_cov.any():
    print(f"[01] 警告: {miss_cov.sum()} 头协变量缺失，已剔除: {df.loc[miss_cov, ID_COL].tolist()}")
    df = df[~miss_cov]

traits = ["bf_shoulder", "bf_lastrib", "bf_lumbar", "bf_mean", "bf_shoulder_ratio",
          "us_bf", "us_ld", "ph", "L", "a", "b"]
out = df[[ID_COL, "sex", "weight", "end_date", "pen", "litter", "sire"] + traits].rename(columns={ID_COL: "IID"})
out.to_csv(f"{OUT}/pheno/pheno_clean.tsv", sep="\t", index=False, na_rep="NA")
pd.DataFrame(log).to_csv(f"{OUT}/pheno/cleaning_log.tsv", sep="\t", index=False)
pd.DataFrame(rep_rows).round(4).to_csv(f"{OUT}/pheno/repeatability.tsv", sep="\t", index=False)
fam[fam["IID"].isin(out["IID"])][["FID", "IID"]].to_csv(f"{OUT}/pheno/keep.txt", sep="\t",
                                                        index=False, header=False)

# ---------------- 屏幕摘要 ----------------
print(f"[01] 输出 {len(out)} 头；被置缺失的记录 {len(log)} 条（见 cleaning_log.tsv）")
summ = out[traits].agg(["count", "mean", "std", "min", "max"]).T.round(3)
print(summ.to_string())
print(pd.DataFrame(rep_rows).round(3).to_string(index=False))

#!/usr/bin/env python3
"""bedio —— 直接读 PLINK .bed（SNP-major）里指定 SNP 的基因型剂量，供 12–14 步共用，不依赖 PLINK。"""
import numpy as np
import pandas as pd

_LUT = np.array([2.0, np.nan, 1.0, 0.0])        # 00 = A1 纯合, 01 = 缺失, 10 = 杂合, 11 = A2 纯合 → A1 的拷贝数


def read_bim(prefix):
    b = pd.read_csv(prefix + ".bim", sep=r"\s+", header=None, dtype={0: str, 1: str})
    b.columns = ["chr", "rs", "cm", "ps", "a1", "a2"]
    return b


def read_fam_ids(prefix):
    return pd.read_csv(prefix + ".fam", sep=r"\s+", header=None, dtype=str)[1].to_numpy()


def read_dosage(prefix, snp_index, n=None):
    """snp_index: bim 中的行号（列表）；返回 n × len(snp_index) 的 A1 剂量矩阵，缺失为 NaN。"""
    if n is None:
        n = sum(1 for _ in open(prefix + ".fam"))
    nb = (n + 3) // 4
    out = np.empty((n, len(snp_index)))
    with open(prefix + ".bed", "rb") as f:
        magic = f.read(3)
        if magic != b"\x6c\x1b\x01":
            raise SystemExit(f"{prefix}.bed 不是 SNP-major 的 PLINK bed 文件")
        for k, j in enumerate(snp_index):
            f.seek(3 + int(j) * nb)
            raw = np.frombuffer(f.read(nb), dtype=np.uint8)
            codes = np.stack([(raw >> s) & 3 for s in (0, 2, 4, 6)], axis=1).ravel()[:n]
            out[:, k] = _LUT[codes]
    return out


def r2_with(lead, G):
    """lead (n,) 与 G (n×m) 各列的 r²；缺失用均值填充。"""
    def fill(x):
        x = x.copy()
        m = np.nanmean(x, axis=0)
        idx = np.where(np.isnan(x))
        if x.ndim == 1:
            x[np.isnan(x)] = m
        else:
            x[idx] = np.take(m, idx[1])
        return x
    a, B = fill(lead), fill(G)
    a = a - a.mean()
    B = B - B.mean(axis=0)
    den = np.sqrt((a @ a) * (B * B).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a @ B) / den
    return np.nan_to_num(r) ** 2

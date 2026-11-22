#!/usr/bin/env python3
"""gtfio —— 从 Ensembl GTF 读蛋白编码基因，并按区间查询（12、15 步共用）。"""
import os
import re

import pandas as pd


def read_genes(gtf, protein_coding=True):
    """返回 DataFrame: chr（去掉 chr 前缀的字符串）、start、end、name（没有 gene_name 时用 gene_id）。"""
    if not gtf or not os.path.exists(gtf):
        return None
    rows = []
    with open(gtf) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t", 8)
            if len(p) < 9 or p[2] != "gene":
                continue
            if protein_coding and 'gene_biotype "protein_coding"' not in p[8]:
                continue
            m = re.search(r'gene_name "([^"]+)"', p[8]) or re.search(r'gene_id "([^"]+)"', p[8])
            rows.append((re.sub(r"^chr", "", p[0]), int(p[3]), int(p[4]), m.group(1) if m else ""))
    return pd.DataFrame(rows, columns=["chr", "start", "end", "name"]).sort_values(["chr", "start"]).reset_index(drop=True)


def genes_in(genes, chrom, start, end):
    """与 [start, end]（bp）有重叠的基因名，按位置排序。"""
    g = genes[(genes["chr"] == str(chrom)) & (genes["end"] >= start) & (genes["start"] <= end)]
    return [n for n in g["name"] if n]


def nearest_gene(genes, chrom, pos):
    """离 pos 最近的基因及距离（kb；位于基因内为 0）。"""
    g = genes[genes["chr"] == str(chrom)]
    if g.empty:
        return "", float("nan")
    d = (g["start"] - pos).clip(lower=0) + (pos - g["end"]).clip(lower=0)
    i = d.idxmin()
    return g.at[i, "name"], d[i] / 1000

#!/usr/bin/env python3
"""
14  论文图（只读取流程已有的结果文件）

用法（在 gwas_pipeline 目录下）:
    source ./config.sh && python3 14_plot_figures.py [--gtf GTF] [--formats png,pdf,tiff] [--only us,eigen]
                                                     [--loci sig|all] [--eigen-scale mm|genetic_sd]

图（文件名按内容命名，编号在稿子里定）:
    fig_eigen         三个胴体部位遗传协方差矩阵的特征分解：载荷、方差占比、与 B 超的相关   ← mt/eigen.tsv
    fig_us_selection  B 超背膘与各部位的遗传相关（95% CI）及选择反应（± SE）                ← mt/rg.tsv、selection_response.tsv
    fig_manhattan     三部位 + mvLMM 曼哈顿图                                             ← gwas_lmm/、gwas_mvlmm/
    fig_site_effects  各位点在三个部位的效应及 P_het                                       ← summary/site_heterogeneity.tsv（12 步）
    fig_ssc13         SSC13 肩部位点区域图（条件分析前后）                                 ← conditional/（13 步）
    figS_qq           QQ 图
    figS_site_effects_all  全部提示性位点的部位效应（--loci sig 时额外输出）
与旧版 plot_figures.py 的区别: B 超相关图改用四性状模型的估计并带标准误；位点集合不再写死在脚本里，
而是读 12 步按规则得到的清单；SSC13 核心 LD 区间由数据计算；LD 直接读 bed，不调用 PLINK。
"""
import argparse
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bedio import read_bim, read_dosage, r2_with  # noqa: E402

# ------------------------------------------------------------------ 参数
OUT = os.environ["OUT"]
ap = argparse.ArgumentParser()
ap.add_argument("--gtf", default=os.environ.get("GTF", "")  # set GTF in config.sh or with --gtf)
ap.add_argument("--formats", default="png,pdf", help="逗号分隔：png,pdf,tiff")
ap.add_argument("--only", default="", help="只画其中几张，如 us,eigen,manhattan,site,ssc13,qq")
ap.add_argument("--loci", default="sig", choices=["sig", "all"], help="部位效应图画哪些位点：sig = 全基因组显著；all = 全部提示性")
ap.add_argument("--eigen-scale", default="mm", choices=["mm", "genetic_sd"])
ap.add_argument("--dpi", type=int, default=300)
args = ap.parse_args()
FIG = f"{OUT}/figures"
os.makedirs(FIG, exist_ok=True)
ONLY = set(args.only.split(",")) if args.only else None
FORMATS = args.formats.split(",")

MEFF = float(open(f"{OUT}/qc/meff.txt").read().split()[0])
THR_SIG, THR_SUG = 0.05 / MEFF, 1 / MEFF

BLUE, ORANGE, GREEN, GREY = "#2a77d4", "#e8692f", "#1ea672", "#4f4f4c"
SITE_COL = [BLUE, ORANGE, GREEN]
SITE_KEY = ["bf_shoulder", "bf_lastrib", "bf_lumbar"]
SITE_LAB = ["Shoulder", "Last rib", "Lumbosacral"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

SSC13_LEAD = os.environ.get("SSC13_LEAD", "SSv11.1_chr13_65018737")
SSC13_WIN = (63.8, 71.2)                        # SSC13 区域图的显示范围（Mb）
SSC13_LABELS = ["LMCD1", "CAV3", "OXTR", "SRGAP3", "PPARG", "PLXND1", "TRH", "NR2C2"]


def want(name):
    return ONLY is None or name in ONLY


def need(*paths):
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        print(f"[fig] 跳过：缺少 {', '.join(miss)}")
    return not miss


def save(fig, name):
    for f in FORMATS:
        kw = {"dpi": args.dpi, "bbox_inches": "tight"}
        if f == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(f"{FIG}/{name}.{f}", **kw)
    plt.close(fig)
    print(f"[fig] {name}: {', '.join(FORMATS)}")


def read_assoc(path):
    d = pd.read_csv(path, sep="\t")
    d["chr"] = d["chr"].astype(str)
    return d


def pfmt(p):
    return f"{p:.1e}".replace("e-0", "e-")


# ================================================================== 特征分解
if want("eigen") and need(f"{OUT}/mt/eigen.tsv"):
    E = pd.read_csv(f"{OUT}/mt/eigen.tsv", sep="\t")
    E = E[E["scale"] == args.eigen_scale].sort_values("PC")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.9, 1]})
    w = 0.25
    for j, (k, lab) in enumerate(zip(SITE_KEY, SITE_LAB)):
        x = np.arange(len(E)) + (j - 1) * w
        y = E[f"load_{k}"].to_numpy()
        lo, hi = E[f"load_{k}_lo"].to_numpy(), E[f"load_{k}_hi"].to_numpy()
        a.bar(x, y, w * 0.92, color=SITE_COL[j], label=lab)
        a.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="none", ecolor="0.25",
                   elinewidth=0.8)
    a.axhline(0, color="0.3", lw=0.8)
    a.set_xticks(range(len(E)))
    a.set_xticklabels([f"PC{int(r.PC)}\n{100 * r.share:.0f}% ({100 * r.share_lo:.0f}–{100 * r.share_hi:.0f}%)"
                       for r in E.itertuples()])
    a.set_ylabel("Loading"); a.set_ylim(-1.05, 1.05)
    a.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    y = E["r_us"].to_numpy()
    b.errorbar(range(len(E)), y, yerr=[y - E["r_us_lo"].to_numpy(), E["r_us_hi"].to_numpy() - y], fmt="o",
               color=GREY, ms=5, elinewidth=1.4)
    b.axhline(0, color="0.3", lw=0.8)
    b.set_xticks(range(len(E))); b.set_xticklabels([f"PC{int(p)}" for p in E.PC]); b.set_xlim(-0.5, len(E) - 0.5)
    b.set_ylim(-1.05, 1.05); b.set_ylabel("Genetic correlation with ultrasound backfat")
    a.set_title("a", loc="left", fontweight="bold"); b.set_title("b", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_eigen")

# ================================================================== B 超背膘与胴体背膘（四性状模型）
if want("us") and need(f"{OUT}/mt/rg.tsv", f"{OUT}/mt/selection_response.tsv"):
    rg = pd.read_csv(f"{OUT}/mt/rg.tsv", sep="\t")
    sel = pd.read_csv(f"{OUT}/mt/selection_response.tsv", sep="\t").set_index("target")
    us = sel["selected_on"].iloc[0]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for i, (k, lab) in enumerate(zip(SITE_KEY, SITE_LAB)):
        r = rg[((rg.trait1 == k) & (rg.trait2 == us)) | ((rg.trait2 == k) & (rg.trait1 == us))].iloc[0]
        y = 2 - i
        lo, hi = r.rg - 1.96 * r.rg_se, r.rg + 1.96 * r.rg_se          # Wald 区间，截断在 [-1, 1]
        a.plot([max(lo, -1), min(hi, 1)], [y, y], color=SITE_COL[i], lw=2)
        a.plot(r.rg, y, "o", color=SITE_COL[i], ms=6)
        if hi > 1:
            a.plot(1, y, marker="|", color=SITE_COL[i], ms=9, mew=2)   # 截断标记
        a.text(r.rg, y + 0.28, f"{r.rg:.2f} ({r.rg_se:.2f})", ha="center", fontsize=8)
        s = sel.loc[k]
        b.barh(y + 0.18, s.correlated_response_mm, xerr=s.cr_se, height=0.32, color=SITE_COL[i],
               error_kw={"elinewidth": 0.9, "ecolor": "0.25"})
        b.barh(y - 0.18, s.direct_response_mm, xerr=s.dr_se, height=0.32, color=SITE_COL[i], alpha=0.35,
               error_kw={"elinewidth": 0.9, "ecolor": "0.25"})
        c.errorbar(s.relative_efficiency, y, xerr=s.re_se, fmt="o", color=SITE_COL[i], ms=6, elinewidth=1.6)
        c.text(s.relative_efficiency, y + 0.28, f"{s.relative_efficiency:.2f} ({s.re_se:.2f})", ha="center", fontsize=8)
    for ax in (a, b, c):
        ax.set_yticks([2, 1, 0]); ax.set_ylim(-0.6, 2.75)
    a.set_yticklabels(SITE_LAB); b.set_yticklabels([]); c.set_yticklabels([])
    a.axvline(1, color="0.3", lw=0.8, ls=":"); a.set_xlim(0, 1.08)
    a.set_xlabel("Genetic correlation with\nultrasound backfat (95% CI)")
    b.set_xlabel("Response per unit of selection\nintensity (mm ± SE)")
    b.barh(np.nan, 0, color="0.35", label="ultrasound"); b.barh(np.nan, 0, color="0.35", alpha=0.35, label="direct")
    b.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, handlelength=1.2,
             columnspacing=1.0)
    c.axvline(1, color="0.3", lw=0.8, ls=":"); c.set_xlim(0, max(1.5, float((sel.relative_efficiency + sel.re_se).max()) + 0.1))
    c.set_xlabel("Response relative to\ndirect selection (± SE)")
    for ax, t in zip((a, b, c), "abc"):
        ax.set_title(t, loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig_us_selection")

# ================================================================== 读入 GWAS 结果（曼哈顿、QQ 共用）
TRAITS = ["bf_shoulder", "bf_lastrib", "bf_lumbar", "bf_mean", "bf_shoulder_ratio", "us_bf", "us_ld", "ph", "L", "a", "b"]
NAMES = {"bf_shoulder": "Shoulder backfat", "bf_lastrib": "Last-rib backfat", "bf_lumbar": "Lumbosacral backfat",
         "bf_mean": "Mean backfat", "bf_shoulder_ratio": "Shoulder ratio", "mv_backfat": "Three sites (mvLMM)",
         "us_bf": "Ultrasound backfat", "us_ld": "Ultrasound loin depth", "ph": "pH", "L": "L*", "a": "a*", "b": "b*"}
R = {}
if want("manhattan") or want("qq"):
    for t in TRAITS:
        f = f"{OUT}/gwas_lmm/{t}.assoc.txt"
        if os.path.exists(f):
            R[t] = read_assoc(f)
    if os.path.exists(f"{OUT}/gwas_mvlmm/mv_backfat.assoc.txt"):
        R["mv_backfat"] = read_assoc(f"{OUT}/gwas_mvlmm/mv_backfat.assoc.txt")

# ================================================================== 曼哈顿图
if want("manhattan") and all(t in R for t in SITE_KEY + ["mv_backfat"]):
    panels = [("bf_shoulder", BLUE), ("bf_lastrib", ORANGE), ("bf_lumbar", GREEN), ("mv_backfat", GREY)]
    ref = R["bf_shoulder"]
    chroms = sorted(ref.chr.unique(), key=lambda c: int(c))
    clen = ref.groupby("chr").ps.max()
    offset, start = {}, 0
    for c in chroms:
        offset[c] = start
        start += clen[c] + 2e7                                         # 染色体间留 20 Mb 空隙
    ymax = max(-np.log10(R[t].p_wald.min()) for t, _ in panels) + 0.8
    fig, axs = plt.subplots(len(panels), 1, figsize=(7.2, 8.4), sharex=True)
    for ax, (t, col) in zip(axs, panels):
        d = R[t].dropna(subset=["p_wald"])
        x = d.ps + d.chr.map(offset)
        y = -np.log10(d.p_wald)
        odd = d.chr.astype(int) % 2 == 1
        ax.scatter(x[odd], y[odd], s=2, color=col, rasterized=True, lw=0)
        ax.scatter(x[~odd], y[~odd], s=2, color="#c8c6c0", rasterized=True, lw=0)
        ax.axhline(-np.log10(THR_SIG), color="#e04545", ls="--", lw=0.8)
        ax.axhline(-np.log10(THR_SUG), color="0.3", ls=":", lw=0.8)
        sig = d[d.p_wald < THR_SIG].sort_values("p_wald")              # 标注显著区域（2 Mb 内只标最强的一个）
        done = []
        for r in sig.itertuples():
            if any(r.chr == c and abs(r.ps - p) < 2e6 for c, p in done):
                continue
            done.append((r.chr, r.ps))
            ax.annotate(f"SSC{r.chr}:{r.ps / 1e6:.1f}", (r.ps + offset[r.chr], -np.log10(r.p_wald)),
                        xytext=(6, 2), textcoords="offset points", fontsize=7.5)
        ax.set_ylim(0, ymax); ax.set_ylabel("−log$_{10}$ P")
        ax.set_title(NAMES[t], loc="left", fontsize=9)
    axs[-1].set_xticks([offset[c] + clen[c] / 2 for c in chroms]); axs[-1].set_xticklabels(chroms, fontsize=7.5)
    axs[-1].set_xlabel("Chromosome")
    fig.tight_layout()
    save(fig, "fig_manhattan")


# ================================================================== 各位点在三个部位的效应
def site_plot(E, name):
    E = E.reset_index(drop=True)
    n = len(E)
    fig, ax = plt.subplots(figsize=(7.2, max(2.2, 0.52 * n + 1.2)))
    k_of = {"S": 0, "R": 1, "L": 2}
    for i, r in E.iterrows():
        y = n - 1 - i
        s = np.sign(r[f"beta_{r.max_site}"]) or 1                      # 等位基因定向：使效应最大的部位为正
        for j, st in enumerate("SRL"):
            ax.errorbar(s * r[f"beta_{st}"], y + 0.22 - 0.22 * j, xerr=1.96 * r[f"se_{st}"], fmt="o", ms=3.5,
                        color=SITE_COL[j], elinewidth=1.1, capsize=0, label=SITE_LAB[j] if i == 0 else None)
        star = "*" if r.bonf_all else ""
        ax.text(1.02, y, pfmt(r.p_het) + star, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5)
        ax.text(1.17, y, pfmt(r.p_het_sd), transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color="0.35")
    ax.axvline(0, color="0.3", lw=0.8)
    labs = [f"SSC{r.chr}:{r.ps / 1e6:.2f} Mb ({SITE_LAB[k_of[r.max_site]].lower()})" for r in E.itertuples()]
    ax.set_yticks(range(n)); ax.set_yticklabels(labs[::-1], fontsize=8)
    ax.set_xlabel("Allele substitution effect (mm, 95% CI); allele oriented to increase backfat at the site "
                  "with the largest effect", fontsize=8)
    ax.text(1.02, n - 0.3, "$P_{het}$", transform=ax.get_yaxis_transform(), fontsize=8)
    ax.text(1.17, n - 0.3, "$P_{het}$ (SD)", transform=ax.get_yaxis_transform(), fontsize=8, color="0.35")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=8)
    ax.set_ylim(-0.6, n - 0.2)
    fig.tight_layout()
    save(fig, name)


if want("site") and need(f"{OUT}/summary/site_heterogeneity.tsv"):
    H = pd.read_csv(f"{OUT}/summary/site_heterogeneity.tsv", sep="\t").sort_values(["chr", "ps"])
    main = H if args.loci == "all" else H[H["level"] == "significant"]
    if len(main):
        site_plot(main, "fig_site_effects")
    if args.loci == "sig" and len(H) > len(main):
        site_plot(H, "figS_site_effects_all")

# ================================================================== SSC13 肩部位点
cond_f = f"{OUT}/conditional/bf_shoulder_cond_{SSC13_LEAD.replace('SSv11.1_', '')}.assoc.txt"
if want("ssc13") and need(cond_f, f"{OUT}/gwas_lmm/bf_shoulder.assoc.txt"):
    lo, hi = SSC13_WIN
    sh = read_assoc(f"{OUT}/gwas_lmm/bf_shoulder.assoc.txt")
    sh = sh[(sh.chr == "13") & sh.ps.between(lo * 1e6, hi * 1e6)].copy()
    cond = read_assoc(cond_f)
    cond = cond[cond.ps.between(lo * 1e6, hi * 1e6)].copy()

    # LD：直接读质控后基因型，计算与主效 SNP 的 r²；核心区间 = r² ≥ 0.8 的 SNP 的范围
    bim = read_bim(f"{OUT}/qc/geno_qc")
    reg = bim[(bim.chr == "13") & bim.ps.between(lo * 1e6, hi * 1e6)]
    G = read_dosage(f"{OUT}/qc/geno_qc", reg.index.to_numpy())
    r2v = r2_with(G[:, list(reg.rs).index(SSC13_LEAD)], G)
    r2 = dict(zip(reg.rs, r2v))
    core_pos = reg.ps.to_numpy()[r2v >= 0.8] / 1e6
    SSC13_CORE = (float(core_pos.min()), float(core_pos.max()))
    wide = reg.ps.to_numpy()[r2v >= 0.5] / 1e6
    print(f"[fig] SSC13 核心 LD 区间（r² ≥ 0.8）: {SSC13_CORE[0]:.2f}–{SSC13_CORE[1]:.2f} Mb；"
          f"r² ≥ 0.5: {wide.min():.2f}–{wide.max():.2f} Mb（限于显示窗口 {lo}–{hi} Mb）")
    sh["r2"] = sh.rs.map(r2).fillna(0)
    cond["r2"] = cond.rs.map(r2).fillna(0)

    genes = []
    if os.path.exists(args.gtf):                                       # 基因轨道：窗口内全部蛋白编码基因
        with open(args.gtf) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                p = line.split("\t", 8)
                if len(p) < 9 or p[2] != "gene" or p[0].replace("chr", "") != "13":
                    continue
                s, e = int(p[3]), int(p[4])
                if e < lo * 1e6 or s > hi * 1e6 or 'gene_biotype "protein_coding"' not in p[8]:
                    continue
                m = re.search(r'gene_name "([^"]+)"', p[8])
                genes.append((s, e, m.group(1) if m else ""))
    else:
        print(f"[fig] 没有找到 GTF（{args.gtf}），SSC13 图不画基因轨道；用 --gtf 指定")
    genes = pd.DataFrame(genes, columns=["start", "end", "name"]).sort_values("start")
    core_genes = genes[(genes.end >= SSC13_CORE[0] * 1e6) & (genes.start <= SSC13_CORE[1] * 1e6)]
    if len(core_genes):
        print("[fig] 核心区间内的蛋白编码基因: " + ", ".join(g for g in core_genes.name if g))

    fig = plt.figure(figsize=(6.8, 6.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.42], width_ratios=[40, 1], hspace=0.38, wspace=0.04)
    ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    axg = fig.add_subplot(gs[2, 0], sharex=ax0); cax = fig.add_subplot(gs[0:2, 1])
    ymax = np.ceil(-np.log10(sh.p_wald.min())) + 0.5
    for ax, d, title in [(ax0, sh, "a   Shoulder backfat, single-SNP LMM"),
                         (ax1, cond, f"b   LMM with the lead SNP SSC13:{int(SSC13_LEAD.split('_')[-1]):,} as covariate")]:
        ax.axvspan(*SSC13_CORE, color="#dbe8f7", alpha=0.6, lw=0)
        dd = d[d.rs != SSC13_LEAD].sort_values("r2")
        sc = ax.scatter(dd.ps / 1e6, -np.log10(dd.p_wald), c=dd.r2, cmap="Blues", vmin=0, vmax=1, s=16,
                        edgecolor="0.3", linewidth=0.3)
        if ax is ax0:
            L = d[d.rs == SSC13_LEAD]
            ax.scatter(L.ps / 1e6, -np.log10(L.p_wald), marker="D", s=50, color="#e04545", zorder=5)
            ax.axhline(-np.log10(THR_SIG), color="#e04545", ls="--", lw=0.8)
            ax.text(SSC13_CORE[1] + 0.07, ymax - 0.7,
                    f"core LD interval (r² ≥ 0.8)\n{SSC13_CORE[0]:.2f}–{SSC13_CORE[1]:.2f} Mb",
                    fontsize=7.5, color="0.3", va="center")
        ax.axhline(-np.log10(THR_SUG), color="0.3", ls=":", lw=0.8)
        ax.set_ylim(0, ymax); ax.set_ylabel("−log$_{10}$ P"); ax.set_title(title, loc="left", fontsize=9)
        plt.setp(ax.get_xticklabels(), visible=False)
    fig.colorbar(sc, cax=cax).set_label("r² with lead SNP")
    for g in genes.itertuples():
        axg.add_patch(plt.Rectangle((g.start / 1e6, 0.55), (g.end - g.start) / 1e6, 0.25, lw=0,
                                    color=ORANGE if g.name == "PPARG" else GREY))
    lab = genes[genes.name.isin(SSC13_LABELS)].copy()
    lab["x"] = (lab.start + lab.end) / 2e6
    lab = lab.sort_values("x")
    merged, last_x = [], -9
    for r in lab.itertuples():                                           # 距离很近的基因合并成 A/B
        if merged and r.x - last_x < 0.08:
            merged[-1] = (merged[-1][0] + "/" + r.name, (merged[-1][1] + r.x) / 2)
        else:
            merged.append((r.name, r.x))
        last_x = r.x
    width_per_char = (hi - lo) / 60
    row_end, rows_y = [], [0.2, -0.25, -0.7]
    for name, x in merged:                                               # 贪心分行，避免标签重叠
        w = len(name) * width_per_char
        k = next((i for i, e in enumerate(row_end) if x - w / 2 > e + 0.05), len(row_end))
        if k == len(row_end):
            row_end.append(0)
        row_end[k] = x + w / 2
        axg.text(x, rows_y[min(k, 2)], name, ha="center", fontsize=7.5, color=ORANGE if name == "PPARG" else "black")
    axg.set_ylim(-0.9 if len(row_end) > 2 else -0.45, 1.0); axg.set_yticks([]); axg.spines["left"].set_visible(False)
    axg.set_xlim(lo, hi); axg.set_xlabel("Position on SSC13 (Mb, Sscrofa11.1)")
    save(fig, "fig_ssc13")

# ================================================================== 补充图：QQ 图
if want("qq") and R:
    order = ["bf_shoulder", "bf_lastrib", "bf_lumbar", "bf_mean", "bf_shoulder_ratio", "mv_backfat",
             "us_bf", "us_ld", "ph", "L", "a", "b"]
    order = [t for t in order if t in R]
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.6))
    for ax, t in zip(axs.flat, order):
        p = np.sort(R[t].p_wald.dropna().to_numpy())
        n = len(p); k = np.arange(1, n + 1)
        lam = np.median(stats.chi2.isf(p, 1)) / stats.chi2.ppf(0.5, 1)   # P 值换算为 χ²(1) 分位数
        e = -np.log10((k - 0.5) / n)
        ax.fill_between(e, -np.log10(stats.beta.ppf(0.975, k, n - k + 1)),
                        -np.log10(stats.beta.ppf(0.025, k, n - k + 1)), color="0.88", lw=0)
        ax.plot(e, -np.log10(p), ".", ms=2, color=BLUE, rasterized=True)
        m = max(e.max(), -np.log10(p[0])) + 0.3
        ax.plot([0, m], [0, m], color="0.3", lw=0.7)
        ax.set_title(f"{NAMES[t]}  (λ = {lam:.2f})", fontsize=7.5)
        ax.tick_params(labelsize=7)
    for ax in axs.flat[len(order):]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("Expected −log$_{10}$ P", fontsize=7.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("Observed −log$_{10}$ P", fontsize=7.5)
    fig.tight_layout()
    save(fig, "figS_qq")

print(f"[fig] 完成：{FIG}")

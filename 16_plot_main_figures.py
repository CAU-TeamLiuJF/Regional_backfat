#!/usr/bin/env python3
"""
16  正文 Fig. 2–5（Fig. 1 为测量部位示意图，另行绘制）（按 animal 要求：宽 175 mm，字号 ≥ 8 pt，TIFF 600 dpi）

用法（在 gwas_pipeline 目录下）:
    source ./config.sh && python3 16_plot_main_figures.py [--formats pdf,tiff,png] [--only fig2,fig3,fig4,fig5]

输出 $OUT/figures/:
    Fig2_genetic_structure   (a) 三个胴体部位遗传协方差矩阵特征分解的载荷与方差占比；(b) 超声背膘与各主成分的遗传相关
                             ← mt/eigen.tsv
    Fig4_site_effects        五个全基因组显著位点在三个部位的效应（按次等位基因定向，与 Table 3 一致），
                             右侧两列为 mm 与 SD 尺度的 P_het，* 表示低于 29 个位点的 Bonferroni 阈值
                             ← summary/site_heterogeneity.tsv（12 步）
    Fig5_ultrasound_selection (a) 超声选择与直接选择的预期反应（mm，± SE）；(b) 相对效率（± SE）
                             ← mt/selection_response.tsv
    Fig3_manhattan           (a)–(e) 三个部位、肩部比例与 mvLMM 五个面板，标注全基因组显著区域
                             ← gwas_lmm/、gwas_mvlmm/
    其余补充图（QQ、SSC13 区域图、全部 29 个位点的效应）继续用 14_plot_figures.py；热图用 heatmap.R。
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = os.environ["OUT"]
ap = argparse.ArgumentParser()
ap.add_argument("--formats", default="pdf,tiff,png")
ap.add_argument("--only", default="")
ap.add_argument("--dpi", type=int, default=600)
args = ap.parse_args()
FIG = f"{OUT}/figures"
os.makedirs(FIG, exist_ok=True)
ONLY = set(args.only.split(",")) if args.only else None
FORMATS = args.formats.split(",")

W = 175 / 25.4                                   # animal：图宽约 175 mm
SITE = ["bf_shoulder", "bf_lastrib", "bf_lumbar"]
SITE_LAB = ["Shoulder", "Last rib", "Lumbosacral"]
COL = ["#2a77d4", "#e8692f", "#1ea672"]
GREY = "#4f4f4c"
plt.rcParams.update({"font.family": "Arial" if "Arial" in {f.name for f in matplotlib.font_manager.fontManager.ttflist}
                     else "DejaVu Sans",
                     "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42})


def want(n):
    return ONLY is None or n in ONLY


def save(fig, name):
    for f in FORMATS:
        kw = {"bbox_inches": "tight"}
        if f in ("tiff", "png"):
            kw["dpi"] = args.dpi if f == "tiff" else 200
        if f == "tiff":
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(f"{FIG}/{name}.{f}", **kw)
    plt.close(fig)
    print(f"[fig] {name}: {', '.join(FORMATS)}")


def panel(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=10)


def pfmt(p):
    m, e = f"{p:.1e}".split("e")
    return f"{m}×10$^{{{int(e)}}}$" if p < 0.01 else f"{p:.3f}"


# =============================== Fig. 2 遗传结构 ===============================
if want("fig2"):
    E = pd.read_csv(f"{OUT}/mt/eigen.tsv", sep="\t")
    E = E[E["scale"] == "mm"].sort_values("PC").reset_index(drop=True)
    names = ["shared", "shoulder vs\nposterior", "last rib vs\nlumbosacral"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [2.1, 1]})
    w = 0.26
    for j, (k, lab) in enumerate(zip(SITE, SITE_LAB)):
        x = np.arange(len(E)) + (j - 1) * w
        y = E[f"load_{k}"].to_numpy()
        lo, hi = E[f"load_{k}_lo"].to_numpy(), E[f"load_{k}_hi"].to_numpy()
        a.bar(x, y, w * 0.9, color=COL[j], label=lab, zorder=2)
        a.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="none",
                   ecolor="0.2", elinewidth=0.8, capsize=1.5, zorder=3)
    a.axhline(0, color="0.3", lw=0.7)
    a.set_xticks(range(len(E)))
    a.set_xticklabels([f"PC{int(r.PC)} ({n})\n{100 * r.share:.0f}% ({100 * r.share_lo:.0f}–{100 * r.share_hi:.0f}%)"
                       for r, n in zip(E.itertuples(), names)])
    a.set_ylabel("Loading")
    a.set_ylim(-1.05, 1.1)
    a.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2)
    y = E["r_us"].to_numpy()
    b.errorbar(range(len(E)), y, yerr=[y - E["r_us_lo"].to_numpy(), E["r_us_hi"].to_numpy() - y], fmt="o",
               color=GREY, ms=5, elinewidth=1.2, capsize=2)
    for i, v in enumerate(y):
        b.text(i + 0.14, v + 0.07, f"{v:.2f}".replace("-", "−"), va="center", fontsize=8)
    b.axhline(0, color="0.3", lw=0.7)
    b.set_xticks(range(len(E)))
    b.set_xticklabels([f"PC{int(p)}" for p in E.PC])
    b.set_xlim(-0.5, len(E) - 0.4)
    b.set_ylim(-1.05, 1.1)
    b.set_ylabel("Genetic correlation with\nultrasound backfat")
    panel(a, "a")
    panel(b, "b")
    fig.tight_layout(w_pad=2)
    save(fig, "Fig2_genetic_structure")

# =============================== Fig. 4 位点的跨部位效应 ===============================
if want("fig4"):
    H = pd.read_csv(f"{OUT}/summary/site_heterogeneity.tsv", sep="\t")
    thr = 0.05 / len(H)                              # 29 个位点的 Bonferroni 阈值
    S = H[H["level"] == "significant"].copy()
    # 按效应模式排序：两种尺度均异质 → 依赖尺度 → 未检出异质
    S["grp"] = np.where((S.p_het < thr) & (S.p_het_sd < thr), 0, np.where((S.p_het < thr) | (S.p_het_sd < thr), 1, 2))
    S = S.sort_values(["grp", "chr", "ps"]).reset_index(drop=True)
    disc = {"bf_shoulder": "shoulder", "bf_lastrib": "last rib", "bf_lumbar": "lumbosacral",
            "bf_shoulder_ratio": "shoulder ratio", "mv_backfat": "three-site mvLMM"}
    n = len(S)
    fig, ax = plt.subplots(figsize=(W, 0.62 * n + 1.0))
    for i, r in S.iterrows():
        y = n - 1 - i
        for j, s in enumerate("SRL"):
            ax.errorbar(r[f"beta_{s}"], y + 0.2 - 0.2 * j, xerr=1.96 * r[f"se_{s}"], fmt="o", ms=3.8, color=COL[j],
                        elinewidth=1.1, capsize=0, label=SITE_LAB[j] if i == 0 else None)
        for k, (col, x) in enumerate((("p_het", 1.03), ("p_het_sd", 1.27))):
            ax.text(x, y, pfmt(r[col]) + ("*" if r[col] < thr else ""), transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8)
    ax.axvline(0, color="0.3", lw=0.7)
    for g in range(1, 3):                            # 组间细分隔线
        idx = np.where(S.grp.to_numpy() == g)[0]
        if len(idx) and idx[0] > 0:
            ax.axhline(n - idx[0] - 0.5, color="0.85", lw=0.6, zorder=0)
    lab = [f"SSC{int(r.chr)}:{r.ps / 1e6:.2f} Mb\n({disc.get(r.top_trait, r.top_trait)}; MAF {r.maf:.2f})"
           for r in S.itertuples()]
    ax.set_yticks(range(n))
    ax.set_yticklabels(lab[::-1])
    ax.set_ylim(-0.6, n - 0.35)
    ax.set_xlabel("Effect of the minor allele (mm, 95% CI)")
    ax.text(1.03, n - 0.3, "$P_{het}$ (mm)", transform=ax.get_yaxis_transform(), fontsize=8)
    ax.text(1.27, n - 0.3, "$P_{het}$ (SD)", transform=ax.get_yaxis_transform(), fontsize=8)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), handlelength=1.2)
    fig.tight_layout()
    fig.subplots_adjust(right=0.68)
    save(fig, "Fig4_site_effects")
    print(f"[fig] Fig. 4 的 Bonferroni 阈值 = 0.05/{len(H)} = {thr:.2e}")

# =============================== Fig. 5 超声选择 ===============================
if want("fig5"):
    R = pd.read_csv(f"{OUT}/mt/selection_response.tsv", sep="\t").set_index("target").loc[SITE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(3)
    a.bar(x - 0.19, R.correlated_response_mm, 0.36, yerr=R.cr_se, color=COL, capsize=2,
          error_kw={"elinewidth": 0.8}, label="Selection on ultrasound backfat")
    a.bar(x + 0.19, R.direct_response_mm, 0.36, yerr=R.dr_se, color=COL, alpha=0.35, capsize=2,
          error_kw={"elinewidth": 0.8}, label="Direct selection on the site")
    a.set_xticks(x)
    a.set_xticklabels(SITE_LAB)
    a.set_ylabel("Expected reduction in backfat (mm)\nper unit of selection intensity")
    h = [plt.Rectangle((0, 0), 1, 1, color="0.35"), plt.Rectangle((0, 0), 1, 1, color="0.35", alpha=0.35)]
    a.legend(h, ["Selection on ultrasound backfat", "Direct selection on the site"], frameon=False,
             loc="upper left", handlelength=1.2)
    a.set_ylim(0, float((R[["correlated_response_mm", "direct_response_mm"]].to_numpy()
                         + R[["cr_se", "dr_se"]].to_numpy()).max()) * 1.35)
    b.errorbar(x, R.relative_efficiency, yerr=R.re_se, fmt="o", ms=6, color=GREY, elinewidth=1.2, capsize=2)
    for i, (v, s) in enumerate(zip(R.relative_efficiency, R.re_se)):
        b.text(i + 0.12, v, f"{v:.2f}", va="center", fontsize=8)
    b.axhline(1, color="0.3", lw=0.7, ls=":")
    b.set_xticks(x)
    b.set_xticklabels(["Shoulder", "Last\nrib", "Lumbo-\nsacral"])
    b.set_xlim(-0.5, 2.6)
    b.set_ylim(0, max(1.6, float((R.relative_efficiency + R.re_se).max()) + 0.1))
    b.set_ylabel("Response relative to\ndirect selection")
    panel(a, "a")
    panel(b, "b")
    fig.tight_layout(w_pad=1.5)
    save(fig, "Fig5_ultrasound_selection")

# =============================== Fig. 3 曼哈顿图（五个面板）===============================
if want("fig3"):
    meff = float(open(f"{OUT}/qc/meff.txt").read().split()[0])
    sig, sug = 0.05 / meff, 1 / meff
    panels = [("bf_shoulder", "Shoulder backfat", COL[0]), ("bf_lastrib", "Last-rib backfat", COL[1]),
              ("bf_lumbar", "Lumbosacral backfat", COL[2]), ("bf_shoulder_ratio", "Shoulder ratio", "#8a5bb5"),
              ("mv_backfat", "Three sites (multivariate)", GREY)]
    D = {}
    for t, _, _ in panels:
        f = f"{OUT}/gwas_mvlmm/mv_backfat.assoc.txt" if t == "mv_backfat" else f"{OUT}/gwas_lmm/{t}.assoc.txt"
        if os.path.exists(f):
            d = pd.read_csv(f, sep="\t", dtype={"chr": str})
            D[t] = d.dropna(subset=["p_wald"])
    panels = [p for p in panels if p[0] in D]
    ref = D[panels[0][0]]
    chroms = sorted(ref.chr.unique(), key=int)
    clen = ref.groupby("chr").ps.max()
    off, s0 = {}, 0
    for c in chroms:
        off[c] = s0
        s0 += clen[c] + 2e7
    ymax = max(-np.log10(D[t].p_wald.min()) for t, _, _ in panels) + 1.0
    fig, axs = plt.subplots(len(panels), 1, figsize=(W, 1.75 * len(panels)), sharex=True)
    for k, (ax, (t, name, col)) in enumerate(zip(np.atleast_1d(axs), panels)):
        d = D[t]
        x = d.ps + d.chr.map(off)
        y = -np.log10(d.p_wald)
        odd = d.chr.astype(int) % 2 == 1
        ax.scatter(x[odd], y[odd], s=2, color=col, lw=0, rasterized=True)
        ax.scatter(x[~odd], y[~odd], s=2, color="#c8c6c0", lw=0, rasterized=True)
        ax.axhline(-np.log10(sig), color="#e04545", ls="--", lw=0.7)
        ax.axhline(-np.log10(sug), color="0.3", ls=":", lw=0.7)
        done = []
        for r in d[d.p_wald < sig].sort_values("p_wald").itertuples():
            if any(r.chr == c and abs(r.ps - p) < 2e6 for c, p in done):
                continue
            done.append((r.chr, r.ps))
            ax.annotate(f"SSC{r.chr}:{r.ps / 1e6:.1f}", (r.ps + off[r.chr], -np.log10(r.p_wald)),
                        xytext=(4, 1), textcoords="offset points", fontsize=8)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("−log$_{10}$ $P$")
        ax.set_title(f"({'abcde'[k]}) {name}", loc="left", fontsize=8.5)
    axs[-1].set_xticks([off[c] + clen[c] / 2 for c in chroms])
    axs[-1].set_xticklabels(chroms)
    axs[-1].set_xlabel("Chromosome")
    fig.tight_layout(h_pad=0.6)
    save(fig, "Fig3_manhattan")

print(f"[fig] 完成：{FIG}")

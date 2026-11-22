# GWAS pipeline for regional backfat thickness in DLY pigs

Analysis code for the manuscript *Regional genetic heterogeneity of backfat thickness
and its implications for selection in commercial crossbred pigs*.

The pipeline goes from raw phenotypes and PLINK genotypes to the tables and figures of
the paper: phenotype cleaning, genotype quality control, genomic relationship matrix and
litter/pen adjustment, single-trait LMM GWAS, three-site mvLMM GWAS, variance components
(GCTA), a four-trait REML with decomposition of the genetic covariance matrix, locus-level
tests of equal effects across sites, conditional analyses, and figure preparation.

## Requirements

| Software | Version | Used for |
| --- | --- | --- |
| PLINK 2.0 | alpha 3 or later | quality control, LD pruning |
| GEMMA | 0.98.x | single-trait LMM and mvLMM GWAS |
| GCTA | 1.94 or later | variance components and bivariate correlations |
| DMU | 6 (optional) | independent fit of the four-trait model |
| Python 3 | 3.8 or later | numpy, pandas, scipy, matplotlib, openpyxl |
| R | 4.x (optional) | heat map drawing |

Python packages are listed in `requirements.txt`.

## Quick start

```bash
git clone <this repository>
cd gwas_pipeline
chmod +x *.sh
vi config.sh          # set WORK, the software paths and ID_COL
bash run_all.sh       # or run the steps one by one
```

Every step reads its settings from `config.sh`; see the comments there for the
meaning of each option.

## Data

Anonymised genotypes and phenotypes are archived separately (DOI in the paper). The
pipeline expects the phenotype tables and the PLINK binary files in `$WORK`, as set
in `config.sh`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Licence

MIT; see `LICENSE`.

---

# 区域背膘 GWAS 流程

对应研究方案第 4–6.3 节：表型清洗 → 基因型质控 → 亲缘矩阵与窝/栏校正 → 单性状 LMM → 三部位 mvLMM → 汇总出图。

## 需要的软件

| 软件 | 版本 | 用途 |
| --- | --- | --- |
| GCTA | 1.94 及以上 | 遗传参数（09 步） |
| DMU | 6（`module load dmu`，提供 `r_dmuai`） | 四性状模型对照（10 步，可选） |
| PLINK 2.0 | alpha 3 及以上 | 质控、LD 剪枝（02 步） |
| GEMMA | 0.98.x（需支持 `-outdir`、`-snps`） | LMM / mvLMM（04、05 步） |
| Python 3 | ≥ 3.8 | 01、03、06 步 |
| Python 包 | numpy、pandas、scipy、matplotlib、openpyxl | 读 Excel、REML、画图 |

缺 Python 包时：`pip install --user numpy pandas scipy matplotlib openpyxl`
GEMMA 可直接下载静态版：`gemma-0.98.5-linux-static-AMD64.gz`（GitHub genetics-statistics/GEMMA 的 releases 页面），解压后 `chmod +x`。

## 运行

```bash
cd gwas_pipeline
vi config.sh            # 确认 PLINK2、GEMMA 路径和 ID_COL
bash run_all.sh         # 或逐步运行：python3 01_prep_pheno.py、bash 02_geno_qc.sh ……
```

结果目录由 `config.sh` 的 `RUN_TAG` 决定：默认 `nohwe` → `gwas_nohwe/`（不做 HWE 过滤）；原先带 HWE 过滤的结果在 `gwas/`，不会被覆盖。

每步日志在 `$OUT/logs/`。只改了模型参数（如 N_PC、LOCO）时，从 03 步开始重跑即可。

## 每一步做什么

| 步骤 | 内容 | 主要输出（`$OUT` = `.../backfat_deposition/gwas_<RUN_TAG>`） |
| --- | --- | --- |
| 01 | 合并两张表；pH/肉色剔除超范围值和重复间离群值后取均值；稳健 z>5 置缺失；生成平均背膘、肩部占比 | `pheno/pheno_clean.tsv`、`cleaning_log.tsv`、`repeatability.tsv` |
| 02 | 常染色体，个体/SNP 缺失 ≤ 0.1，MAF ≥ 0.05；HWE 过滤默认关闭（`QC_HWE` 留空）；LD 剪枝得到 M_eff；逐步过滤计数和 HWE 诊断 | `qc/geno_qc.*`、`qc/meff.txt`、`qc/qc_counts.tsv`、`qc/hwe_diagnostic.tsv` |
| 03 | VanRaden G、LOCO 矩阵、PCA；G 与系谱对照；REML 拟合 G+窝+栏，LRT 显著的窝/栏效应从表型中扣除 | `grm/`、`gemma_in/variance_components.tsv` |
| 04 | GEMMA `-lmm 4`，协变量：性别、结测日期、宰前活重（背膘/眼肌类）、可选 PC | `gwas_lmm/<trait>.assoc.txt` |
| 05 | GEMMA mvLMM，三部位背膘联合 | `gwas_mvlmm/mv_backfat.assoc.txt` |
| 06 | λ、曼哈顿/QQ 图、主效 SNP（±LEAD_WIN_KB 合并）、三部位效应并列 | `summary/` |
| 07 | 逐个体系谱核对：记录父本/窝是否是基因组亲缘最高的那个；识别对调个体 | `grm/parentage_flagged.tsv` |
| 08 | SSC7 VRTN 区域：肋骨数 GWAS；各性状加/不加肋骨数协变量对比 | `vrtn_check/vrtn_region_compare.tsv` |
| 09 | GCTA 遗传参数：h²、两两 rg（含 SE）、rg=1 / rg=0 检验、表型/残差相关、论文表 2、选择效率 | `gp/table_h2.tsv`、`table_rg.tsv`、`table2_matrix.tsv` |
| 12 | 部位间效应相等检验（P_het，mm 和标准差两种尺度）；位点按规则合并，不手工挑选；LD 区间 | `summary/site_heterogeneity.tsv` |
| 13 | 条件分析（`COND_PAIRS`），含两个 SNP 间的 r² | `conditional/conditional_summary.tsv` |
| 14 | 论文图 | `figures/` |
| 10 | 四性状模型（三部位 + B 超）：完整 G 矩阵、特征分解、遗传相关相等的似然比检验；DMU 对照 | `mt/rg.tsv`、`tests.tsv`、`eigen.tsv`、`selection_response.tsv`、`params.tsv` |

## 先看这几个文件

1. `pheno/cleaning_log.tsv`：被置缺失的记录，核对原始记录后可在 01 步调整阈值（`REP_K`、`Z_OUT` 环境变量）。
2. `grm/pedigree_check.tsv` 和 `pedigree_flagged_pairs.tsv`：系谱和基因组亲缘不符的个体对。
3. `summary/lambda.tsv`：默认 LOCO=0；λ 仍 > 1.05 时把 `N_PC` 改成 3–5，从 03 步重跑。
4. `summary/lead_snps.tsv`、`site_effects.tsv`：论文表 3 和部位特异性分析的原始数据。

## 说明

- 03 步的 h² 只用于决定是否校正窝/栏效应；论文里的遗传参数（方案 6.2）用 DMU/HIBLUP 单独估计。
- `site_effects.tsv` 里的部位间效应差异检验没有考虑部位间残差相关，只作筛查；正式比较用 mvLMM 结果。
- 基因型缺失由 GEMMA 用均值填充；如需 Beagle 填充，在 02 步之后替换 `qc/geno_qc.*` 即可。

## 10 步：四性状模型

```bash
python3 10_selftest.py      # 先做一次：模拟数据自检（梯度、参数估回、约束检验），不需要真实数据
bash 10_multitrait.sh       # 正式运行；依赖 01、02、09 步的输出
```

- `mtreml.py` 是自写的多性状 REML（稠密矩阵）。无约束模型同时交给 DMU 估计，两边逐个参数对照，
  差异写在 `mt/params.tsv` 的 `diff_in_se` 列（单位：标准误）；接近 0 说明两个程序给出同一个解。
- 带约束的模型（两个遗传相关相等）DMU 做不了，只由 `mtreml.py` 拟合；检验统计量 2(L1 − L0)，
  自由度 = 约束个数。要检验别的组合，改 `config.sh` 里的 `MT_TESTS`。
- 栏/窝效应进入哪些性状默认跟 09 步单性状结果一致；若日志提示某个效应“在参数空间边界上”，
  用 `MT_PEN_TRAITS` / `MT_LITTER_TRAITS` 把它从方差接近 0 的性状里去掉再跑。
- 质控改动（例如去掉 HWE 过滤）后要删掉 `gp/inputs/G.grm.*` 让 09 步重算 GRM，再跑 10 步。
- `eigen.tsv` 的区间是按参数渐近分布抽样的近似区间，不是自助法区间。

## 不做 HWE 过滤的重跑与对照（11 步）

```bash
bash run_all.sh                    # 默认 RUN_TAG=nohwe、QC_HWE 留空：全流程重跑到 gwas_nohwe/，最后自动与 gwas/ 对照
python3 11_compare_runs.py         # 单独重做对照（需先 source config.sh）
RUN_TAG= QC_HWE=1e-10 bash run_all.sh   # 需要时：按原先的 HWE 过滤重跑到 gwas/
```

- `qc/qc_counts.tsv`：两种方案下逐步过滤的 SNP 数，方法部分直接引用。
- `qc/hwe_diagnostic.tsv`：按 P < 1e-10 会被删掉的 SNP，带观测/期望杂合度和偏离方向。杂合过多在三元杂交后代中是预期现象；
  杂合过少的位点若恰好成为主效 SNP，需要单独核对分型质量。
- `compare_vs_ref/summary.txt`：SNP 数、阈值、λ、遗传力、遗传相关、主效 SNP、四性状模型在两套结果间的差异，补充材料的敏感性分析表从这里取。

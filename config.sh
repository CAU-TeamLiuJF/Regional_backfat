#!/usr/bin/env bash
# ============================================================
# 区域背膘 GWAS 流程 —— 全局配置（所有步骤共用）
# 只需改这一个文件；其余脚本从这里读取路径和参数。
# ============================================================

# ---------- 输入 ----------
export WORK=/storage1/suy/research/backfat_deposition
export GENO_PREFIX=$WORK/geno                         # geno.bed/.bim/.fam
export PHENO_SLAUGHTER=$WORK/肉质表型.txt              # 屠宰表型（制表符分隔）
export PHENO_TEST=$WORK/pheno_test.XLSX         # 测定数据（结测体重/B超/栏/系谱），改成实际文件名

# ---------- 输出 ----------
# RUN_TAG 区分不同质控方案的结果目录，互不覆盖：
#   RUN_TAG=nohwe（默认）→ $WORK/gwas_nohwe ：不做 HWE 过滤（主分析）
#   RUN_TAG=            → $WORK/gwas       ：原先带 HWE 过滤的结果（配合 QC_HWE=1e-10）
# 两者都可以在命令行临时指定，例如:  RUN_TAG= QC_HWE=1e-10 bash run_all.sh
export RUN_TAG=${RUN_TAG-nohwe}
export OUT=$WORK/gwas${RUN_TAG:+_$RUN_TAG}
export REF_OUT=${REF_OUT-$WORK/gwas}                  # 11 步对照用的参考结果（原先带 HWE 过滤的那一套）

# ---------- 软件 ----------
export PLINK2=/storage1/suy/software/plink2           # 按实际路径修改
export GEMMA=/storage1/suy/software/gemma-0.98.5                                   # GEMMA >= 0.98（需支持 -outdir 和 -snps）
export GCTA=/storage1/suy/software/gcta64             # 09 步遗传参数
export PYTHON=python3                                 # 需 numpy pandas scipy matplotlib openpyxl

# ---------- 个体 ID ----------
# 表型表里与 geno.fam 第 2 列（IID）对应的列：个体号 或 耳缺号（耳牌号）
export ID_COL=个体号

# ---------- 基因型质控 ----------
export CHR_SET=18          # 猪常染色体数
export QC_MIND=0.10        # 个体缺失率上限
export QC_GENO=0.10        # SNP 缺失率上限
export QC_MAF=0.05         # GWAS 用 MAF 下限（n≈500）
export QC_HWE=${QC_HWE-}    # HWE 过滤阈值；留空 = 不过滤（三元杂交群体本身不满足 HWE，过滤会删掉品种间频率差异大的真实位点）
export QC_HWE_REF=1e-10    # 只用于诊断：按这个阈值会被删掉的 SNP 列在 qc/hwe_diagnostic.tsv 里
export PRUNE="50 5 0.2"    # --indep-pairwise 参数；剪枝后 SNP 数作为有效独立标记数 M_eff

# ---------- 模型 ----------
export N_PC=0              # GWAS 中加入的 PC 个数；λ 偏高时改为 3–5
export LOCO=0              # 0 = 全基因组一个亲缘矩阵（默认，保守）；1 = LOCO。本群体全同胞家系大，LOCO 使 λ 偏高
export LRT_P=0.05          # 窝/栏随机效应的 LRT 保留阈值
export THREADS=8
export LEAD_WIN_KB=2000     # 06 步合并主效 SNP 的窗口（±kb）；猪 LD 范围较长

# 单性状 GWAS 的性状清单：名称会对应 01 步生成的列名
export TRAITS="bf_shoulder bf_lastrib bf_lumbar bf_mean bf_shoulder_ratio us_bf us_ld ph L a b"
# 以宰前活重为协变量的性状（其余性状不加体重）
export WEIGHT_TRAITS="bf_shoulder bf_lastrib bf_lumbar bf_mean bf_shoulder_ratio us_bf us_ld"
# 多性状 GWAS（mvLMM）的性状组合
export MV_TRAITS="bf_shoulder bf_lastrib bf_lumbar"

# ---------- 遗传参数（09 步，GCTA）----------
export GP_TRAITS="$TRAITS"                 # 参与估计的性状
export GP_SCENARIOS="weight age none"      # 单性状情景：宰前活重 / 结测日龄 / 不加；第一个为主结果
export GP_BIVAR_SCENARIOS="weight age none"         # 双性状只跑主情景；要做敏感性分析可改为 "weight age none"
export GP_US_TRAIT=us_bf                   # 选择效率：以 B 超背膘为选择性状
export GP_SITE_TRAITS="bf_shoulder bf_lastrib bf_lumbar bf_mean"
export GP_REUSE=1                         # 1 = 已有且模型一致的 GCTA 结果直接复用，只重跑需要的部分

# ---------- 四性状模型（10 步：mtreml + DMU）----------
export MT_TRAITS="bf_shoulder bf_lastrib bf_lumbar us_bf"   # 胴体三部位 + B 超（B 超性状名取 GP_US_TRAIT）
export MT_COVAR=weight          # 协变量情景：weight / age / none（敏感性分析时改这里，输出目录不变，注意另存结果）
export MT_PEN_TRAITS=auto       # 栏效应进入哪些性状：auto = 按 09 步单性状 LRT 结果；也可直接写性状名，或 none
export MT_LITTER_TRAITS=auto    # 窝效应同上
export MT_GDIAG=0.001           # G 对角线加的小量（DMU 需要 G 逆；GCTA 的 G 不满秩）
export MT_RUN_DMU=1             # 1 = 同一模型交给 DMU 独立估计并对照；0 = 只跑 mtreml
export DMU_MODULE=dmu           # module load 的名字；不用 module 时留空
export DMU_RUN=r_dmuai          # DMU 的运行脚本名（有的安装叫 run_dmuai）
export MT_DMU_START=mtreml      # DMU 初值：mtreml = 用 mtreml 的收敛解；simple = 对角线初值（可能报 AI 矩阵非正定）
export DMU_METHOD=1             # $ANALYSE 的方法号：1 = AI-REML；不收敛时试 31（先 EM 再 AI）
export MT_NDRAW=20000           # 特征分解置信区间的抽样次数
# 似然比检验：每项为 “性状:性状=性状:性状[=性状:性状]”，表示这些遗传相关相等；空格分隔多项
export MT_TESTS="us_bf:bf_shoulder=us_bf:bf_lumbar us_bf:bf_shoulder=us_bf:bf_lastrib us_bf:bf_shoulder=us_bf:bf_lastrib=us_bf:bf_lumbar bf_shoulder:bf_lumbar=bf_lastrib:bf_lumbar"

# ---------- 位点效应相等检验、条件分析、作图（12–14 步）----------
# 12 步：哪些分析的主效 SNP 进入“部位间效应是否相等”的检验（达到提示阈值的全部位点，按 LEAD_WIN_KB 合并）
export HET_DISCOVERY="bf_shoulder bf_lastrib bf_lumbar mv_backfat bf_shoulder_ratio"
# 13 步：条件分析的 SNP 对，“性状:SNP1:SNP2”，每对正反各跑一次
export COND_PAIRS="bf_shoulder:SSv11.1_chr13_65018737:SSv11.1_chr13_69223353 bf_shoulder_ratio:SSv11.1_chr9_38500085:SSv11.1_chr9_31697937 bf_lumbar:SSv11.1_chr1_6883077:SSv11.1_chr1_20528214"
# 14 步：SSC13 区域图的基因注释
export GTF=/storage1/suy/research/fcr_gwas/Sus_scrofa.Sscrofa11.1.113.chr.gtf

#!/usr/bin/env bash
# 依次运行全部步骤；也可以单独运行某一步：bash 04_gwas_lmm.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
mkdir -p "$OUT/logs"

step () { echo "===== $1 ====="; shift; "$@" 2>&1 | tee "$OUT/logs/$(date +%m%d_%H%M)_$STEP.log"; }

STEP=01; step "01 表型整理"       $PYTHON 01_prep_pheno.py
STEP=02; step "02 基因型质控"     bash 02_geno_qc.sh
STEP=03; step "03 亲缘矩阵与校正" $PYTHON 03_grm_reml_adjust.py
STEP=04; step "04 单性状 GWAS"    bash 04_gwas_lmm.sh
STEP=05; step "05 多性状 GWAS"    bash 05_gwas_mvlmm.sh
STEP=06; step "06 结果汇总"       $PYTHON 06_summarize.py
STEP=08; step "08 VRTN 区域核对"  $PYTHON 08_vrtn_check.py
STEP=09; step "09 遗传参数"       $PYTHON 09_genetic_parameters.py
STEP=10; step "10 四性状模型"     bash 10_multitrait.sh
STEP=12; step "12 位点效应相等检验" $PYTHON 12_site_heterogeneity.py
STEP=13; step "13 条件分析"       $PYTHON 13_conditional.py
STEP=14; step "14 作图"           $PYTHON 14_plot_figures.py
if [ -d "$REF_OUT/qc" ] && [ "$REF_OUT" != "$OUT" ]; then
  STEP=11; step "11 与参考结果对照" $PYTHON 11_compare_runs.py
fi

#!/usr/bin/env bash
# 02  基因型质控 + LD 剪枝（有效独立标记数 M_eff）
#     输入: $GENO_PREFIX.{bed,bim,fam}、$OUT/pheno/keep.txt
#     输出: $OUT/qc/geno_qc.{bed,bim,fam}、$OUT/qc/prune.prune.in、$OUT/qc/meff.txt
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
source "$SCRIPT_DIR/config.sh"
mkdir -p "$OUT/qc"
cd "$OUT/qc"

# 1) 只保留有表型的个体、常染色体；缺失率、MAF 过滤；HWE 过滤仅在 QC_HWE 非空时进行
#    没有 ID 的 SNP（"."）用 染色体:位置 命名，避免 GEMMA 输出里 ID 重复
HWE_ARG=""
if [ -n "${QC_HWE:-}" ]; then HWE_ARG="--hwe $QC_HWE"; echo "[02] HWE 过滤: P < $QC_HWE 的 SNP 被剔除"
else echo "[02] 不做 HWE 过滤"; fi
$PLINK2 --bfile "$GENO_PREFIX" \
  --keep "$OUT/pheno/keep.txt" \
  --chr-set "$CHR_SET" --allow-extra-chr --chr 1-"$CHR_SET" \
  --mind "$QC_MIND" --geno "$QC_GENO" --maf "$QC_MAF" $HWE_ARG \
  --set-missing-var-ids @:# \
  --make-bed --threads "$THREADS" --out geno_qc

# 1b) 诊断：逐步过滤的 SNP 数（论文方法部分用），以及按 QC_HWE_REF 会被 HWE 删掉的 SNP 清单
#     这一步失败不影响后续分析
$PLINK2 --bfile "$GENO_PREFIX" \
  --keep "$OUT/pheno/keep.txt" \
  --chr-set "$CHR_SET" --allow-extra-chr --chr 1-"$CHR_SET" \
  --mind "$QC_MIND" --set-missing-var-ids @:# \
  --missing variant-only --freq --hardy \
  --threads "$THREADS" --out prefilter > /dev/null \
  && $PYTHON "$SCRIPT_DIR/02b_hwe_diagnostic.py" \
  || echo "[02] 诊断步骤未完成（不影响后续分析）；请把 $OUT/qc/prefilter.log 发给我"

# 2) SNP ID 重复检查（重复 ID 会让 GEMMA 的 -snps 和结果汇总出错）
ndup=$(cut -f2 geno_qc.bim | sort | uniq -d | wc -l)
if [ "$ndup" -gt 0 ]; then
  echo "[02] 发现 $ndup 个重复 SNP ID，改用 染色体:位置:REF:ALT 重新命名"
  $PLINK2 --bfile geno_qc --chr-set "$CHR_SET" --set-all-var-ids @:#:\$r:\$a \
    --make-bed --out geno_qc_tmp
  for e in bed bim fam; do mv geno_qc_tmp.$e geno_qc.$e; done
fi

# 3) LD 剪枝：剪枝后的 SNP 数作为 M_eff，显著阈值 = 0.05 / M_eff，提示阈值 = 1 / M_eff
$PLINK2 --bfile geno_qc --chr-set "$CHR_SET" \
  --indep-pairwise $PRUNE --threads "$THREADS" --out prune
wc -l < prune.prune.in > meff.txt

echo "[02] 质控后: $(wc -l < geno_qc.fam) 个体, $(wc -l < geno_qc.bim) SNP；M_eff = $(cat meff.txt)"

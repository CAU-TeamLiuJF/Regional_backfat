#!/usr/bin/env bash
# 05  多性状 GWAS（GEMMA mvLMM，Wald 检验）：三个部位背膘联合扫描
#     用全基因组亲缘矩阵（mvLMM 不做 LOCO）；三个性状都有记录的个体才进入分析
#     输出: $OUT/gwas_mvlmm/mv_backfat.assoc.txt
set -euo pipefail
source "$(dirname "$0")/config.sh"
IN=$OUT/gemma_in
RES=$OUT/gwas_mvlmm
mkdir -p "$RES"

idx=""; covs=""
for t in $MV_TRAITS; do
  idx="$idx $(awk -v t="$t" '$1==t{print $2}' "$IN/trait_index.tsv")"
  covs="$covs $(awk -v t="$t" '$1==t{print $3}' "$IN/trait_index.tsv")"
done
cov=$(echo $covs | tr ' ' '\n' | sort -u)
if [ "$(echo "$cov" | wc -l)" -ne 1 ]; then
  echo "[05] MV_TRAITS 中的性状协变量不一致（有的加体重有的不加），请调整 WEIGHT_TRAITS"; exit 1
fi

$GEMMA -bfile "$OUT/qc/geno_qc" -p "$IN/pheno.txt" -n $idx -c "$IN/$cov" \
  -k "$OUT/grm/K_all.txt" -lmm 1 -maf "$QC_MAF" -miss "$QC_GENO" \
  -outdir "$RES" -o mv_backfat > "$RES/mv_backfat.stdout" 2>&1

echo "[05] mvLMM 完成（性状:$MV_TRAITS，列号:$idx）: $(($(wc -l < "$RES/mv_backfat.assoc.txt") - 1)) SNP"

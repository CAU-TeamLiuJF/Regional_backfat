#!/usr/bin/env bash
# 04  单性状 GWAS（GEMMA LMM，-lmm 4 同时输出 Wald/LRT/Score 检验）
#     LOCO=1：每条染色体用“去掉该染色体”的亲缘矩阵，只检验该染色体上的 SNP，然后合并
#     输出: $OUT/gwas_lmm/<trait>.assoc.txt
set -euo pipefail
source "$(dirname "$0")/config.sh"
IN=$OUT/gemma_in
RES=$OUT/gwas_lmm
TMP=$RES/tmp
mkdir -p "$RES" "$TMP"
BFILE=$OUT/qc/geno_qc
CHRS=$(cut -f1 "$BFILE.bim" | sort -n | uniq)

run_trait () {
  local trait=$1
  local idx cov
  idx=$(awk -v t="$trait" '$1==t{print $2}' "$IN/trait_index.tsv")
  cov=$(awk -v t="$trait" '$1==t{print $3}' "$IN/trait_index.tsv")
  [ -z "$idx" ] && { echo "[04] 未找到性状 $trait"; return 1; }

  if [ "$LOCO" = "1" ]; then
    for c in $CHRS; do
      $GEMMA -bfile "$BFILE" -p "$IN/pheno.txt" -n "$idx" -c "$IN/$cov" \
        -k "$OUT/grm/K_loco_$c.txt" -snps "$OUT/grm/snps_$c.txt" \
        -lmm 4 -maf "$QC_MAF" -miss "$QC_GENO" \
        -outdir "$TMP" -o "${trait}_chr$c" > "$TMP/${trait}_chr$c.stdout" 2>&1
    done
    # 合并各染色体结果（保留第一个文件的表头）
    awk 'FNR==1 && NR!=1 {next} {print}' $(for c in $CHRS; do echo "$TMP/${trait}_chr$c.assoc.txt"; done) \
      > "$RES/$trait.assoc.txt"
    cp "$TMP/${trait}_chr$(echo $CHRS | cut -d' ' -f1).log.txt" "$RES/$trait.log.txt"
  else
    $GEMMA -bfile "$BFILE" -p "$IN/pheno.txt" -n "$idx" -c "$IN/$cov" \
      -k "$OUT/grm/K_all.txt" -lmm 4 -maf "$QC_MAF" -miss "$QC_GENO" \
      -outdir "$RES" -o "$trait" > "$TMP/$trait.stdout" 2>&1
  fi
  echo "[04] $trait 完成: $(($(wc -l < "$RES/$trait.assoc.txt") - 1)) SNP"
}

# 性状之间并行（每个 GEMMA 进程单线程）；THREADS 控制同时运行的性状数
export -f run_trait
export IN RES TMP BFILE CHRS
printf '%s\n' $TRAITS | xargs -P "$THREADS" -I{} bash -c 'run_trait {}'

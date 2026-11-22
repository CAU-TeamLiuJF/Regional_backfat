#!/usr/bin/env bash
# 10  四性状模型（三部位胴体背膘 + B 超背膘）：完整 G 矩阵、特征分解、遗传相关相等的检验
#     需要先跑完 01、02、09 步（用到 qc/geno_qc.fam、pheno/pheno_clean.tsv、gp/inputs/G.grm.*、gp/table_h2.tsv）
#     用法:  bash 10_multitrait.sh            # 正式运行
#            python3 10_selftest.py           # 只做模拟数据自检，不需要真实数据和 DMU
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
mkdir -p "$OUT/mt" "$OUT/logs"

# DMU：集群上用 module 加载；没有 module 命令或加载失败时继续（脚本会提示并只跑 mtreml 部分）
if [ "${MT_RUN_DMU:-1}" = "1" ] && [ -n "${DMU_MODULE:-}" ]; then
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /etc/profile.d/lmod.sh; do
      [ -f "$f" ] && { set +u; source "$f"; set -u; break; }
    done
  fi
  set +u; module load "$DMU_MODULE" 2>/dev/null || echo "[10] module load $DMU_MODULE 失败，请手工加载后重跑"; set -u
fi

export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
$PYTHON 10_multitrait_gmatrix.py 2>&1 | tee "$OUT/logs/$(date +%m%d_%H%M)_10.log"

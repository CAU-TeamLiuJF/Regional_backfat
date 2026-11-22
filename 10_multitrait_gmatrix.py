#!/usr/bin/env python3
"""
10  四性状模型（三部位胴体背膘 + B 超背膘）：完整 G 矩阵、特征分解、遗传相关相等的似然比检验

    模型   y_a = X b_a + g_a + pen_a + litter_a + e_a      （a = 各性状）
      固定效应: 性别、结测日期（类别）、体重（或日龄，MT_COVAR），每个性状各一套系数
      随机效应: g ~ N(0, Σg ⊗ G)；栏、窝只进入 09 步单性状 LRT 保留了它们的性状（可在 config 里改）
                e ~ N(0, Σe ⊗ I)
      G 用 09 步的 GCTA GRM（与论文表 2 一致），对角线加 MT_GDIAG 使其可逆（DMU 需要 G 逆）

    做四件事
      A. 无约束四性状 REML（mtreml.py）→ Σg、h²、rg 及标准误；与 09 步两两估计对照
      B. 同一模型交给 DMU（DMUAI）独立估计，逐个参数对照（MT_RUN_DMU=0 可跳过）
      C. 似然比检验（MT_TESTS）：例如 rg(B超,肩) = rg(B超,腰荐)，统计量 2(L1 − L0) ~ χ²(约束个数)
      D. 三个胴体部位 Σg 的特征分解：各遗传主成分的方差占比、载荷、与 B 超育种值的相关；
         另给出按四性状估计值计算的选择反应（论文式 6、7）

    输入: $OUT/qc/geno_qc.fam、$OUT/pheno/pheno_clean.tsv、$OUT/gp/inputs/G.grm.*、$OUT/gp/table_h2.tsv
    输出: $OUT/mt/
      params.tsv              全部（协）方差组分：估计值、SE、DMU 估计值
      G_matrix.tsv            Σg（mm²）
      h2.tsv                  各性状 Vp、h²、栏/窝方差比
      rg.tsv                  遗传相关 ± SE、表型相关、残差相关；并列 09 步的两两估计
      tests.tsv               似然比检验
      eigen.tsv               特征分解（原单位 mm 与遗传标准差标准化两种尺度），含近似 95% 区间
      selection_response.tsv  以 B 超为选择性状的相关反应、直接选择反应、相对效率 ± SE
      dmu/                    DMU 的输入、输出文件
"""
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtreml import MTReml, delta_se  # noqa: E402

OUT = os.environ["OUT"]
GCTA = os.environ.get("GCTA", "gcta64")
CHR_SET = os.environ.get("CHR_SET", "18")
THREADS = os.environ.get("THREADS", "8")
TRAITS = os.environ.get("MT_TRAITS", "bf_shoulder bf_lastrib bf_lumbar us_bf").split()
US = os.environ.get("GP_US_TRAIT", "us_bf")
COVAR = os.environ.get("MT_COVAR", "weight")                 # weight / age / none
GDIAG = float(os.environ.get("MT_GDIAG", "0.001"))
RUN_DMU = os.environ.get("MT_RUN_DMU", "1") == "1"
DMU_RUN = os.environ.get("DMU_RUN", "r_dmuai")
DMU_START = os.environ.get("MT_DMU_START", "mtreml")        # mtreml / simple
DMU_METHOD = os.environ.get("DMU_METHOD", "1")               # $ANALYSE 的第二个数；1 = AI-REML，31 = 先 EM 再 AI
NDRAW = int(os.environ.get("MT_NDRAW", "20000"))
TESTS = os.environ.get(
    "MT_TESTS",
    "us_bf:bf_shoulder=us_bf:bf_lumbar "
    "us_bf:bf_shoulder=us_bf:bf_lastrib "
    "us_bf:bf_shoulder=us_bf:bf_lastrib=us_bf:bf_lumbar "
    "bf_shoulder:bf_lumbar=bf_lastrib:bf_lumbar").split()

MT = f"{OUT}/{os.environ.get('MT_TAG', 'mt')}"              # 输出目录名；敏感性分析时换一个名字，避免覆盖主结果
DROP_SIRE = os.environ.get("MT_DROP_SIRE", "").strip()      # 去掉某头公猪的全部后代：填公猪号，或 largest = 后代最多的那头
os.makedirs(f"{MT}/dmu", exist_ok=True)
SITES = [t for t in TRAITS if t != US]
T = len(TRAITS)
ti = {t: i for i, t in enumerate(TRAITS)}
t_start = time.time()


def say(msg):
    print(f"[10] {msg}", flush=True)


# =========================== 数据 ===========================
fam = pd.read_csv(f"{OUT}/qc/geno_qc.fam", sep=r"\s+", header=None, dtype=str)
fam.columns = ["FID", "IID", "P", "M", "S", "Y"]
ph = pd.read_csv(f"{OUT}/pheno/pheno_clean.tsv", sep="\t", dtype={"IID": str, "pen": str, "litter": str})
ph = ph.set_index("IID").reindex(fam["IID"])
if COVAR == "age":
    id_col = os.environ.get("ID_COL", "个体号")
    tst = pd.read_excel(os.environ["PHENO_TEST"], dtype={id_col: str})
    ph["age"] = pd.to_numeric(tst.set_index(id_col)["结测日龄"], errors="coerce").reindex(fam["IID"]).to_numpy()

# GRM（GCTA 二进制：下三角含对角线，float32，行优先）
gpre = f"{OUT}/gp/inputs/G"
if not os.path.exists(gpre + ".grm.bin"):
    gpre = f"{MT}/G"
    if not os.path.exists(gpre + ".grm.bin"):
        say("没有找到 09 步的 GRM，用 GCTA 重新计算")
        subprocess.run([GCTA, "--bfile", f"{OUT}/qc/geno_qc", "--autosome-num", CHR_SET, "--autosome",
                        "--make-grm", "--thread-num", THREADS, "--out", gpre], check=True,
                       stdout=subprocess.DEVNULL)
gid = pd.read_csv(gpre + ".grm.id", sep=r"\s+", header=None, dtype=str)[1].to_numpy()
tri = np.fromfile(gpre + ".grm.bin", dtype=np.float32).astype(float)
ng = len(gid)
if len(tri) != ng * (ng + 1) // 2:
    sys.exit(f"[10] GRM 文件大小与 .grm.id 不符: {gpre}")
Gfull = np.zeros((ng, ng))
Gfull[np.tril_indices(ng)] = tri
Gfull = Gfull + Gfull.T - np.diag(np.diag(Gfull))
gpos = pd.Series(np.arange(ng), index=gid)
if not fam["IID"].isin(gid).all():
    sys.exit("[10] 有个体不在 GRM 里；请确认 GRM 是用当前的 geno_qc 计算的（质控改过以后要删掉旧的 G.grm.* 重算）")

# 进入分析的个体：协变量齐全且至少有一个性状
need = ["sex", "end_date", "pen", "litter"] + ([COVAR] if COVAR != "none" else [])
okrow = ph[need].notna().all(axis=1).to_numpy() & ph[TRAITS].notna().any(axis=1).to_numpy()
if DROP_SIRE:
    if "sire" not in ph.columns:
        sys.exit("[10] pheno_clean.tsv 里没有 sire 列，无法按公猪剔除")
    sires = ph["sire"].astype(str)
    cnt = sires[okrow].value_counts()
    target = cnt.index[0] if DROP_SIRE == "largest" else DROP_SIRE
    if target not in cnt.index:
        sys.exit(f"[10] 找不到公猪 {target}；现有: {list(cnt.index)}")
    sizes = {k: int(v) for k, v in cnt.items()}
    say(f"敏感性分析: 去掉公猪 {target} 的 {sizes[target]} 个后代（各公猪后代数: {sizes}）")
    okrow &= (sires != target).to_numpy()
ph = ph[okrow]
iid = ph.index.to_numpy()
n = len(ph)
idx = gpos.loc[iid].to_numpy()
K = Gfull[np.ix_(idx, idx)] + GDIAG * np.eye(n)
Y = ph[TRAITS].to_numpy(float)

dates = sorted(ph["end_date"].astype(str).unique())
cols = [np.ones(n), ph["sex"].to_numpy(float)] + [(ph["end_date"].astype(str) == d).to_numpy(float) for d in dates[1:]]
if COVAR != "none":
    cv = ph[COVAR].to_numpy(float)
    cols.append(cv - cv.mean())
X = np.column_stack(cols)


def zzt(labels):
    lv, inv = np.unique(labels, return_inverse=True)
    Z = np.zeros((len(labels), len(lv)))
    Z[np.arange(len(labels)), inv] = 1
    return Z @ Z.T, inv + 1, len(lv)


Kpen, pen_code, n_pen = zzt(ph["pen"].astype(str).to_numpy())
Klit, lit_code, n_lit = zzt(ph["litter"].astype(str).to_numpy())


# 各性状保留哪些随机效应：默认读 09 步单性状结果；环境变量可覆盖（"none" = 都不加）
def effect_traits(effect, env):
    v = os.environ.get(env, "auto").strip()
    if v == "none":
        return []
    if v != "auto":
        return [t for t in TRAITS if t in v.split()]
    f = f"{OUT}/gp/table_h2.tsv"
    if not os.path.exists(f):
        sys.exit(f"[10] 找不到 {f}：先跑 09 步，或在 config.sh 里直接写 {env}")
    h = pd.read_csv(f, sep="\t")
    h = h[h["scenario"] == COVAR].set_index("trait")
    return [t for t in TRAITS if t in h.index and effect in str(h.loc[t, "model"]).split("+")]


PEN_T, LIT_T = effect_traits("pen", "MT_PEN_TRAITS"), effect_traits("litter", "MT_LITTER_TRAITS")
effects = [("g", K, list(range(T)))]
if PEN_T:
    effects.append(("pen", Kpen, [ti[t] for t in PEN_T]))
if LIT_T:
    effects.append(("litter", Klit, [ti[t] for t in LIT_T]))
say(f"{n} 个体，性状 {TRAITS}；各性状记录数 {[int(np.isfinite(Y[:, a]).sum()) for a in range(T)]}")
say(f"协变量情景: {COVAR}；栏效应: {PEN_T or '无'}；窝效应: {LIT_T or '无'}")

# =========================== A. 无约束四性状 REML ===========================
mod = MTReml(Y, X, effects, TRAITS)
say(f"A. 无约束 REML（{mod.nx} 个方差协方差参数，V 为 {mod.N}×{mod.N}）")
fit = mod.fit()
if not fit["converged"]:
    say("警告: 无约束模型梯度偏大，再从当前解继续迭代一次")
    fit = mod.fit(x0=fit["x"])
sig = mod.sigmas(fit["x"])
th, lab = mod.theta(fit["x"])
C, singular = mod.theta_cov(fit["x"])
se_th = np.sqrt(np.clip(np.diag(C), 0, None))
boundary = []
for e in mod.eff:
    w = np.linalg.eigvalsh(sig[e["name"]])
    if w.min() < 1e-5 * max(w.max(), 1e-12):
        boundary.append(e["name"])
if boundary or singular:
    say(f"注意: {boundary or '信息矩阵'} 的估计在参数空间边界上（矩阵不满秩）；相应的标准误只是近似，"
        f"可考虑把该效应从方差很小的性状中去掉（MT_PEN_TRAITS / MT_LITTER_TRAITS）后重跑")

eff_of = {e["name"]: e for e in mod.eff}


def full(S, name):
    """把只作用于部分性状的协方差矩阵放回 T×T（其余为 0）。"""
    M = np.zeros((T, T))
    tr = eff_of[name]["traits"]
    M[np.ix_(tr, tr)] = S
    return M


def mats(theta):
    s = mod.sig_from_theta(theta)
    return {k: full(v, k) for k, v in s.items()}


def derived(theta):
    """h²(T)、rg(上三角)、rp(上三角)、re(上三角)、栏方差比(T)、窝方差比(T)。"""
    m = mats(theta)
    G, E = m["g"], m["e"]
    P = sum(m.values())
    iu = np.triu_indices(T, 1)
    dg, dp, de = np.sqrt(np.diag(G)), np.sqrt(np.diag(P)), np.sqrt(np.diag(E))
    pen2 = np.diag(m["pen"]) / np.diag(P) if "pen" in m else np.zeros(T)
    lit2 = np.diag(m["litter"]) / np.diag(P) if "litter" in m else np.zeros(T)
    return np.concatenate([np.diag(G) / np.diag(P), (G / np.outer(dg, dg))[iu], (P / np.outer(dp, dp))[iu],
                           (E / np.outer(de, de))[iu], pen2, lit2])


d0, dse = delta_se(derived, th, C)
npair = T * (T - 1) // 2
h2, h2se = d0[:T], dse[:T]
rg, rgse = d0[T:T + npair], dse[T:T + npair]
rp = d0[T + npair:T + 2 * npair]
re_ = d0[T + 2 * npair:T + 3 * npair]
pen2, pen2se = d0[T + 3 * npair:2 * T + 3 * npair], dse[T + 3 * npair:2 * T + 3 * npair]
lit2, lit2se = d0[2 * T + 3 * npair:], dse[2 * T + 3 * npair:]
M0 = mats(th)
P0 = sum(M0.values())

pd.DataFrame(M0["g"], index=TRAITS, columns=TRAITS).to_csv(f"{MT}/G_matrix.tsv", sep="\t", float_format="%.5f")
h2tab = pd.DataFrame({"trait": TRAITS, "n": [len(o) for o in mod.obs], "Vp": np.diag(P0), "Vg": np.diag(M0["g"]),
                      "h2": h2, "h2_se": h2se, "pen2": pen2, "pen2_se": pen2se, "c2": lit2, "c2_se": lit2se})
h2tab.to_csv(f"{MT}/h2.tsv", sep="\t", index=False, float_format="%.4f")

pairs = [(TRAITS[i], TRAITS[j]) for i, j in zip(*np.triu_indices(T, 1))]
rgtab = pd.DataFrame({"trait1": [a for a, _ in pairs], "trait2": [b for _, b in pairs],
                      "rg": rg, "rg_se": rgse, "rp": rp, "re": re_})
f09 = f"{OUT}/gp/table_rg.tsv"
if os.path.exists(f09):
    b = pd.read_csv(f09, sep="\t")
    b = b[b["scenario"] == COVAR]
    for k, (a, c) in enumerate(pairs):
        r = b[((b["trait1"] == a) & (b["trait2"] == c)) | ((b["trait1"] == c) & (b["trait2"] == a))]
        if len(r):
            rgtab.loc[k, "rg_gcta_bivar"] = r.iloc[0].get("rg")
            rgtab.loc[k, "rg_se_gcta_bivar"] = r.iloc[0].get("rg_se")
rgtab.to_csv(f"{MT}/rg.tsv", sep="\t", index=False, float_format="%.4f")

say(f"logL = {fit['ll']:.4f}")
print(h2tab.round(3).to_string(index=False))
print(rgtab.round(3).to_string(index=False))

params = pd.DataFrame({"effect": [x[0] for x in lab], "trait1": [TRAITS[x[1]] for x in lab],
                       "trait2": [TRAITS[x[2]] for x in lab], "estimate": th, "se": se_th})


# =========================== B. DMU ===========================
def run_dmu():
    D = f"{MT}/dmu"
    name = "mt"
    # 数据文件：整数列 id sex date pen litter；实数列 协变量 + 各性状；缺失 -9999
    date_code = pd.Series(ph["end_date"].astype(str)).map({d: i + 1 for i, d in enumerate(dates)}).to_numpy()
    sex_code = pd.factorize(ph["sex"].to_numpy(), sort=True)[0] + 1
    dat = pd.DataFrame({"id": np.arange(1, n + 1), "sex": sex_code, "date": date_code, "pen": pen_code,
                        "litter": lit_code})
    dat["cov"] = X[:, -1] if COVAR != "none" else 0.0
    for t in TRAITS:
        dat[t] = ph[t].to_numpy(float)
    dat.to_csv(f"{D}/{name}.dat", sep=" ", index=False, header=False, na_rep="-9999", float_format="%.6f")
    pd.DataFrame({"dmu_id": np.arange(1, n + 1), "IID": iid}).to_csv(f"{D}/id_map.tsv", sep="\t", index=False)

    # G 逆：三列（id1 id2 值），下三角含对角线
    Gi = np.linalg.inv(K)
    r, c = np.tril_indices(n)
    with open(f"{D}/{name}.ginv", "w") as f:
        for i, j, v in zip(r + 1, c + 1, Gi[r, c]):
            f.write(f"{i} {j} {v:.10g}\n")

    # 随机效应编号：1 = 个体（G），其后依次为栏、窝（存在才编号）
    rnd = {"g": 1}
    if PEN_T:
        rnd["pen"] = len(rnd) + 1
    if LIT_T:
        rnd["litter"] = len(rnd) + 1
    col = {"id": 1, "sex": 2, "date": 3, "pen": 4, "litter": 5}
    model, random, regr = [], [], []
    for a, t in enumerate(TRAITS):
        eff_cols, eff_rnd = [col["sex"], col["date"]], []
        if t in LIT_T:
            eff_cols.append(col["litter"])
            eff_rnd.append(rnd["litter"])
        if t in PEN_T:
            eff_cols.append(col["pen"])
            eff_rnd.append(rnd["pen"])
        eff_cols.append(col["id"])
        eff_rnd.append(rnd["g"])
        model.append(f"{a + 2} 0 {len(eff_cols)} " + " ".join(map(str, eff_cols)))
        random.append(f"{len(eff_rnd)} " + " ".join(map(str, eff_rnd)))
        regr.append("1 1" if COVAR != "none" else "0")

    # 初值：默认用 mtreml 的收敛解（DMU 从全零协方差起步时 AI 矩阵可能非正定而直接退出）；
    # DMU 仍然独立计算似然、梯度和 AI 矩阵，若它在该点附近收敛且估计值不变，即说明两边是同一个解。
    # MT_DMU_START=simple 时改回“对角线按表型方差固定比例、协方差为 0”的简单初值。
    vp = np.nanvar(Y, axis=0)
    prior = []
    blocks = [(nm, rnd[nm]) for nm in ("g", "pen", "litter") if nm in rnd] + [("e", len(rnd) + 1)]
    simple_share = {"g": 0.3, "pen": 0.05, "litter": 0.05, "e": 0.5}
    for nm, no in blocks:
        tr = eff_of[nm]["traits"]
        for i in range(len(tr)):
            for j in range(i + 1):
                if DMU_START == "simple":
                    if i == j:
                        prior.append(f"{no} {i + 1} {j + 1} {simple_share[nm] * vp[tr[i]]:.4f}")
                else:
                    prior.append(f"{no} {i + 1} {j + 1} {sig[nm][i, j]:.6f}")

    dirtxt = "\n".join([
        "$COMMENT", "Four-trait model: carcass backfat at three sites + ultrasound backfat",
        f"$ANALYSE 1 {DMU_METHOD} 0 0",
        f"$DATA  ASCII (5,{T + 1},-9999) {name}.dat",
        "$VARIABLE", "id sex date pen litter", "cov " + " ".join(TRAITS),
        "$MODEL", str(T), *["0"] * T, *model, *random, *regr, "0",
        f"$VAR_STR 1 GREL ASCII {name}.ginv",
        "$PRIOR", *prior,
        "$DMUAI", "10", "1.0d-7", "1.0d-6", "1", "0", ""])
    open(f"{D}/{name}.DIR", "w").write(dirtxt)

    for f in os.listdir(D):                                   # 清掉上一次的输出
        if f.startswith(name + ".") and f.split(".")[-1] in ("PAROUT", "PAROUT_STD", "lst", "SOL", "LLIK"):
            os.remove(f"{D}/{f}")
    if shutil.which(DMU_RUN):
        cmd = f"{DMU_RUN} {name}"
    elif shutil.which("dmu1") and shutil.which("dmuai"):
        cmd = (f"dmu1 < {name}.DIR > {name}.lst && dmuai >> {name}.lst; "
               f"for f in PAROUT PAROUT_STD SOL LLIK; do [ -f $f ] && mv $f {name}.$f; done; true")
    else:
        say(f"B. 没有找到 {DMU_RUN} 或 dmu1/dmuai（先 module load dmu，或在 config.sh 里改 DMU_RUN）；"
            f"DMU 输入文件已写到 {D}/，可手工运行: cd {D} && {DMU_RUN} {name}")
        return None
    say(f"B. 运行 DMU: {cmd}")
    p = subprocess.run(cmd, shell=True, cwd=D, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    open(f"{D}/{name}.stdout", "w").write(p.stdout)
    return rnd


def parse_parout(rnd):
    f = f"{MT}/dmu/mt.PAROUT"
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        say("DMU 没有生成 PAROUT；dmu/mt.lst 末尾：")
        lst = f"{MT}/dmu/mt.lst"
        if os.path.exists(lst):
            print("".join(open(lst, errors="ignore").readlines()[-12:]))
        say("可依次尝试: config.sh 里 DMU_METHOD=31；MT_GDIAG=0.01；仍失败把 mt.lst 发给我。其余结果不受影响")
        return None
    num = {v: k for k, v in rnd.items()}
    num[len(rnd) + 1] = "e"
    rows = {}
    for line in open(f):
        p = line.split()
        if len(p) < 4:
            continue
        nm = num.get(int(p[0]))
        if nm is None:
            continue
        tr = eff_of[nm]["traits"]                              # PAROUT 的行列号是该效应内部的序号
        i, j = int(p[1]) - 1, int(p[2]) - 1
        if i >= len(tr) or j >= len(tr):
            say(f"PAROUT 中 {nm} 的行列号超出预期（{line.strip()}），请把 dmu/mt.PAROUT 发给我核对格式")
            return None
        a, b = max(tr[i], tr[j]), min(tr[i], tr[j])
        rows[(nm, a, b)] = float(p[3])
    return rows


if RUN_DMU:
    rnd = run_dmu()
    dm = parse_parout(rnd) if rnd else None
    if dm:
        params["dmu"] = [dm.get(x, np.nan) for x in lab]
        params["diff_in_se"] = (params["dmu"] - params["estimate"]) / params["se"]
        worst = params["diff_in_se"].abs().max()
        say(f"DMU 与 mtreml 的估计值最大相差 {worst:.2f} 个标准误"
            f"（{'一致' if worst < 0.1 else '有差异，请看 params.tsv 和 dmu/mt.lst 的收敛信息'}）")
        Gd = np.zeros((T, T))
        for (nm, a, b), v in dm.items():
            if nm == "g":
                Gd[a, b] = Gd[b, a] = v
        sdd = np.sqrt(np.diag(Gd))
        print("    DMU 遗传相关:\n" + pd.DataFrame(Gd / np.outer(sdd, sdd), index=TRAITS, columns=TRAITS)
              .round(3).to_string())
params.to_csv(f"{MT}/params.tsv", sep="\t", index=False, float_format="%.5f")


# =========================== C. 似然比检验 ===========================
say("C. 遗传相关相等的似然比检验")
rows = []
for spec in TESTS:
    try:
        prs = [tuple(ti[x] for x in part.split(":")) for part in spec.split("=")]
        assert len(prs) >= 2 and all(len(p) == 2 for p in prs)
    except (KeyError, AssertionError):
        say(f"跳过无法解析的检验: {spec}（格式 性状:性状=性状:性状，性状名须在 MT_TRAITS 里）")
        continue
    con = mod.fit_equal_corr("g", prs, fit["x"])
    lrt = 2 * (fit["ll"] - con["ll"])
    if lrt < -1e-3:
        say(f"警告: {spec} 的约束模型似然高于无约束模型（LRT = {lrt:.4f}），无约束模型可能没收敛到最大值")
    df = len(prs) - 1
    G0 = M0["g"]
    r_un = [G0[a, b] / np.sqrt(G0[a, a] * G0[b, b]) for a, b in prs]
    rows.append({"test": spec, "df": df, "logL_full": fit["ll"], "logL_constrained": con["ll"],
                 "LRT": max(lrt, 0.0), "P": stats.chi2.sf(max(lrt, 0.0), df),
                 "rg_unconstrained": " / ".join(f"{v:.3f}" for v in r_un), "rg_common": con["common_r"],
                 "optimizer": con["method"]})
tests = pd.DataFrame(rows)
tests.to_csv(f"{MT}/tests.tsv", sep="\t", index=False, float_format="%.5g")
if len(tests):
    print(tests[["test", "df", "LRT", "P", "rg_unconstrained", "rg_common"]].to_string(index=False))

# rg = 1 的检验（默认关闭，论文中 rg = 1 的检验仍用 09 步的双性状模型）。
# 注意：在 T 个性状的模型里，一对性状 rg = 1 意味着两者育种值成比例，同时约束了它们与其余性状的相关，
# 共减少 T-1 个参数，不再是双性状模型里的 1 个；零分布按“新增 1 个方差 + (T-2) 个协方差”的边界检验
# 取 ½χ²(T-2) + ½χ²(T-1)。这个假设比双性状的 rg = 1 更强，两者的 P 值不可直接比较。
if os.environ.get("MT_TEST_RG1", "0") == "1":
    say("C2. 各对性状 rg = 1 的似然比检验")
    r1 = []
    for k_, (a, c) in enumerate(pairs):
        con = mod.fit_unit_corr("g", ti[a], ti[c], fit["x"])
        lrt = 2 * (fit["ll"] - con["ll"])
        if lrt < -1e-3:
            say(f"警告: {a}-{c} 的 rg = 1 模型似然高于无约束模型（LRT = {lrt:.4f}）")
        r1.append({"trait1": a, "trait2": c, "rg": rg[k_], "rg_se": rgse[k_], "logL_rg1": con["ll"],
                   "LRT": max(lrt, 0.0),
                   "p_rg_eq_1": 0.5 * stats.chi2.sf(max(lrt, 0.0), T - 2) + 0.5 * stats.chi2.sf(max(lrt, 0.0), T - 1)})
    r1 = pd.DataFrame(r1)
    r1.to_csv(f"{MT}/rg1_tests.tsv", sep="\t", index=False, float_format="%.5g")
    print(r1[["trait1", "trait2", "rg", "rg_se", "LRT", "p_rg_eq_1"]].round(4).to_string(index=False))


# =========================== D. 特征分解与选择反应 ===========================
say("D. 胴体三部位遗传协方差矩阵的特征分解")
s_idx = [ti[t] for t in SITES]
u_idx = ti[US] if US in ti else None
ns = len(s_idx)


def eig(G, std, ref=None):
    """返回 特征值(ns)、方差占比(ns)、载荷(ns×ns，列为主成分)、各主成分与 B 超育种值的相关(ns)。"""
    A = G[np.ix_(s_idx, s_idx)]
    d = 1 / np.sqrt(np.clip(np.diag(A), 1e-12, None)) if std else np.ones(ns)
    A = A * np.outer(d, d)
    w, v = np.linalg.eigh(A)
    w, v = w[::-1], v[:, ::-1]
    if ref is None:                                   # 符号约定：PC1 载荷之和为正；PC2 第一个部位（肩）为正；PC3 最后一个部位为正
        for k in range(ns):
            piv = v[:, k].sum() if k == 0 else v[0, k] if k == 1 else v[-1, k]
            if piv < 0:
                v[:, k] = -v[:, k]
    else:                                             # 抽样时与点估计的方向对齐
        v = v * np.where(np.einsum("ik,ik->k", v, ref) < 0, -1.0, 1.0)
    wc = np.clip(w, 1e-12, None)
    share = wc / wc.sum()
    if u_idx is None:
        r = np.full(ns, np.nan)
    else:
        c = G[s_idx, u_idx] * d
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (v.T @ c) / np.sqrt(wc * G[u_idx, u_idx])
    return w, share, v, r


g_ix = [k for k, x in enumerate(lab) if x[0] == "g"]
Cg = C[np.ix_(g_ix, g_ix)]
rng = np.random.default_rng(1)
draws = rng.multivariate_normal(th[g_ix], Cg, size=NDRAW, method="eigh")
vech = [(x[1], x[2]) for x in lab if x[0] == "g"]


def Gmat(v):
    """抽样得到的 Σg；负特征值截到一个很小的正数（投影回半正定），保证相关落在 [-1, 1] 内。"""
    G = np.zeros((T, T))
    for val, (a, b) in zip(v, vech):
        G[a, b] = G[b, a] = val
    w, q = np.linalg.eigh(G)
    if w.min() < 1e-8 * w.max():
        G = (q * np.clip(w, 1e-8 * w.max(), None)) @ q.T
    return G


erows = []
for std, scale_name in ((False, "mm"), (True, "genetic_sd")):
    w, share, v, r = eig(M0["g"], std)
    S = np.array([np.concatenate([x.ravel() for x in eig(Gmat(d_), std, ref=v)]) for d_ in draws])
    lo, hi = np.nanpercentile(S, [2.5, 97.5], axis=0)
    o = 0
    blocks = {}
    for nm, size in (("eigenvalue", ns), ("share", ns), ("loading", ns * ns), ("r_us", ns)):
        blocks[nm] = (lo[o:o + size], hi[o:o + size])
        o += size
    for k in range(ns):
        row = {"scale": scale_name, "PC": k + 1, "eigenvalue": w[k], "share": share[k],
               "share_lo": blocks["share"][0][k], "share_hi": blocks["share"][1][k]}
        for i, t in enumerate(SITES):
            row[f"load_{t}"] = v[i, k]
            row[f"load_{t}_lo"] = blocks["loading"][0].reshape(ns, ns)[i, k]
            row[f"load_{t}_hi"] = blocks["loading"][1].reshape(ns, ns)[i, k]
        row.update(r_us=r[k], r_us_lo=blocks["r_us"][0][k], r_us_hi=blocks["r_us"][1][k])
        erows.append(row)
eigtab = pd.DataFrame(erows)
eigtab.to_csv(f"{MT}/eigen.tsv", sep="\t", index=False, float_format="%.4f")
show = ["scale", "PC", "share", "share_lo", "share_hi"] + [f"load_{t}" for t in SITES] + ["r_us", "r_us_lo", "r_us_hi"]
print(eigtab[show].round(3).to_string(index=False))
say("区间为按参数渐近分布抽样得到的近似 95% 区间；特征值本身有偏（大的偏大、小的偏小），小样本下应保守解读")

if u_idx is not None:
    means = np.nanmean(Y, axis=0)

    def response(theta):
        m = mats(theta)
        G, P = m["g"], sum(m.values())
        cr = G[s_idx, u_idx] / np.sqrt(P[u_idx, u_idx])           # 相关反应 = i·h_US·h_site·rg·σP,site
        dr = np.diag(G)[s_idx] / np.sqrt(np.diag(P)[s_idx])        # 直接选择反应 = i·h²·σP
        return np.concatenate([cr, dr, cr / dr])

    r0, rse = delta_se(response, th, C)
    sel = pd.DataFrame({"selected_on": US, "target": SITES,
                        "correlated_response_mm": r0[:ns], "cr_se": rse[:ns],
                        "direct_response_mm": r0[ns:2 * ns], "dr_se": rse[ns:2 * ns],
                        "relative_efficiency": r0[2 * ns:], "re_se": rse[2 * ns:],
                        "site_mean_mm": means[s_idx], "cr_pct_of_mean": 100 * r0[:ns] / means[s_idx]})
    sel.to_csv(f"{MT}/selection_response.tsv", sep="\t", index=False, float_format="%.4f")
    print(sel.round(3).to_string(index=False))

say(f"完成，用时 {(time.time() - t_start) / 60:.1f} 分钟；结果在 {MT}/")

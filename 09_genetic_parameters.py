#!/usr/bin/env python3
"""
09  遗传参数（GCTA GREML）：遗传力、两两遗传相关、标准误、rg = 1 / rg = 0 检验
    对应研究方案 6.2。

    模型   y = Xb + g + litter + pen + e
      固定效应: 性别、结测日期（类别）；WEIGHT_TRAITS 再加宰前活重（或日龄，见 GP_SCENARIOS）
      随机效应: g ~ N(0, G σ²g)（GCTA GRM）；窝、栏用 0/1 设计矩阵 ZZ' 作为额外“GRM”传给 --mgrm
    单性状: 全模型 + 去窝 + 去栏 三个模型，LRT（0.5χ²₁）决定保留哪些随机效应，最终模型报告 h² ± SE
    双性状: 随机效应取两个性状保留项的并集；--reml-bivar-lrt-rg 1 检验 rg = 1（只固定 G 的 rg），
            再跑一次 rg = 0；失败时依次去掉栏、窝重试，所用模型写进结果表

    输入: $OUT/qc/geno_qc.*、$OUT/pheno/pheno_clean.tsv、$PHENO_TEST（取结测日龄）
    输出: $OUT/gp/
      table_h2.tsv             单性状结果（每个情景 × 性状）
      table_rg.tsv             双性状结果（rg、SE、两个 LRT、表型/残差相关）
      table2_matrix.tsv        论文表 2 格式：对角线 h²，上三角 rg（* 显著小于 1，† 显著不为 0），下三角 rp
      （bf_shoulder_ratio 以百分数输入，方差组分单位为 %²；h² 和 rg 不受影响）
      selection_efficiency.tsv 以 B 超背膘为选择性状时各部位的相对选择效率 rg·h_US / h_site
      run_log.tsv              每次 GCTA 运行的状态（失败、未收敛、所用模型）
"""
import itertools
import os
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

OUT = os.environ["OUT"]
GCTA = os.environ.get("GCTA", "gcta64")
TRAITS = os.environ.get("GP_TRAITS", os.environ["TRAITS"]).split()
WEIGHT_TRAITS = set(os.environ["WEIGHT_TRAITS"].split())
SCENARIOS = os.environ.get("GP_SCENARIOS", "weight age none").split()   # 第一个为主情景
BIVAR_SCENARIOS = os.environ.get("GP_BIVAR_SCENARIOS", SCENARIOS[0]).split()
LRT_P = float(os.environ.get("LRT_P", "0.05"))
REUSE = os.environ.get("GP_REUSE", "0") == "1"   # 1 = 已有且模型一致的 GCTA 结果直接读取
THREADS = int(os.environ.get("THREADS", "8"))
CHR_SET = os.environ.get("CHR_SET", "18")
US_TRAIT = os.environ.get("GP_US_TRAIT", "us_bf")
SITE_TRAITS = os.environ.get("GP_SITE_TRAITS", "bf_shoulder bf_lastrib bf_lumbar bf_mean").split()

GP = f"{OUT}/gp"
IN = f"{GP}/inputs"
for d in (IN, f"{GP}/uni", f"{GP}/bivar"):
    os.makedirs(d, exist_ok=True)
run_log = []


# =========================== 输入文件 ===========================
fam = pd.read_csv(f"{OUT}/qc/geno_qc.fam", sep=r"\s+", header=None, dtype=str)
fam.columns = ["FID", "IID", "P", "M", "S", "Y"]
n = len(fam)
ph = pd.read_csv(f"{OUT}/pheno/pheno_clean.tsv", sep="\t", dtype={"IID": str, "pen": str, "litter": str})
ph = ph.set_index("IID").reindex(fam["IID"])

# 结测日龄（日龄情景用）
id_col = os.environ.get("ID_COL", "个体号")
tst = pd.read_excel(os.environ["PHENO_TEST"], dtype={id_col: str})
ph["age"] = pd.to_numeric(tst.set_index(id_col)["结测日龄"], errors="coerce").reindex(fam["IID"]).to_numpy()

ids = fam[["FID", "IID"]].reset_index(drop=True)
# 比例性状换算成百分数，避免与 mm 级性状做双性状分析时尺度相差过大影响收敛
PCT = [t for t in TRAITS if t.endswith("_ratio")]
ph[PCT] = ph[PCT] * 100
pheno = pd.concat([ids, ph[TRAITS].reset_index(drop=True)], axis=1)
pheno.to_csv(f"{IN}/pheno.txt", sep=" ", index=False, header=False, na_rep="NA")
mpheno = {t: i + 1 for i, t in enumerate(TRAITS)}

covar = pd.concat([ids, pd.DataFrame({"sex": ph["sex"].astype(int).astype(str).to_numpy(),
                                      "date": ph["end_date"].astype(str).to_numpy()})], axis=1)
covar.to_csv(f"{IN}/covar.txt", sep=" ", index=False, header=False)
for q in ("weight", "age"):
    v = ph[q].to_numpy(float)
    if np.isnan(v).any():
        print(f"[09] 警告: {q} 有 {np.isnan(v).sum()} 个缺失，相应个体在该情景中会被剔除")
    pd.concat([ids, pd.Series(v, name=q)], axis=1).to_csv(f"{IN}/qcovar_{q}.txt", sep=" ", index=False,
                                                         header=False, na_rep="NA")


def write_grm(prefix, K):
    """GCTA 二进制 GRM：下三角（含对角线）float32，行优先；.grm.N.bin 同尺寸。"""
    tri = K[np.tril_indices(len(K))].astype(np.float32)
    tri.tofile(prefix + ".grm.bin")
    np.ones_like(tri).tofile(prefix + ".grm.N.bin")
    ids.to_csv(prefix + ".grm.id", sep="\t", index=False, header=False)


def incidence(labels):
    lv, inv = np.unique(labels, return_inverse=True)
    Z = np.zeros((len(labels), len(lv)))
    Z[np.arange(len(labels)), inv] = 1
    return Z @ Z.T


write_grm(f"{IN}/litter", incidence(ph["litter"].astype(str).to_numpy()))
write_grm(f"{IN}/pen", incidence(ph["pen"].astype(str).to_numpy()))

if not os.path.exists(f"{IN}/G.grm.bin"):
    subprocess.run([GCTA, "--bfile", f"{OUT}/qc/geno_qc", "--autosome-num", CHR_SET, "--autosome",
                    "--make-grm", "--thread-num", str(THREADS), "--out", f"{IN}/G"],
                   check=True, stdout=subprocess.DEVNULL)
print(f"[09] 输入文件就绪: {n} 个体，{len(TRAITS)} 个性状，情景 {SCENARIOS}")

COMP_FILES = {"g": f"{IN}/G", "litter": f"{IN}/litter", "pen": f"{IN}/pen"}


_MGRM_DONE, _MGRM_LOCK = set(), threading.Lock()


def mgrm(comps):
    """comps 以 g 开头；返回 mgrm 列表文件路径。
    每个组合只写一次，并且加锁：多个线程反复重写同一个文件时，GCTA 可能正好读到被清空的文件
    （报 "no GRM file name is found"），该次运行失败后相应的随机效应会被误判为不显著。"""
    path = f"{IN}/mgrm_{'_'.join(comps)}.txt"
    with _MGRM_LOCK:
        if path not in _MGRM_DONE:
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.write("\n".join(COMP_FILES[c] for c in comps) + "\n")
            os.replace(tmp, path)
            _MGRM_DONE.add(path)
    return path


# =========================== GCTA 运行与解析 ===========================
def parse_hsq(path):
    res = {}
    if not os.path.exists(path):
        return None
    for line in open(path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 2 or parts[0] in ("Source", ""):
            continue
        try:
            val = float(parts[1].split()[0])
        except ValueError:
            continue
        # 只有一个 GRM 时 GCTA 写 V(G)、C(G)_tr12、rG；统一成 V(G1)、C(G1)_tr12、rG1
        name = parts[0].replace("(G)", "(G1)")
        if name == "rG":
            name = "rG1"
        parts[0] = name
        res[parts[0]] = val
        if len(parts) > 2:
            try:
                res[parts[0] + "_SE"] = float(parts[2])
            except ValueError:
                pass
    return res


def reusable(prefix, args):
    """已有结果能否复用：日志里的 --mgrm 与本次相同；双性状还要求 rg 的固定值相同。"""
    if not (os.path.exists(prefix + ".hsq") and os.path.exists(prefix + ".log")):
        return False
    lg = open(prefix + ".log", errors="ignore").read()
    if "--mgrm" in args and not re.search(re.escape(args[args.index("--mgrm") + 1]) + r"\s", lg):
        return False
    if "--reml-bivar-lrt-rg" in args:
        m = re.search(r"fixed at ([-\d.]+)", open(prefix + ".hsq").read())
        return bool(m) and float(m.group(1)) == float(args[args.index("--reml-bivar-lrt-rg") + 1])
    return True


def run_gcta(args, out_prefix, tag, legacy=None):
    # GP_REUSE=1：本前缀（或旧版本的前缀 legacy）已有模型一致的结果时直接读取，不重跑
    if REUSE:
        for pre in (out_prefix, legacy):
            if pre and reusable(pre, args):
                run_log.append({"tag": tag, "status": "reused", "returncode": 0, "note": pre})
                return parse_hsq(pre + ".hsq")
    for ext in (".hsq", ".log"):
        if os.path.exists(out_prefix + ext):
            os.remove(out_prefix + ext)
    cmd = [GCTA] + args + ["--reml-maxit", "200", "--thread-num", "1", "--out", out_prefix]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = p.stdout
    hsq = parse_hsq(out_prefix + ".hsq")
    status = "ok" if hsq else "failed"
    if hsq and re.search(r"not converged|not invertible|constrained", log, re.I):
        status = "warning"
    run_log.append({"tag": tag, "status": status, "returncode": p.returncode,
                    "note": " | ".join(l for l in log.splitlines() if re.search(r"error|warning|not converged|constrain", l, re.I))[:300]})
    return hsq


def base_args(traits, scenario):
    """固定效应：性别 + 日期；任一性状属于 WEIGHT_TRAITS 时按情景加体重/日龄。"""
    a = ["--pheno", f"{IN}/pheno.txt", "--covar", f"{IN}/covar.txt"]
    if scenario in ("weight", "age") and any(t in WEIGHT_TRAITS for t in traits):
        a += ["--qcovar", f"{IN}/qcovar_{scenario}.txt"]
    return a


# =========================== 单性状 ===========================
def lrt_p(ll_full, ll_red, half=True):
    if ll_full is None or ll_red is None:
        return np.nan
    d = max(2 * (ll_full - ll_red), 0.0)
    return (0.5 if half else 1.0) * stats.chi2.sf(d, 1)


def univariate(scenario, t):
    d = f"{GP}/uni/{scenario}"
    os.makedirs(d, exist_ok=True)
    args = base_args([t], scenario) + ["--mpheno", str(mpheno[t]), "--reml"]
    fits = {}
    for name, comps in (("full", ["g", "litter", "pen"]), ("nolit", ["g", "pen"]), ("nopen", ["g", "litter"])):
        fits[name] = run_gcta(args + ["--mgrm", mgrm(comps)], f"{d}/{t}_{name}", f"uni:{scenario}:{t}:{name}")
    ll = {k: (v or {}).get("logL") for k, v in fits.items()}
    if any(v is None for v in ll.values()):
        # 三个模型缺一个就无法做 LRT；不能把“没算出来”当成“不显著”，明确记录下来
        run_log.append({"tag": f"uni:{scenario}:{t}:LRT", "status": "LRT_MISSING", "returncode": 1,
                        "note": "missing logL for: " + ",".join(k for k, v in ll.items() if v is None)})
    p_lit, p_pen = lrt_p(ll["full"], ll["nolit"]), lrt_p(ll["full"], ll["nopen"])
    keep = ["g"] + [c for c, p in (("litter", p_lit), ("pen", p_pen)) if p < LRT_P]
    fin = run_gcta(args + ["--mgrm", mgrm(keep), "--reml-lrt", "1"], f"{d}/{t}_final",
                   f"uni:{scenario}:{t}:final")
    if fin is None:                                       # 退回只含 G 的模型
        keep = ["g"]
        fin = run_gcta(args + ["--mgrm", mgrm(keep), "--reml-lrt", "1"], f"{d}/{t}_final",
                       f"uni:{scenario}:{t}:final_g_only")
    row = {"scenario": scenario, "trait": t, "model": "+".join(keep), "p_litter": p_lit, "p_pen": p_pen}
    if fin:
        row.update(n=fin.get("n"), Vp=fin.get("Vp"), h2=fin.get("V(G1)/Vp"), h2_se=fin.get("V(G1)/Vp_SE"),
                   p_h2=fin.get("Pval"))
        for k, c in enumerate(keep[1:], start=2):
            row[f"{'c2' if c == 'litter' else 'pen2'}"] = fin.get(f"V(G{k})/Vp")
            row[f"{'c2' if c == 'litter' else 'pen2'}_se"] = fin.get(f"V(G{k})/Vp_SE")
    return row


jobs = [(s, t) for s in SCENARIOS for t in TRAITS]
with ThreadPoolExecutor(THREADS) as ex:
    uni = pd.DataFrame(list(ex.map(lambda st: univariate(*st), jobs)))
cols = ["scenario", "trait", "n", "model", "h2", "h2_se", "p_h2", "c2", "c2_se", "pen2", "pen2_se",
        "p_litter", "p_pen", "Vp"]
uni = uni.reindex(columns=cols)
uni.to_csv(f"{GP}/table_h2.tsv", sep="\t", index=False, float_format="%.4g")
print("[09] 单性状完成")
print(uni[uni["scenario"] == SCENARIOS[0]][["trait", "n", "model", "h2", "h2_se", "c2", "pen2"]]
      .round(3).to_string(index=False))


# =========================== 双性状 ===========================
def ols_resid_corr(a, b, scenario):
    """固定效应校正后的简单残差相关，用来核对模型给出的 rp。"""
    cols = [np.ones(n), ph["sex"].to_numpy(float)] + \
        [(ph["end_date"] == lv).to_numpy(float) for lv in sorted(ph["end_date"].unique())[1:]]
    if scenario in ("weight", "age") and (a in WEIGHT_TRAITS or b in WEIGHT_TRAITS):
        cols.append(ph[scenario].to_numpy(float))
    X = np.column_stack(cols)
    y1, y2 = ph[a].to_numpy(float), ph[b].to_numpy(float)
    ok = np.isfinite(y1) & np.isfinite(y2) & np.isfinite(X).all(axis=1)
    e = [y[ok] - X[ok] @ np.linalg.lstsq(X[ok], y[ok], rcond=None)[0] for y in (y1, y2)]
    return np.corrcoef(e[0], e[1])[0, 1]


def comp_corr(r, k):
    """第 k 个随机效应（2 = 窝或栏）在两个性状间的相关；方差≈0 时返回 nan。"""
    v1, v2, c = r.get(f"V(G{k})_tr1", 0.0), r.get(f"V(G{k})_tr2", 0.0), r.get(f"C(G{k})_tr12", 0.0)
    return c / np.sqrt(v1 * v2) if v1 * v2 > 1e-10 else (np.inf if abs(c) > 1e-6 else np.nan)


def bivariate(scenario, a, b):
    kept = uni[(uni["scenario"] == scenario) & uni["trait"].isin([a, b])]["model"]
    comps = ["g"] + [c for c in ("litter", "pen") if any(c in m for m in kept)]
    # 依次尝试：并集 → 去栏 → 去窝 → 只有 G；第一个“收敛且各随机效应相关在 [-1, 1] 内”的模型被采用
    tries = []
    for cc in (comps, [c for c in comps if c != "pen"], [c for c in comps if c != "litter"], ["g"]):
        if cc not in tries:
            tries.append(cc)
    args = base_args([a, b], scenario) + ["--reml-bivar", str(mpheno[a]), str(mpheno[b])]
    rp_ols = ols_resid_corr(a, b, scenario)
    for cc in tries:
        pre = f"{GP}/bivar/{scenario}__{a}__{b}__{'_'.join(cc)}"
        old = f"{GP}/bivar/{scenario}__{a}__{b}"            # 上一版脚本的输出前缀
        r1 = run_gcta(args + ["--mgrm", mgrm(cc), "--reml-bivar-lrt-rg", "1"], pre + "_rg1",
                      f"bivar:{scenario}:{a}:{b}:{'+'.join(cc)}:rg1", legacy=old + "_rg1")
        if r1 is None:
            continue
        cr = {c: comp_corr(r1, i) for i, c in enumerate(cc, start=1) if c != "g"}
        if any(np.isinf(v) or abs(v) > 1.0 for v in cr.values() if pd.notna(v)):
            run_log.append({"tag": f"bivar:{scenario}:{a}:{b}:{'+'.join(cc)}", "status": "invalid",
                            "returncode": 0, "note": f"random-effect correlation out of range: {cr}"})
            continue
        r0 = run_gcta(args + ["--mgrm", mgrm(cc), "--reml-bivar-lrt-rg", "0"], pre + "_rg0",
                      f"bivar:{scenario}:{a}:{b}:{'+'.join(cc)}:rg0", legacy=old + "_rg0")
        k = len(cc)
        cov_tot = sum(r1.get(f"C(G{i})_tr12", 0.0) for i in range(1, k + 1)) + r1.get("C(e)_tr12", 0.0)
        rp = cov_tot / np.sqrt(r1["Vp_tr1"] * r1["Vp_tr2"])
        re_ = r1.get("C(e)_tr12", np.nan) / np.sqrt(r1.get("V(e)_tr1", np.nan) * r1.get("V(e)_tr2", np.nan))
        return {"scenario": scenario, "trait1": a, "trait2": b, "model": "+".join(cc), "n_records": r1.get("n"),
                "rg": r1.get("rG1"), "rg_se": r1.get("rG1_SE"),
                "p_rg_eq_1": 0.5 * stats.chi2.sf(r1.get("LRT", 0.0), 1),
                "p_rg_eq_0": stats.chi2.sf(r0.get("LRT", 0.0), 1) if r0 else np.nan,
                "rp": rp, "rp_ols": rp_ols, "rp_check": "ok" if abs(rp - rp_ols) <= 0.15 else "CHECK",
                "re": re_, "r_litter": cr.get("litter"), "r_pen": cr.get("pen"),
                "h2_1": r1.get("V(G1)/Vp_tr1"), "h2_2": r1.get("V(G1)/Vp_tr2")}
    return {"scenario": scenario, "trait1": a, "trait2": b, "model": "failed", "rp_ols": rp_ols}


pairs = [(s, a, b) for s in BIVAR_SCENARIOS for a, b in itertools.combinations(TRAITS, 2)]
print(f"[09] 双性状: {len(pairs)} 对，每对 2 次 GCTA（rg=1、rg=0 检验）")
with ThreadPoolExecutor(THREADS) as ex:
    biv = pd.DataFrame(list(ex.map(lambda x: bivariate(*x), pairs)))
biv.to_csv(f"{GP}/table_rg.tsv", sep="\t", index=False, float_format="%.4g")
pd.DataFrame(run_log).to_csv(f"{GP}/run_log.tsv", sep="\t", index=False)


# =========================== 论文表 2 与选择效率 ===========================
def fmt(v, se=None):
    if v is None or pd.isna(v):
        return "–"
    return f"{v:.2f}" if se is None or pd.isna(se) else f"{v:.2f} ({se:.2f})"


s0 = BIVAR_SCENARIOS[0]
U = uni[uni["scenario"] == s0].set_index("trait")
B = biv[biv["scenario"] == s0]
M = pd.DataFrame("", index=TRAITS, columns=TRAITS)
for t in TRAITS:
    M.loc[t, t] = fmt(U.loc[t, "h2"], U.loc[t, "h2_se"])
for _, r in B.iterrows():
    if r.get("model") == "failed":
        continue
    mark = ("*" if r["p_rg_eq_1"] < 0.05 else "") + ("†" if r["p_rg_eq_0"] < 0.05 else "")
    M.loc[r["trait1"], r["trait2"]] = fmt(r["rg"], r["rg_se"]) + mark   # * 显著小于 1；† 显著不为 0
    M.loc[r["trait2"], r["trait1"]] = fmt(r["rp"])
M.to_csv(f"{GP}/table2_matrix.tsv", sep="\t")

eff = []
if US_TRAIT in TRAITS:
    h_us = np.sqrt(U.loc[US_TRAIT, "h2"])
    for t in SITE_TRAITS:
        if t not in TRAITS:
            continue
        r = B[((B["trait1"] == US_TRAIT) & (B["trait2"] == t)) | ((B["trait2"] == US_TRAIT) & (B["trait1"] == t))]
        if len(r) and pd.notna(r.iloc[0].get("rg")):
            rg = r.iloc[0]["rg"]
            eff.append({"selected_on": US_TRAIT, "target": t, "rg": rg, "h2_US": U.loc[US_TRAIT, "h2"],
                        "h2_target": U.loc[t, "h2"],
                        "relative_efficiency": rg * h_us / np.sqrt(U.loc[t, "h2"])})
pd.DataFrame(eff).to_csv(f"{GP}/selection_efficiency.tsv", sep="\t", index=False, float_format="%.3f")

n_fail = int((biv["model"] == "failed").sum())
_rl = pd.DataFrame(run_log)
_bad = _rl[_rl["status"].isin(["failed", "LRT_MISSING"])] if len(_rl) else _rl
if len(_bad):
    print(f"[09] 警告: {len(_bad)} 次 GCTA 运行失败或 LRT 缺失（下面列出前 20 条；全部见 run_log.tsv）。"
          f"单性状的失败会改变保留的窝/栏效应，必须先解决再用结果:")
    print(_bad[["tag", "status", "note"]].head(20).to_string(index=False))
print(f"[09] 双性状完成；失败 {n_fail} 对（见 run_log.tsv）")
print("[09] 表 2（对角线 h²，上三角 rg (SE)，* = rg 显著小于 1，† = rg 显著不为 0；下三角 rp）:")
print(M.to_string())
if eff:
    print(pd.DataFrame(eff).round(3).to_string(index=False))

"""字段级评估指标。所有方案（只用小模型 / 只用大模型 / 协同）都用同一套指标，保证可比。

评估粒度是“字段值”而不是词级标签，因为视觉语言模型直接输出字段值，没有词级标签。

流程：
1. 小模型的词级 BIO 预测先用 `decode_bio` 解码成字段值；视觉语言模型直接给字段值。
2. 预测值和真实值都经过 `canonicalize` 归一化（大小写、空格、日期/金额提取）。
3. 每个字段按多重集合匹配统计 TP/FP/FN，算逐字段与总体（micro）P/R/F1。

SROIE 的四个字段每张票据各一个值，此时“字段 F1”与官方任务 3 的口径一致；
CORD 的菜品等字段一张票据有多个值，多重集合匹配可以处理。
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

Fields = Dict[str, List[str]]

_DATE_RE = re.compile(
    r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}"                       # 25/12/2018, 2018-12-25
    r"|\d{1,2}\s*[A-Za-z]{3,9}\.?\s*,?\s*\d{2,4}"               # 25 Dec 2018
    r"|[A-Za-z]{3,9}\.?\s*\d{1,2},?\s*\d{2,4}"                 # Dec 25, 2018
)
_AMOUNT_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def decode_bio(
    words: Sequence[str], labels: Sequence[str],
    scores: Optional[Sequence[float]] = None,
) -> Dict[str, List[dict]]:
    """把词级 BIO 标签解码成实体片段。

    返回 {实体: [{"text": 文本, "idxs": [词下标], "scores": [词级置信度]}, ...]}。
    孤立的 I- 标签视为新片段的开头（模型预测常出现这种情况）。
    """
    out: Dict[str, List[dict]] = {}
    cur: Optional[dict] = None
    cur_ent = None
    for i, lab in enumerate(labels):
        if lab == "O" or lab is None:
            cur, cur_ent = None, None
            continue
        tag, ent = lab.split("-", 1)
        if tag == "B" or ent != cur_ent or cur is None:
            cur = {"words": [], "idxs": [], "scores": []}
            out.setdefault(ent, []).append(cur)
            cur_ent = ent
        cur["words"].append(words[i])
        cur["idxs"].append(i)
        if scores is not None:
            cur["scores"].append(float(scores[i]))
    for spans in out.values():
        for s in spans:
            s["text"] = " ".join(s.pop("words"))
    return out


def select_spans(
    spans: Dict[str, List[dict]], single_value: Sequence[str] = ()
) -> Dict[str, List[dict]]:
    """按字段选择最终保留的片段（保留片段的全部信息，包括词下标）。

    single_value 里的字段（如 SROIE 的四个字段）只保留一个片段：
    选平均置信度最高的片段，没有置信度时选最长的。其余字段保留全部片段。
    """
    out: Dict[str, List[dict]] = {}
    for ent, ss in spans.items():
        if ent in single_value and len(ss) > 1:
            def key(s):
                sc = s.get("scores") or []
                return (sum(sc) / len(sc) if sc else 0.0, len(s["text"]))
            ss = [max(ss, key=key)]
        out[ent] = list(ss)
    return out


def spans_to_fields(spans: Dict[str, List[dict]], single_value: Sequence[str] = ()) -> Fields:
    """实体片段转字段值。单值字段的选择规则见 `select_spans`。"""
    return {ent: [s["text"] for s in ss] for ent, ss in select_spans(spans, single_value).items()}


def canonicalize(field: str, value: str) -> str:
    """归一化字段值。预测值和真实值都要过这一步再比较。"""
    v = re.sub(r"\s+", " ", str(value)).strip().upper()
    f = field.upper()
    if f == "DATE" or f.endswith(".DATE"):
        m = _DATE_RE.search(v)
        v = m.group(0) if m else v
        return re.sub(r"\s+", "", v)
    if f == "TOTAL" or "PRICE" in f or f.endswith("CNT"):
        nums = _AMOUNT_RE.findall(v)
        if nums:
            # 金额去掉千分位逗号；票据上的 "RM 9.00"、"TOTAL: 9.00" 都只留数字
            return nums[-1].replace(",", "")
        return v.replace(" ", "")
    # 其他文本字段：去掉标点前后多余空格，例如 ".K (TAMAN" 与 ".K(TAMAN"
    v = re.sub(r"\s*([(),.&:;/-])\s*", r"\1", v)
    return v


def values_match(field: str, pred: Sequence[str], gold: Sequence[str]) -> bool:
    """单元（一张票据的一种字段）是否正确：归一化后按多重集合比较；两边都为空也算正确。

    与 `field_prf` 里的 exact_match 口径一致（空白值忽略）。规格见 docs/algorithm.md 1.1 节。
    """
    pc = Counter(canonicalize(field, v) for v in pred if str(v).strip())
    gc = Counter(canonicalize(field, v) for v in gold if str(v).strip())
    return pc == gc


def field_prf(preds: Sequence[Fields], golds: Sequence[Fields]) -> dict:
    """逐字段与总体 P/R/F1。preds 和 golds 按票据一一对应。"""
    if len(preds) != len(golds):
        raise ValueError("预测与真实样本数量不一致")
    tp, fp, fn = Counter(), Counter(), Counter()
    doc_correct, doc_total = Counter(), Counter()
    for p, g in zip(preds, golds):
        for f in set(p) | set(g):
            pc = Counter(canonicalize(f, v) for v in p.get(f, []) if str(v).strip())
            gc = Counter(canonicalize(f, v) for v in g.get(f, []) if str(v).strip())
            hit = sum((pc & gc).values())
            tp[f] += hit
            fp[f] += sum(pc.values()) - hit
            fn[f] += sum(gc.values()) - hit
            if gc:
                doc_total[f] += 1
                doc_correct[f] += int(pc == gc)

    def prf(t, p_, n):
        prec = t / (t + p_) if t + p_ else 0.0
        rec = t / (t + n) if t + n else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    per_field = {}
    for f in sorted(set(tp) | set(fp) | set(fn)):
        per_field[f] = prf(tp[f], fp[f], fn[f])
        per_field[f]["support"] = tp[f] + fn[f]
        if doc_total[f]:
            per_field[f]["exact_match"] = round(doc_correct[f] / doc_total[f], 4)
    micro = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    macro_f1 = (sum(v["f1"] for v in per_field.values()) / len(per_field)) if per_field else 0.0
    return {"micro": micro, "macro_f1": round(macro_f1, 4), "per_field": per_field}


def routing_outcomes(units: Sequence, routed: set, final_values: Dict[tuple, List[str]]) -> dict:
    """路由结果的改对/改错统计（docs/algorithm.md 8.1 节）。

    units：路由单元（需有 sample_id、field、pred_values、gold_values、small_correct 属性，如 FieldUnit）。
    routed：被送去大模型的单元键 {(sample_id, field)}。
    final_values：{(sample_id, field): 合并后的最终值}；缺省的单元视为保持小模型的值。
    未送去的单元最终值必须等于小模型的值，否则报错（防止合并逻辑出错时悄悄算错）。

    返回：调用比例、送去的单元数、改对数（小模型错→最终对）、改错数（小模型对→最终错）、
    净收益（改对数 − 改错数）、改对率与改错率（分母都是送去的单元数）。
    """
    keys = {(u.sample_id, u.field) for u in units}
    unknown = set(routed) - keys
    if unknown:
        raise ValueError(f"routed 中有 {len(unknown)} 个不存在的单元，例如 {sorted(unknown)[:3]}")
    rescued = broken = 0
    for u in units:
        k = (u.sample_id, u.field)
        final = final_values.get(k, u.pred_values)
        if k not in routed and Counter(final) != Counter(u.pred_values):
            raise ValueError(f"单元 {k} 未送去大模型，但最终值与小模型不同")
        final_correct = values_match(u.field, final, u.gold_values)
        if not u.small_correct and final_correct:
            rescued += 1
        elif u.small_correct and not final_correct:
            broken += 1
    n, n_routed = len(units), len(routed)
    return {
        "num_units": n, "num_routed": n_routed,
        "vlm_call_ratio": round(n_routed / n, 4) if n else 0.0,
        "rescued": rescued, "broken": broken, "net_gain": rescued - broken,
        "rescue_rate": round(rescued / n_routed, 4) if n_routed else 0.0,
        "break_rate": round(broken / n_routed, 4) if n_routed else 0.0,
    }


def routing_summary(n_fields_total: int, n_fields_routed: int, latencies_s: Sequence[float]) -> dict:
    """协同方案的调用比例与耗时（平均、P95）。改对/改错统计见 `routing_outcomes`，
    解析失败率在大模型复核模块（M4）中统计。"""
    lat = list(latencies_s)
    return {
        "vlm_call_ratio": round(n_fields_routed / n_fields_total, 4) if n_fields_total else 0.0,
        "avg_latency_s": round(sum(lat) / len(lat), 4) if lat else 0.0,
        "p95_latency_s": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 4) if lat else 0.0,
    }

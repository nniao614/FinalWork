"""小模型错误类型分类（docs/algorithm.md 8.2 节，里程碑 M3）。

对每个小模型出错的单元，比较小模型的预测片段（FieldUnit.pred_spans）与真实片段（Sample.labels 的 BIO 解码），
按优先级分为：missing（漏抽）> spurious（多抽）> wrong_entity（误抽）> boundary（边界错误）> char（值内字符错误）。
真实值非空但没有词级标签的字段（SROIE 规则匹配失败）归为 unlabeled，不参与这五类。

多值字段的判定（algorithm.md 8.2 节末尾）：预测片段与真实片段按重叠词数贪心配对；配上的对词集合不同 → boundary；
未配上的预测片段若词全部落在某个已配对的真实片段里（拆分），或未配上的真实片段的词全部落在某个已配对的预测片段里（合并）
→ boundary；其余未配上的真实片段与预测片段先两两配成 wrong_entity，剩下的真实片段 → missing，剩下的预测片段 → spurious；
都没有 → char。单元记录 error_type（优先级最高的一类）和 error_types_all（出现过的所有类型）。

统计只在 oof_train 和 validation 上做，**不读取测试集**。

用法：
    python -m src.eval.error_types --config configs/router_sroie.yaml
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.eval.metrics import decode_bio, spans_to_fields, values_match

ERROR_TYPES = ["missing", "spurious", "wrong_entity", "boundary", "char"]   # 按优先级排序
UNLABELED = "unlabeled"
ALL_TYPES = ERROR_TYPES + [UNLABELED]


def gold_spans(words: Sequence[str], labels: Sequence[str], field: str) -> List[List[int]]:
    """真实片段：用与小模型预测相同的 decode_bio 解码词级标签。"""
    return [sp["idxs"] for sp in decode_bio(words, labels).get(field, [])]


def _match_spans(pred: Sequence[Sequence[int]], gold: Sequence[Sequence[int]]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """按重叠词数贪心配对（重叠最多的先配；只配有重叠的）。返回 (配上的对, 未配上的预测片段, 未配上的真实片段)。"""
    cands = []
    for i, p in enumerate(pred):
        ps = set(p)
        for j, g in enumerate(gold):
            ov = len(ps & set(g))
            if ov > 0:
                cands.append((-ov, i, j))
    cands.sort()
    used_p, used_g, pairs = set(), set(), []
    for _, i, j in cands:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j))
    return (pairs, [i for i in range(len(pred)) if i not in used_p],
            [j for j in range(len(gold)) if j not in used_g])


def classify_error(
    pred_spans: Sequence[Sequence[int]], gold_span_list: Sequence[Sequence[int]], gold_values: Sequence[str],
) -> Tuple[str, List[str]]:
    """对一个小模型出错的单元分类，返回 (error_type, error_types_all)。调用方保证该单元小模型出错。"""
    gold_nonempty = any(str(v).strip() for v in gold_values)
    if gold_nonempty and not gold_span_list:
        return UNLABELED, [UNLABELED]
    if not pred_spans and gold_nonempty:
        return "missing", ["missing"]
    if pred_spans and not gold_nonempty:
        return "spurious", ["spurious"]
    pairs, free_p, free_g = _match_spans(pred_spans, gold_span_list)
    types = set()
    if any(set(pred_spans[i]) != set(gold_span_list[j]) for i, j in pairs):
        types.add("boundary")
    # 拆分：未配上的预测片段的词全部落在某个已配对的真实片段里 → boundary（而不是 spurious）
    # 合并：未配上的真实片段的词全部落在某个已配对的预测片段里 → boundary（而不是 missing）
    paired_g = [set(gold_span_list[j]) for _, j in pairs]
    paired_p = [set(pred_spans[i]) for i, _ in pairs]
    split = [i for i in free_p if any(set(pred_spans[i]) <= g for g in paired_g)]
    merge = [j for j in free_g if any(set(gold_span_list[j]) <= p for p in paired_p)]
    if split or merge:
        types.add("boundary")
    free_p = [i for i in free_p if i not in split]
    free_g = [j for j in free_g if j not in merge]
    n_wrong = min(len(free_p), len(free_g))
    if n_wrong:
        types.add("wrong_entity")
    if len(free_g) > n_wrong:
        types.add("missing")
    if len(free_p) > n_wrong:
        types.add("spurious")
    if not types:
        types.add("char")
    all_types = [t for t in ERROR_TYPES if t in types]
    return all_types[0], all_types


def classify_units(units, samples_by_id: Dict[str, Any]) -> List[Dict[str, Any]]:
    """对小模型出错的单元分类，返回 [{sample_id, field, error_type, error_types_all}, ...]。"""
    out = []
    for u in units:
        if u.small_correct:
            continue
        s = samples_by_id[u.sample_id]
        et, all_t = classify_error(u.pred_spans, gold_spans(s.words, s.labels, u.field), u.gold_values)
        out.append({"sample_id": u.sample_id, "field": u.field, "error_type": et, "error_types_all": all_t})
    return out


def error_type_stats(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """两种统计：按主类型（每个单元只计一次，占比之和为 1）；按出现过的所有类型（一个单元可计入多类）。"""
    n = len(records)
    primary = Counter(r["error_type"] for r in records)
    anyc = Counter(t for r in records for t in r["error_types_all"])
    per_field: Dict[str, Counter] = {}
    for r in records:
        per_field.setdefault(r["field"], Counter())[r["error_type"]] += 1

    def table(c: Counter) -> Dict[str, Any]:
        return {t: {"count": c.get(t, 0), "ratio": round(c.get(t, 0) / n, 4) if n else 0.0} for t in ALL_TYPES}

    return {"num_error_units": n, "primary": table(primary), "any": table(anyc),
            "per_field_primary": {f: dict(c) for f, c in sorted(per_field.items())}}


def ceiling_crosstab(units, samples_by_id: Dict[str, Any], records: Sequence[Dict[str, Any]],
                     single_value: Sequence[str]) -> Dict[str, Any]:
    """OCR 上限（用真实词级标签解码也对不上真实值）与错误类型的交叉表，用于解释 char 类的数量。"""
    etype = {(r["sample_id"], r["field"]): r["error_type"] for r in records}
    ceiling_cache: Dict[str, dict] = {}
    tab: Counter = Counter()
    n_ceiling = 0
    for u in units:
        s = samples_by_id[u.sample_id]
        if s.id not in ceiling_cache:
            ceiling_cache[s.id] = spans_to_fields(decode_bio(s.words, s.labels), single_value)
        if values_match(u.field, ceiling_cache[s.id].get(u.field, []), u.gold_values):
            continue
        n_ceiling += 1
        tab["small_correct" if u.small_correct else etype[u.key]] += 1
    return {"num_ceiling_units": n_ceiling, "by_error_type": dict(sorted(tab.items()))}


def main(argv: Optional[list] = None) -> None:
    from src.common import REPO_ROOT, load_config, make_run_dir, parse_cli
    from src.data.io import load_jsonl
    from src.router.units import layoutlm_run, load_units, units_dir

    cfg_path, overrides = parse_cli(argv)
    cfg = load_config(cfg_path, overrides)
    dataset = cfg["data"]["dataset"]
    _, run_tag = layoutlm_run(cfg)
    udir = units_dir(cfg, run_tag)
    meta = json.loads((udir / "meta.json").read_text(encoding="utf-8"))
    data_dir = REPO_ROOT / cfg["data"]["processed_dir"] / dataset
    single_value = cfg["layoutlm"].get("single_value_fields") or []

    run_dir = make_run_dir(cfg, f"error_types_{dataset}")
    report: Dict[str, Any] = {"dataset": dataset, "units_dir": str(udir), "fields_to_route": meta["fields_to_route"]}
    # 只统计 oof_train 和 validation；测试集不读取
    for split, data_split in (("oof_train", "train"), ("validation", "validation")):
        samples = {s.id: s for s in load_jsonl(data_dir / f"{data_split}.jsonl")}
        units = load_units(udir / f"{split}.jsonl")
        records = classify_units(units, samples)
        with open(run_dir / f"unit_error_types_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[split] = {
            "num_samples": len(samples), "num_units": len(units),
            "units_per_sample": Counter(Counter(u.sample_id for u in units).values()),
            "num_small_errors": sum(u.label_error for u in units),
            "error_types": error_type_stats(records),
            "ceiling_crosstab": ceiling_crosstab(units, samples, records, single_value),
        }
        print(f"[{split}] 单元 {len(units)}，小模型出错 {report[split]['num_small_errors']}")
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入 {run_dir / 'report.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])

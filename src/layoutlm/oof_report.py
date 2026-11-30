"""M2 验收报告：OOF（5 折交叉验证预测）与 train_full（完整模型在训练集上的预测）、验证集的对比。

报告内容（写进 experiments/m2_cv/summary.md）：
a. oof_train 覆盖检查：覆盖全部训练票据、每张恰好一次，fold 与 folds.json 一致，hidden/logits 形状与类型正确。
b. OOF 与 train_full 的对比：字段级 micro F1（field_prf）、词级准确率（只统计真实标签不是 O 的词，
   预测的 BIO 标签须完全相同）、小模型出错的字段数（单元 = 一张票据的一种字段，用 values_match 判断）。
c. OOF micro F1 与 M1 完整模型验证集 F1 的对比。
另外列出每折最后一轮的学习率，与 M1 完整训练在第 E* 轮结束时的学习率对照。

用法：
    python -m src.layoutlm.oof_report --config configs/cv_sroie.yaml
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.eval.metrics import Fields, values_match

# SROIE 每张票据固定 4 个单元
SROIE_FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL"]


# ---------------------------------------------------------------- 纯 Python 的指标

def word_accuracy(gold_labels: Sequence[Sequence[str]], pred_labels: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """词级准确率：只统计真实标签不是 O 的词，预测标签（含 B-/I-）完全相同才算对。"""
    correct = total = 0
    for g, p in zip(gold_labels, pred_labels, strict=True):
        if len(g) != len(p):
            raise ValueError("真实标签与预测标签长度不一致")
        for gl, pl in zip(g, p):
            if gl == "O":
                continue
            total += 1
            correct += int(gl == pl)
    return {"correct": correct, "total": total, "accuracy": round(correct / total, 4) if total else 0.0}


def unit_errors(
    golds: Sequence[Fields], preds: Sequence[Fields], fields: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """小模型出错的单元（一张票据的一种字段）数。

    fields 给定：每张票据对其中每种字段各一个单元（无论是否预测出来）。
    fields 为 None：只统计真实值或预测值中出现过的字段（两边都为空的单元必然正确，不影响出错数）。
    """
    field_list = sorted(set(fields)) if fields is not None else None
    n_units = n_err = 0
    per_field: Counter = Counter()
    for g, p in zip(golds, preds, strict=True):
        fs = field_list if field_list is not None else sorted(set(g) | set(p))
        for f in fs:
            n_units += 1
            if not values_match(f, p.get(f, []), g.get(f, [])):
                n_err += 1
                per_field[f] += 1
    return {"units": n_units, "errors": n_err, "error_rate": round(n_err / n_units, 4) if n_units else 0.0,
            "per_field": dict(sorted(per_field.items()))}


def auto_route_fields(train_fields: Sequence[Fields], min_docs: int) -> List[str]:
    """fields_to_route=auto 的规则：训练集中至少出现在 min_docs 张票据里的字段（algorithm.md 1.3 节）。"""
    cnt: Counter = Counter()
    for f in train_fields:
        for k, v in f.items():
            if any(str(x).strip() for x in v):
                cnt[k] += 1
    return sorted(k for k, n in cnt.items() if n >= min_docs)


# ---------------------------------------------------------------- 读取缓存并生成报告

def _load_preds(path: Path) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def check_coverage(split_dir: Path, samples, n_labels: int, folds: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """检查缓存是否覆盖每张票据恰好一次，形状、类型、fold 是否正确，有无全零行。"""
    import numpy as np

    preds = _load_preds(split_dir / "preds.jsonl")
    with open(split_dir / "preds.jsonl", encoding="utf-8") as f:
        n_lines = sum(1 for line in f if line.strip())
    ids = [s.id for s in samples]
    npz_ids = sorted(p.stem for p in split_dir.glob("*.npz"))
    problems: List[str] = []
    if sorted(ids) != npz_ids:
        problems.append(f"npz 集合与票据集合不一致（npz {len(npz_ids)}，票据 {len(ids)}）")
    if sorted(preds) != sorted(ids) or n_lines != len(ids):
        problems.append(f"preds.jsonl 与票据集合不一致或有重复（{n_lines} 行，票据 {len(ids)}）")
    zero_rows = 0
    for s in samples:
        path = split_dir / f"{s.id}.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            h, l = z["hidden"], z["logits"]
            fold = int(z["fold"]) if "fold" in z else None
        if h.shape != (len(s.words), 768) or h.dtype != np.float16:
            problems.append(f"{s.id}: hidden 形状或类型错误 {h.shape} {h.dtype}")
        if l.shape != (len(s.words), n_labels) or l.dtype != np.float32:
            problems.append(f"{s.id}: logits 形状或类型错误 {l.shape} {l.dtype}")
        zero_rows += int((np.abs(h.astype(np.float32)).sum(1) == 0).sum() + (np.abs(l).sum(1) == 0).sum())
        if folds is not None:
            if fold is None or fold != folds.get(s.id) or preds.get(s.id, {}).get("fold") != fold:
                problems.append(f"{s.id}: fold 与 folds.json 不一致")
    if zero_rows:
        problems.append(f"有 {zero_rows} 行 hidden/logits 全为 0（有词没有取到结果）")
    return {"num_samples": len(ids), "num_npz": len(npz_ids), "ok": not problems, "problems": problems[:20]}


def split_metrics(split_dir: Path, samples, id2label: Dict[int, str],
                  unit_field_sets: Dict[str, Optional[List[str]]]) -> Dict[str, Any]:
    """一个缓存划分的三项指标：micro F1、词级准确率、出错单元数。"""
    import numpy as np

    from src.eval.metrics import field_prf

    preds = _load_preds(split_dir / "preds.jsonl")
    pred_fields = [preds[s.id]["fields"] for s in samples]
    gold_fields = [s.fields for s in samples]
    pred_labels = []
    for s in samples:
        with np.load(split_dir / f"{s.id}.npz") as z:
            pred_labels.append([id2label[int(i)] for i in z["logits"].argmax(-1)])
    prf = field_prf(pred_fields, gold_fields)
    return {
        "micro": prf["micro"], "macro_f1": prf["macro_f1"],
        "word_accuracy": word_accuracy([s.labels for s in samples], pred_labels),
        "unit_errors": {name: unit_errors(gold_fields, pred_fields, fs) for name, fs in unit_field_sets.items()},
    }


def main(argv: Optional[list] = None) -> None:
    from src.common import REPO_ROOT, load_config, make_run_dir, parse_cli

    from .cv import load_full_run
    from .dataset import load_label_list, load_split
    from .infer import cache_dir_for

    cfg_path, overrides = parse_cli(argv)
    cfg = load_config(cfg_path, overrides)
    dataset = cfg["data"]["dataset"]
    full_run_dir, run_tag, best_epoch = load_full_run(cfg)
    labels, _, id2label = load_label_list(cfg)
    train = load_split(cfg, "train")
    val = load_split(cfg, "validation")

    if dataset == "sroie":
        field_sets: Dict[str, Optional[List[str]]] = {"sroie_4_fields": SROIE_FIELDS}
    else:
        auto = auto_route_fields([s.fields for s in train], int(cfg["router"]["min_field_docs"]))
        field_sets = {"all_fields": None, f"auto_route_fields(>={cfg['router']['min_field_docs']}docs)": auto}

    report: Dict[str, Any] = {"dataset": dataset, "run_tag": run_tag, "full_run_dir": str(full_run_dir),
                              "best_epoch": best_epoch, "field_sets": field_sets}
    oof_dir = cache_dir_for(cfg, run_tag, "oof_train")
    oof_meta = json.loads((oof_dir / "meta.json").read_text(encoding="utf-8"))
    folds = json.loads((oof_dir / "folds.json").read_text(encoding="utf-8"))
    report["oof_coverage"] = check_coverage(oof_dir, train, len(labels), folds)
    report["fold_sizes"] = dict(sorted(Counter(folds.values()).items()))
    report["oof_train"] = split_metrics(oof_dir, train, id2label, field_sets)
    for split, samples in [("train_full", train), ("validation", val)]:
        d = oof_dir.with_name(split)
        if (d / "preds.jsonl").exists():
            report[split] = split_metrics(d, samples, id2label, field_sets)
        else:
            report[split] = {"missing": str(d)}

    # 学习率对照：每折最后一轮 vs M1 完整训练第 E* 轮结束时
    full_log_path = full_run_dir / "train_log.json"
    full_log = json.loads(full_log_path.read_text(encoding="utf-8")) if full_log_path.exists() else []
    epochs = oof_meta["epochs_per_fold"]
    full_lr = next((r["lr"] for r in full_log if r["epoch"] == epochs), None)   # 缺少训练日志时为 None
    report["lr_check"] = {"full_run_lr_at_epoch": {"epoch": epochs, "lr": full_lr},
                          "fold_final_lr": {m["fold"]: m.get("final_lr") for m in oof_meta["folds"]},
                          "fold_peak_mem_gb": {m["fold"]: m.get("peak_mem_gb") for m in oof_meta["folds"]}}

    out_dir = make_run_dir(cfg, f"lm_oof_report_{dataset}" + ("_smoke" if cfg["data"].get("limit") else ""))
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "field_sets"}, ensure_ascii=False, indent=1))
    print(f"报告已写入 {out_dir / 'report.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])

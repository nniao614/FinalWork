"""路由单元（FieldUnit）的定义、构造与大模型结果合并（docs/algorithm.md 1.1～1.3 节，里程碑 M3）。

路由的最小单位是“一张票据的一种字段”。无论小模型是否预测出该字段，单元都存在（漏抽也要能被路由）。

- 单元从小模型缓存（M1/M2 的 preds.jsonl）构造，写到
  outputs/cache/units/<dataset>/<小模型 run_tag>/{oof_train,validation,test}.jsonl，外加 meta.json。
- 大模型结果之后用 `join_vlm` 合并，写到新的 tag `<小模型 tag>__<大模型版本>__<prompt_version>`，不改原文件。
- 只参与路由的字段（fields_to_route）生成单元；其余字段直接用小模型结果，照常参与 F1 评估（见 merge_final_fields）。

本文件的函数只用纯 Python，入口 main 才读取真实数据。

用法：
    python -m src.router.units --config configs/router_sroie.yaml
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.data.schema import Sample
from src.eval.metrics import Fields, values_match

# 单元文件对应的小模型缓存划分
UNIT_SPLITS = ("oof_train", "validation", "test")
# 每个划分允许合并的大模型结果来源（docs/algorithm.md 3.4 节）：
# oof_train 只能用 2 折 LoRA 交叉推理（cv）或零样本（zeroshot）；验证集、测试集只能用全量 LoRA（full）或零样本
ALLOWED_VLM_SOURCES = {
    "oof_train": {"cv", "zeroshot"},
    "validation": {"full", "zeroshot"},
    "test": {"full", "zeroshot"},
}

UnitKey = Tuple[str, str]   # (sample_id, field)


@dataclass
class FieldUnit:
    sample_id: str
    field: str
    pred_values: List[str]          # 小模型预测值（spans_to_fields 的结果），可能为空
    span_idxs: List[int]            # 小模型预测片段覆盖的所有词下标（= pred_spans 的并集，升序），可能为空
    pred_spans: List[List[int]]     # 选中的各个预测片段的词下标，分开存，与 pred_values 一一对应
    gold_values: List[str]
    small_correct: bool
    vlm_values: Optional[List[str]] = None   # 大模型复核结果（无定向提示版本）；解析失败或尚未合并为 None
    vlm_correct: Optional[bool] = None
    is_simulated: bool = False      # 是否为模拟错误样本（第 6 节）
    sim_op: Optional[str] = None

    @property
    def key(self) -> UnitKey:
        return (self.sample_id, self.field)

    @property
    def label_rescue(self) -> int:  # 本文训练目标：小模型错且大模型对
        return int((not self.small_correct) and bool(self.vlm_correct))

    @property
    def label_error(self) -> int:   # 对照组训练目标：小模型错
        return int(not self.small_correct)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FieldUnit":
        return cls(**d)


# ---------------------------------------------------------------- 路由字段

def auto_fields_to_route(train_fields: Sequence[Fields], min_docs: int) -> List[str]:
    """auto 规则：训练集中至少出现在 min_docs 张票据里（值非空）的字段，按名称排序。"""
    cnt: Counter = Counter()
    for f in train_fields:
        for k, v in f.items():
            if any(str(x).strip() for x in v):
                cnt[k] += 1
    return sorted(k for k, n in cnt.items() if n >= min_docs)


def resolve_fields_to_route(router_cfg: Dict[str, Any], train_samples: Sequence[Sample]) -> List[str]:
    """router.fields_to_route 为 auto 时按训练集统计；也可以直接写字段列表。"""
    spec = router_cfg.get("fields_to_route", "auto")
    if spec == "auto":
        return auto_fields_to_route([s.fields for s in train_samples], int(router_cfg["min_field_docs"]))
    if not isinstance(spec, list) or not spec:
        raise ValueError(f"router.fields_to_route 必须是 auto 或非空字段列表：{spec!r}")
    return sorted(spec)


# ---------------------------------------------------------------- 构造单元

def build_units(
    samples: Sequence[Sample], pred_records: Dict[str, dict], fields: Sequence[str],
) -> List[FieldUnit]:
    """每张票据 × 每种路由字段各一个单元（按票据 id、字段名排序）。

    pred_records：{sample_id: preds.jsonl 的一行}，需含 "fields" 和 "spans"（选中片段的词下标）。
    """
    ids = {s.id for s in samples}
    missing = sorted(ids - set(pred_records))
    extra = sorted(set(pred_records) - ids)
    if missing or extra:
        raise ValueError(f"小模型预测与票据集合不一致：缺 {len(missing)} 张（如 {missing[:3]}），多 {len(extra)} 张")
    units: List[FieldUnit] = []
    for s in sorted(samples, key=lambda x: x.id):
        rec = pred_records[s.id]
        for f in sorted(fields):
            values = list(rec["fields"].get(f, []))
            spans = [sorted(int(i) for i in sp) for sp in rec["spans"].get(f, [])]
            if len(spans) != len(values):
                raise ValueError(f"{s.id}/{f}：预测值 {len(values)} 个，片段 {len(spans)} 个，不一致")
            gold = list(s.fields.get(f, []))
            units.append(FieldUnit(
                sample_id=s.id, field=f, pred_values=values,
                span_idxs=sorted({i for sp in spans for i in sp}), pred_spans=spans,
                gold_values=gold, small_correct=values_match(f, values, gold),
            ))
    return units


def merge_final_fields(
    small_fields: Fields, unit_values: Dict[str, List[str]], fields_to_route: Iterable[str],
) -> Fields:
    """合并一张票据的最终字段：路由字段用单元的最终值（未送大模型时就是小模型的值），
    其余字段保留小模型结果。最终值为空列表时该字段不出现。"""
    route = set(fields_to_route)
    out: Fields = {f: list(v) for f, v in small_fields.items() if f not in route}
    for f in route:
        v = unit_values.get(f, small_fields.get(f, []))
        if v:
            out[f] = list(v)
    return out


# ---------------------------------------------------------------- 合并大模型结果

def joined_tag(base_tag: str, vlm_tag: str, prompt_version: str) -> str:
    """合并大模型结果后的单元 tag，例如 20261117_234201_lm_sroie__qwen25vl3b-lora-full__v1。"""
    return f"{base_tag}__{vlm_tag}__{prompt_version}"


def join_vlm(
    units: Sequence[FieldUnit], split: str, vlm_meta: Dict[str, Any],
    vlm_lookup: Callable[[str], Optional[Fields]],
) -> List[FieldUnit]:
    """把大模型的复核结果（无定向提示版本）合并进已有单元，返回新的单元列表，不修改原单元。

    vlm_meta：大模型缓存的元信息，必须有 "source"（cv / full / zeroshot），并与 split 匹配（ALLOWED_VLM_SOURCES）。
    vlm_lookup(sample_id)：返回该票据大模型解析出的字段字典；解析失败返回 None；没有这张票据的结果时抛 KeyError。
    解析成功时 vlm_values 为该字段的值（大模型认为不存在时为 []），vlm_correct 用 values_match 判断；
    解析失败时两者都为 None（label_rescue 为 0，合并时回退到小模型结果）。
    """
    if split not in ALLOWED_VLM_SOURCES:
        raise ValueError(f"未知划分：{split}")
    source = vlm_meta.get("source")
    if source not in ALLOWED_VLM_SOURCES[split]:
        raise ValueError(
            f"{split} 只能合并来源为 {sorted(ALLOWED_VLM_SOURCES[split])} 的大模型结果，"
            f"而该缓存的来源是 {source!r}（见 docs/algorithm.md 3.4 节）")
    out: List[FieldUnit] = []
    cache: Dict[str, Optional[Fields]] = {}
    for u in units:
        if u.is_simulated:
            raise ValueError("模拟错误单元不应保存在单元文件中，join_vlm 只处理真实单元")
        if u.sample_id not in cache:
            cache[u.sample_id] = vlm_lookup(u.sample_id)
        parsed = cache[u.sample_id]
        if parsed is None:
            out.append(replace(u, vlm_values=None, vlm_correct=None))
        else:
            vals = [str(v) for v in (parsed.get(u.field) or [])]
            out.append(replace(u, vlm_values=vals, vlm_correct=values_match(u.field, vals, u.gold_values)))
    return out


# ---------------------------------------------------------------- 读写

def save_units(units: Sequence[FieldUnit], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")


def load_units(path: Path) -> List[FieldUnit]:
    with open(path, encoding="utf-8") as f:
        return [FieldUnit.from_dict(json.loads(line)) for line in f if line.strip()]


def load_pred_records(path: Path) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    out = {r["id"]: r for r in recs}
    if len(out) != len(recs):
        raise ValueError(f"{path} 中有重复的票据")
    return out


def units_dir(cfg: Dict[str, Any], tag: str) -> Path:
    from src.common import REPO_ROOT
    return REPO_ROOT / cfg["cache_dir"] / "units" / cfg["data"]["dataset"] / tag


def layoutlm_run(cfg: Dict[str, Any]) -> Tuple[Path, str]:
    """router.layoutlm_run_dir：M1 完整模型的训练运行目录，其目录名即小模型缓存的 run_tag。"""
    from src.common import REPO_ROOT
    d = (cfg.get("router") or {}).get("layoutlm_run_dir")
    if not d:
        raise ValueError("请用 router.layoutlm_run_dir 指定 M1 完整模型的训练运行目录")
    p = Path(d)
    return (p if p.is_absolute() else REPO_ROOT / p), Path(d).name


# ---------------------------------------------------------------- 入口

def main(argv: Optional[list] = None) -> None:
    from src.common import REPO_ROOT, git_commit, load_config, parse_cli

    from src.layoutlm.infer import cache_dir_for
    from src.data.io import load_jsonl

    cfg_path, overrides = parse_cli(argv)
    cfg = load_config(cfg_path, overrides)
    dataset = cfg["data"]["dataset"]
    _, run_tag = layoutlm_run(cfg)
    out_dir = units_dir(cfg, run_tag)
    if out_dir.exists():
        raise FileExistsError(f"单元目录已存在，不覆盖：{out_dir}")

    data_dir = REPO_ROOT / cfg["data"]["processed_dir"] / dataset
    samples = {sp: sorted(load_jsonl(data_dir / f"{sp}.jsonl"), key=lambda s: s.id)
               for sp in ("train", "validation", "test")}
    fields = resolve_fields_to_route(cfg["router"], samples["train"])
    print(f"{dataset} 路由字段（{len(fields)} 种）：{fields}")

    split_samples = {"oof_train": samples["train"], "validation": samples["validation"], "test": samples["test"]}
    built = {}
    for sp in UNIT_SPLITS:
        cache = cache_dir_for(cfg, run_tag, sp)
        units = build_units(split_samples[sp], load_pred_records(cache / "preds.jsonl"), fields)
        if len(units) != len(split_samples[sp]) * len(fields):
            raise RuntimeError(f"{sp}：单元数 {len(units)} 不等于票据数 × 字段数")
        built[sp] = (units, cache)
    out_dir.mkdir(parents=True)
    meta: Dict[str, Any] = {
        "dataset": dataset, "layoutlm_run_tag": run_tag,
        "fields_to_route": fields,
        "fields_to_route_rule": cfg["router"].get("fields_to_route", "auto"),
        "min_field_docs": cfg["router"].get("min_field_docs"),
        "git_commit": git_commit(), "vlm_joined": None, "splits": {},
        "note": "单元只覆盖 fields_to_route 中的字段；其余字段直接用小模型结果，照常参与 F1 评估。",
    }
    for sp, (units, cache) in built.items():
        save_units(units, out_dir / f"{sp}.jsonl")
        meta["splits"][sp] = {
            "num_samples": len(split_samples[sp]), "num_units": len(units),
            "source_cache": str(cache.relative_to(REPO_ROOT)).replace("\\", "/"),
        }
        # 测试集只报告单元数，不报告任何与真实值有关的数字
        print(f"[{sp}] {len(split_samples[sp])} 张票据，{len(units)} 个单元")
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"单元已写入 {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])

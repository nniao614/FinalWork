"""路由单元：构造、路由字段、最终字段合并、大模型结果合并（含来源检查）。只用手工样本，CI 可跑。"""

import pytest

from src.data.schema import Sample
from src.router.units import (FieldUnit, auto_fields_to_route, build_units, join_vlm, joined_tag,
                              load_units, merge_final_fields, resolve_fields_to_route, save_units)


def _sample(sid, fields):
    return Sample(id=sid, source="cord", split="train", image_path="x.jpg", width=10, height=10,
                  words=["w"] * 6, boxes=[[0, 0, 1, 1]] * 6, labels=["O"] * 6, fields=fields)


SAMPLES = [
    _sample("a", {"TOTAL": ["9.00"], "MENU.NM": ["Tea", "Rice"]}),
    _sample("b", {"TOTAL": ["5.00"]}),
]
PREDS = {
    "a": {"id": "a", "fields": {"TOTAL": ["RM 9.00"], "MENU.NM": ["Tea", "Rice Bowl"]},
          "spans": {"TOTAL": [[4]], "MENU.NM": [[0], [2, 1]]}},
    "b": {"id": "b", "fields": {"COMPANY": ["X"]}, "spans": {"COMPANY": [[0]]}},
}


def test_build_units_one_per_sample_and_field():
    units = build_units(SAMPLES, PREDS, ["TOTAL", "MENU.NM"])
    assert [(u.sample_id, u.field) for u in units] == [("a", "MENU.NM"), ("a", "TOTAL"), ("b", "MENU.NM"), ("b", "TOTAL")]
    by = {u.key: u for u in units}
    a_nm = by[("a", "MENU.NM")]
    assert a_nm.pred_spans == [[0], [1, 2]]          # 各片段分开存，片段内升序
    assert a_nm.span_idxs == [0, 1, 2]              # 并集
    assert not a_nm.small_correct                   # Rice Bowl ≠ Rice
    assert by[("a", "TOTAL")].small_correct         # RM 9.00 归一化后等于 9.00
    b_total = by[("b", "TOTAL")]                     # 漏抽：单元照样存在
    assert b_total.pred_values == [] and b_total.pred_spans == [] and not b_total.small_correct
    assert by[("b", "MENU.NM")].small_correct        # 两边都为空算正确
    assert all(u.vlm_values is None and u.vlm_correct is None for u in units)
    assert b_total.label_error == 1 and b_total.label_rescue == 0


def test_build_units_rejects_missing_predictions():
    with pytest.raises(ValueError):
        build_units(SAMPLES, {"a": PREDS["a"]}, ["TOTAL"])


def test_save_load_roundtrip(tmp_path):
    units = build_units(SAMPLES, PREDS, ["TOTAL"])
    save_units(units, tmp_path / "u.jsonl")
    assert load_units(tmp_path / "u.jsonl") == units


def test_auto_fields_to_route():
    fields = [{"A": ["1"], "B": ["x"]}, {"A": ["2"], "B": [""]}, {"A": ["3"]}]
    assert auto_fields_to_route(fields, 2) == ["A"]
    cfg = {"fields_to_route": "auto", "min_field_docs": 1}
    assert resolve_fields_to_route(cfg, [_sample(str(i), f) for i, f in enumerate(fields)]) == ["A", "B"]
    assert resolve_fields_to_route({"fields_to_route": ["B", "A"]}, []) == ["A", "B"]


def test_merge_final_fields_keeps_non_routed_small_results():
    small = {"TOTAL": ["9.00"], "MENU.NM": ["Tea"], "MENU.ETC": ["x"]}
    out = merge_final_fields(small, {"TOTAL": ["10.00"], "MENU.NM": []}, ["TOTAL", "MENU.NM"])
    assert out == {"TOTAL": ["10.00"], "MENU.ETC": ["x"]}    # MENU.ETC 不路由，保留小模型结果


# ---------------------------------------------------------------- 合并大模型结果

def _vlm(results):
    def lookup(sid):
        return results[sid]
    return lookup


def test_join_vlm_sets_values_and_correctness():
    units = build_units(SAMPLES, PREDS, ["TOTAL", "MENU.NM"])
    vlm = {"a": {"TOTAL": ["9.00"], "MENU.NM": ["Tea", "Rice"]}, "b": None}    # b 解析失败
    joined = join_vlm(units, "validation", {"source": "full"}, _vlm(vlm))
    by = {u.key: u for u in joined}
    assert by[("a", "MENU.NM")].vlm_correct and by[("a", "MENU.NM")].label_rescue == 1
    assert by[("a", "TOTAL")].vlm_correct and by[("a", "TOTAL")].label_rescue == 0   # 小模型本来就对
    assert by[("b", "TOTAL")].vlm_values is None and by[("b", "TOTAL")].vlm_correct is None
    assert by[("b", "TOTAL")].label_rescue == 0
    assert all(u.vlm_values is None for u in units)          # 原单元不被修改


def test_join_vlm_null_field_means_empty_list():
    units = build_units(SAMPLES, PREDS, ["MENU.NM"])
    joined = join_vlm(units, "test", {"source": "zeroshot"}, _vlm({"a": {}, "b": {"MENU.NM": None}}))
    assert [u.vlm_values for u in joined] == [[], []]
    assert [u.vlm_correct for u in joined] == [False, True]   # b 的真实值也为空


@pytest.mark.parametrize("split,source,ok", [
    ("oof_train", "cv", True), ("oof_train", "zeroshot", True), ("oof_train", "full", False),
    ("validation", "full", True), ("validation", "zeroshot", True), ("validation", "cv", False),
    ("test", "full", True), ("test", "zeroshot", True), ("test", "cv", False),
])
def test_join_vlm_checks_source_matches_split(split, source, ok):
    units = build_units(SAMPLES, PREDS, ["TOTAL"])
    vlm = _vlm({"a": {"TOTAL": ["9.00"]}, "b": {"TOTAL": ["5.00"]}})
    if ok:
        assert len(join_vlm(units, split, {"source": source}, vlm)) == 2
    else:
        with pytest.raises(ValueError):
            join_vlm(units, split, {"source": source}, vlm)


def test_join_vlm_requires_source_and_all_samples():
    units = build_units(SAMPLES, PREDS, ["TOTAL"])
    with pytest.raises(ValueError):
        join_vlm(units, "validation", {}, _vlm({"a": {}, "b": {}}))          # 没有标明来源
    with pytest.raises(KeyError):
        join_vlm(units, "validation", {"source": "full"}, _vlm({"a": {}}))   # 缺少票据 b 的结果
    sim = [FieldUnit(**{**units[0].to_dict(), "is_simulated": True})]
    with pytest.raises(ValueError):
        join_vlm(sim, "oof_train", {"source": "cv"}, _vlm({"a": {}}))


def test_joined_tag():
    assert joined_tag("20261117_lm_sroie", "qwen-lora", "v1") == "20261117_lm_sroie__qwen-lora__v1"

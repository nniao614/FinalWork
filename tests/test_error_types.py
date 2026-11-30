"""错误类型分类（algorithm.md 8.2 节）：单值字段的五类、unlabeled、多值字段的配对规则。"""

from src.eval.error_types import classify_error, error_type_stats, gold_spans


def test_single_value_types():
    assert classify_error([], [[3]], ["9.00"]) == ("missing", ["missing"])
    assert classify_error([[3]], [], []) == ("spurious", ["spurious"])
    assert classify_error([[5]], [[3]], ["9.00"]) == ("wrong_entity", ["wrong_entity"])
    assert classify_error([[3, 4]], [[3]], ["9.00"]) == ("boundary", ["boundary"])
    assert classify_error([[3]], [[3]], ["9.00"]) == ("char", ["char"])


def test_unlabeled_when_gold_has_value_but_no_span():
    assert classify_error([[3]], [], ["9.00"]) == ("unlabeled", ["unlabeled"])
    assert classify_error([], [], ["9.00"]) == ("unlabeled", ["unlabeled"])


def test_multi_value_pairing():
    gold = [[0, 1], [5], [8]]
    # 片段 0 边界错误；片段 [5] 对；真实 [8] 未配上 → missing
    assert classify_error([[0], [5]], gold, ["a", "b", "c"]) == ("missing", ["missing", "boundary"])
    # 多出一个与真实片段都不重叠的预测片段 → spurious
    assert classify_error([[0, 1], [5], [8], [10]], gold, ["a", "b", "c"]) == ("spurious", ["spurious"])
    # 未配上的真实 [8] 与未配上的预测 [9] 两两配成 wrong_entity
    assert classify_error([[0, 1], [5], [9]], gold, ["a", "b", "c"]) == ("wrong_entity", ["wrong_entity"])
    # 未配上的真实 2 个、预测 1 个：1 个 wrong_entity，剩 1 个 missing
    assert classify_error([[0, 1], [9]], gold, ["a", "b", "c"]) == ("missing", ["missing", "wrong_entity"])
    # 片段全部对上但值不对 → char
    assert classify_error([[0, 1], [5], [8]], gold, ["a", "b", "c"]) == ("char", ["char"])


def test_greedy_pairing_prefers_larger_overlap():
    # 预测 [1,2,3] 与真实 [0,1,2,3] 重叠 3、与 [3,4] 重叠 1；应与前者配对，另一个真实片段 [3,4] 无可配 → missing
    assert classify_error([[1, 2, 3]], [[0, 1, 2, 3], [3, 4]], ["a", "b"]) == ("missing", ["missing", "boundary"])


def test_gold_spans_from_bio():
    words = ["a", "b", "c", "d"]
    labels = ["B-X", "I-X", "O", "B-X"]
    assert gold_spans(words, labels, "X") == [[0, 1], [3]]
    assert gold_spans(words, labels, "Y") == []


def test_error_type_stats_primary_and_any():
    recs = [
        {"field": "A", "error_type": "missing", "error_types_all": ["missing", "boundary"]},
        {"field": "A", "error_type": "boundary", "error_types_all": ["boundary"]},
        {"field": "B", "error_type": "char", "error_types_all": ["char"]},
        {"field": "B", "error_type": "unlabeled", "error_types_all": ["unlabeled"]},
    ]
    st = error_type_stats(recs)
    assert st["num_error_units"] == 4
    assert st["primary"]["boundary"] == {"count": 1, "ratio": 0.25}
    assert st["any"]["boundary"] == {"count": 2, "ratio": 0.5}
    assert sum(v["count"] for v in st["primary"].values()) == 4
    assert st["per_field_primary"] == {"A": {"missing": 1, "boundary": 1}, "B": {"char": 1, "unlabeled": 1}}


def test_split_is_boundary_not_spurious():
    # 小模型把真实片段 [0,1,2] 拆成 [0,1] 和 [2]：[2] 未配上，但全部落在已配对的真实片段里 → boundary
    assert classify_error([[0, 1], [2]], [[0, 1, 2]], ["a b c"]) == ("boundary", ["boundary"])
    # 多值字段中的拆分，同时还漏了另一个值：主类型仍是 missing，出现过的类型含 boundary
    assert classify_error([[0, 1], [2]], [[0, 1, 2], [5]], ["a", "b"]) == ("missing", ["missing", "boundary"])


def test_merge_is_boundary_not_missing():
    # 小模型把真实片段 [0,1] 和 [2] 合成 [0,1,2]：[2] 未配上，但全部落在已配对的预测片段里 → boundary
    assert classify_error([[0, 1, 2]], [[0, 1], [2]], ["a", "b"]) == ("boundary", ["boundary"])


def test_partial_overlap_outside_paired_span_is_not_split():
    # 未配上的预测片段 [2,3] 只有一部分落在已配对的真实片段 [0,1,2] 里（3 在外面）→ 仍记为 spurious
    assert classify_error([[0, 1], [2, 3]], [[0, 1, 2]], ["a"]) == ("spurious", ["spurious", "boundary"])

"""M2：折的划分、断点续跑、学习率曲线、验收指标的单元测试。

折的划分、续跑与指标只依赖纯 Python（CI 可跑）；学习率测试需要 torch 和 transformers，CI 里自动跳过。
"""

import json
import math

import pytest

from src.data.schema import Sample
from src.layoutlm.cv import (finalize_folds, fold_preds_path, fold_progress_path, make_folds, run_folds)
from src.layoutlm.oof_report import auto_route_fields, unit_errors, word_accuracy


def _sample(i: int) -> Sample:
    return Sample(id=f"s{i:03d}", source="sroie", split="train", image_path="x.jpg", width=10, height=10,
                  words=["a"], boxes=[[0, 0, 1, 1]], labels=["O"], fields={})


# ---------------------------------------------------------------- 折的划分

def test_make_folds_balanced_and_deterministic():
    ids = [f"s{i:03d}" for i in range(563)]
    folds = make_folds(ids, 5, seed=42)
    assert set(folds) == set(ids)                        # 每张恰好一折
    sizes = sorted(list(folds.values()).count(k) for k in range(5))
    assert sizes == [112, 112, 113, 113, 113]            # 均分，相差不超过 1
    assert make_folds(list(reversed(ids)), 5, seed=42) == folds   # 与输入顺序无关
    assert make_folds(ids, 5, seed=7) != folds           # 换种子结果不同


def test_make_folds_rejects_duplicates():
    with pytest.raises(ValueError):
        make_folds(["a", "a", "b", "c", "d", "e"], 5)


# ---------------------------------------------------------------- 断点续跑

class _FakeRunner:
    """假的训练与写盘函数：记录被调用的折；fail_on 指定的折抛异常，模拟中途中断。"""

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def train_predict(self, k, train, test):
        self.calls.append(k)
        assert not {s.id for s in train} & {s.id for s in test}   # 训练与本折不重叠
        if k == self.fail_on:
            raise RuntimeError("模拟中断")
        return [s.id for s in test], {"run_dir": f"run{len(self.calls)}", "git_commit": "abc"}

    @staticmethod
    def write_fold(pdir, k, test, payload):
        for sid in payload:
            (pdir / f"{sid}.npz").write_bytes(b"x")
        path = fold_preds_path(pdir, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({"id": sid, "fold": k}) + "\n" for sid in payload), encoding="utf-8")


def test_run_folds_skips_completed_folds_after_interruption(tmp_path):
    samples = [_sample(i) for i in range(23)]
    folds = make_folds([s.id for s in samples], 5)
    partial = tmp_path / "oof_train.partial"
    final = tmp_path / "oof_train"

    # 第一次运行：第 2 折中断，第 0、1 折已写盘并有完成标记
    r1 = _FakeRunner(fail_on=2)
    with pytest.raises(RuntimeError):
        run_folds(samples, folds, 5, partial, r1.train_predict, r1.write_fold, log=lambda m: None)
    assert r1.calls == [0, 1, 2]
    assert fold_progress_path(partial, 0).exists() and fold_progress_path(partial, 1).exists()
    assert not fold_progress_path(partial, 2).exists()
    with pytest.raises(RuntimeError):            # 未全部完成时不能收尾
        finalize_folds(partial, final, folds, 5, {})

    # 重新启动：跳过 0、1 折，只跑 2、3、4 折，并在日志里说明
    logs = []
    r2 = _FakeRunner()
    status = run_folds(samples, folds, 5, partial, r2.train_predict, r2.write_fold, log=logs.append)
    assert r2.calls == [2, 3, 4]
    assert status == {"skipped": [0, 1], "ran": [2, 3, 4]}
    assert any("跳过" in m and "[0, 1]" in m for m in logs)

    meta = finalize_folds(partial, final, folds, 5, {"note": "x"})
    assert final.exists() and not partial.exists()
    preds = [json.loads(l) for l in (final / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [p["id"] for p in preds] == sorted(s.id for s in samples)        # 每张恰好一次
    assert all(p["fold"] == folds[p["id"]] for p in preds)
    assert len(list(final.glob("*.npz"))) == 23
    assert [m["fold"] for m in meta["folds"]] == [0, 1, 2, 3, 4]
    # 第 0、1 折来自第一次运行（run1、run2），第 2、3、4 折来自第二次运行（run1、run2、run3）
    assert meta["cv_run_dirs"] == ["run1", "run2", "run3"]
    assert json.loads((final / "meta.json").read_text(encoding="utf-8"))["note"] == "x"

    # 最终目录已存在时收尾报错（不覆盖）
    with pytest.raises(FileExistsError):
        finalize_folds(final, final, folds, 5, {})


def test_run_folds_rejects_changed_fold_assignment(tmp_path):
    samples = [_sample(i) for i in range(10)]
    partial = tmp_path / "p"
    r = _FakeRunner()
    run_folds(samples, make_folds([s.id for s in samples], 5, seed=42), 5, partial,
              r.train_predict, r.write_fold, log=lambda m: None)
    with pytest.raises(ValueError):
        run_folds(samples, make_folds([s.id for s in samples], 5, seed=1), 5, partial,
                  r.train_predict, r.write_fold, log=lambda m: None)


# ---------------------------------------------------------------- 学习率曲线

def _lr_at_end_of_epochs(lm, n_batches, n_epochs):
    """按 train_model 的方式步进学习率（含梯度累积），返回每轮结束时的学习率。"""
    import torch

    from src.layoutlm.train import build_scheduler, is_optimizer_step

    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([param], lr=lm["lr"])
    steps_per_epoch = math.ceil(n_batches / lm["grad_accum"])
    sched = build_scheduler(opt, lm, steps_per_epoch)
    out = []
    for _ in range(n_epochs):
        for step in range(1, n_batches + 1):
            if is_optimizer_step(step, n_batches, lm["grad_accum"]):
                opt.step()
                sched.step()
        out.append(sched.get_last_lr()[0])
    return out


def test_fixed_epochs_lr_matches_full_training():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    lm = {"lr": 5e-5, "epochs": 30, "warmup_ratio": 0.1, "grad_accum": 4}
    e_star, n_batches = 9, 143                    # SROIE：571 个窗口 / batch 4
    fixed = _lr_at_end_of_epochs(lm, n_batches, e_star)
    full = _lr_at_end_of_epochs(lm, n_batches, lm["epochs"])
    assert fixed[-1] == full[e_star - 1]          # 第 E* 轮结束时完全相同
    spe = math.ceil(n_batches / lm["grad_accum"])
    total, warm = spe * 30, int(0.1 * spe * 30)
    assert fixed[-1] == pytest.approx(lm["lr"] * (total - e_star * spe) / (total - warm))
    assert fixed[-1] > 0.5 * lm["lr"]             # 没有被压缩到 0
    assert full[-1] == pytest.approx(0.0, abs=1e-12)

    # 交叉验证每折只有 80% 的数据：按步数计的曲线不同，但按轮数比例相同，第 E* 轮结束时只差取整误差
    fold = _lr_at_end_of_epochs(lm, int(n_batches * 0.8), e_star)
    assert fold[-1] == pytest.approx(full[e_star - 1], rel=0.01)


# ---------------------------------------------------------------- 验收指标

def test_word_accuracy_only_counts_non_o_words():
    gold = [["O", "B-TOTAL", "I-TOTAL", "O"], ["B-DATE"]]
    pred = [["B-TOTAL", "B-TOTAL", "B-TOTAL", "O"], ["B-DATE"]]
    # 非 O 的词 3 个：B-TOTAL 对、I-TOTAL 被预测成 B-TOTAL 算错、B-DATE 对；gold 为 O 的误报不计入
    assert word_accuracy(gold, pred) == {"correct": 2, "total": 3, "accuracy": 0.6667}


def test_unit_errors_counts_document_field_units():
    golds = [{"TOTAL": ["9.00"], "DATE": ["01/01/2018"]}, {"TOTAL": ["5.00"]}]
    preds = [{"TOTAL": ["RM 9.00"], "DATE": []}, {"TOTAL": ["5.00"], "COMPANY": ["X"]}]
    # 固定字段集合：2 张 × 4 种 = 8 个单元；出错：第 1 张 DATE（漏抽）、第 2 张 COMPANY（多抽）
    r = unit_errors(golds, preds, ["COMPANY", "DATE", "ADDRESS", "TOTAL"])
    assert (r["units"], r["errors"]) == (8, 2)
    assert r["per_field"] == {"COMPANY": 1, "DATE": 1}
    # 只看出现过的字段：第 1 张 {TOTAL, DATE}，第 2 张 {TOTAL, COMPANY}，出错数相同
    r2 = unit_errors(golds, preds)
    assert (r2["units"], r2["errors"]) == (4, 2)


def test_unit_errors_multivalue_is_multiset():
    golds = [{"MENU.NM": ["A", "B", "B"]}]
    assert unit_errors(golds, [{"MENU.NM": ["B", "A", "B"]}])["errors"] == 0
    assert unit_errors(golds, [{"MENU.NM": ["A", "B"]}])["errors"] == 1


def test_auto_route_fields():
    fields = [{"A": ["1"], "B": ["x"]}, {"A": ["2"], "B": [""]}, {"A": ["3"]}]
    assert auto_route_fields(fields, 2) == ["A"]
    assert auto_route_fields(fields, 1) == ["A", "B"]

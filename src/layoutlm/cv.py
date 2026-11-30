"""小模型的 5 折交叉验证预测（docs/algorithm.md 2.4 节，里程碑 M2）。

目的：得到小模型在“没见过的票据”上的预测（out-of-fold，OOF），作为路由网络的训练数据。

1. 只用 train 划分（不含验证集），按 sample_id 排序，用种子 42 打乱，均分为 5 折，折号写进 folds.json。
2. 第 k 折：用其余 4 折训练，固定训练 E* 轮（从 M1 完整模型的 best_epoch.json 读取），不看验证集；
   学习率曲线与完整训练一致（按 layoutlm.epochs 计算，见 train.build_scheduler）。然后在第 k 折上推理。
3. 缓存写到 M1 完整模型同一个 run_tag 下的 oof_train/，每个 npz 带 fold 字段。

断点续跑：每折推理完成后立即写进 oof_train.partial/，并在 progress/fold_<k>.json 记录这一折已完成；
重新启动时自动跳过已完成的折；5 折全部完成后才改名为 oof_train/。最终目录已存在时报错，不覆盖。
某一折写到一半中断时，它没有完成标记，重跑时这一折的 npz 会被重新写一遍。

折的调度（run_folds / finalize_folds）只用纯 Python，训练和写盘由调用方传入，方便在 CI 里用假函数测试。

用法：
    python -m src.layoutlm.cv --config configs/cv_sroie.yaml
    试跑（指向 M1 的试跑目录，避免写进正式 run_tag）：
    python -m src.layoutlm.cv --config configs/cv_sroie.yaml data.limit=20 cv.epochs=1 layoutlm.epochs=1 \
        cv.full_run_dir=outputs/20261117_233841_lm_sroie_smoke
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.common import REPO_ROOT, git_commit
from src.data.schema import Sample

PROGRESS_DIR = "progress"
# 允许 CV 配置与完整模型配置不同的 layoutlm 配置项（其余必须一致，保证 CV 模型与完整模型训练方式相同）
ALLOWED_LAYOUTLM_DIFF = {"ckpt"}


# ---------------------------------------------------------------- 折的划分

def make_folds(sample_ids: Sequence[str], n_folds: int, seed: int = 42) -> Dict[str, int]:
    """按 id 排序后用固定种子打乱，切成 n_folds 段连续的块（前 len % n_folds 折各多一张）。

    返回 {sample_id: 折号}，折号从 0 开始。结果只取决于 id 集合、折数和种子，与输入顺序无关。
    """
    ids = sorted(set(sample_ids))
    if len(ids) != len(sample_ids):
        raise ValueError("sample_id 有重复")
    if not 1 < n_folds <= len(ids):
        raise ValueError(f"折数 {n_folds} 不合法（共 {len(ids)} 张票据）")
    random.Random(seed).shuffle(ids)
    base, extra = divmod(len(ids), n_folds)
    folds: Dict[str, int] = {}
    start = 0
    for k in range(n_folds):
        size = base + (1 if k < extra else 0)
        for sid in ids[start:start + size]:
            folds[sid] = k
        start += size
    return folds


def fold_progress_path(partial_dir: Path, k: int) -> Path:
    return partial_dir / PROGRESS_DIR / f"fold_{k}.json"


def fold_preds_path(partial_dir: Path, k: int) -> Path:
    return partial_dir / PROGRESS_DIR / f"preds_fold_{k}.jsonl"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 折的调度（纯 Python）

def run_folds(
    samples: List[Sample], folds: Dict[str, int], n_folds: int, partial_dir: Path,
    train_predict: Callable[[int, List[Sample], List[Sample]], Tuple[Any, Dict[str, Any]]],
    write_fold: Callable[[Path, int, List[Sample], Any], None],
    log: Callable[[str], None] = print,
) -> Dict[str, List[int]]:
    """依次运行每一折，跳过已完成的折。

    train_predict(k, 训练票据, 本折票据) -> (预测结果, 要写进完成标记的信息)
    write_fold(partial_dir, k, 本折票据, 预测结果)：把这一折的 npz 和 preds 写进 partial_dir。
    每折写完后写完成标记 progress/fold_<k>.json。返回 {"skipped": [...], "ran": [...]}。
    """
    ids = {s.id for s in samples}
    if set(folds) != ids:
        raise ValueError("折的划分与票据集合不一致")
    partial_dir.mkdir(parents=True, exist_ok=True)
    folds_file = partial_dir / "folds.json"
    if folds_file.exists():
        old = json.loads(folds_file.read_text(encoding="utf-8"))
        if old != folds:
            raise ValueError(f"{folds_file} 中的折划分与本次不一致，不能续跑；请检查配置或换一个缓存目录")
    else:
        _write_json(folds_file, folds)

    members = {k: sorted((s for s in samples if folds[s.id] == k), key=lambda s: s.id) for k in range(n_folds)}
    skipped: List[int] = []
    for k in range(n_folds):
        marker = fold_progress_path(partial_dir, k)
        if marker.exists():
            done = json.loads(marker.read_text(encoding="utf-8"))
            if done.get("sample_ids") != [s.id for s in members[k]]:
                raise ValueError(f"第 {k} 折的完成标记与本次的票据不一致：{marker}")
            skipped.append(k)
    if skipped:
        log(f"检测到已完成的折，跳过：{skipped}")

    ran: List[int] = []
    for k in range(n_folds):
        if k in skipped:
            continue
        test = members[k]
        train = sorted((s for s in samples if folds[s.id] != k), key=lambda s: s.id)
        log(f"===== 第 {k} 折：训练 {len(train)} 张，推理 {len(test)} 张 =====")
        payload, info = train_predict(k, train, test)
        write_fold(partial_dir, k, test, payload)
        _write_json(fold_progress_path(partial_dir, k), {
            "fold": k, "num_samples": len(test), "sample_ids": [s.id for s in test],
            "finished": datetime.now().strftime("%Y%m%d_%H%M%S"), **info,
        })
        log(f"第 {k} 折完成，已写入 {partial_dir}")
        ran.append(k)
    return {"skipped": skipped, "ran": ran}


def finalize_folds(
    partial_dir: Path, final_dir: Path, folds: Dict[str, int], n_folds: int, meta: Dict[str, Any],
) -> Dict[str, Any]:
    """所有折完成后：合并各折的 preds、写 meta.json，检查每张票据都有 npz，再改名为最终目录。"""
    if final_dir.exists():
        raise FileExistsError(f"最终缓存目录已存在，不覆盖：{final_dir}")
    markers = []
    for k in range(n_folds):
        marker = fold_progress_path(partial_dir, k)
        if not marker.exists():
            raise RuntimeError(f"第 {k} 折尚未完成，不能收尾")
        markers.append(json.loads(marker.read_text(encoding="utf-8")))
    records: List[dict] = []
    for k in range(n_folds):
        with open(fold_preds_path(partial_dir, k), encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    rec_ids = [r["id"] for r in records]
    if sorted(rec_ids) != sorted(folds) or len(set(rec_ids)) != len(rec_ids):
        raise RuntimeError("各折预测合并后与全部训练票据不一致（有缺失或重复）")
    missing = [sid for sid in folds if not (partial_dir / f"{sid}.npz").exists()]
    if missing:
        raise RuntimeError(f"有 {len(missing)} 张票据缺少 npz，例如 {missing[:3]}")
    records.sort(key=lambda r: r["id"])
    with open(partial_dir / "preds.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = dict(meta)
    meta["folds"] = [{k: v for k, v in m.items() if k != "sample_ids"} for m in markers]
    meta["cv_run_dirs"] = sorted({m["run_dir"] for m in markers if "run_dir" in m})
    meta["git_commits"] = sorted({m["git_commit"] for m in markers if "git_commit" in m})
    _write_json(partial_dir / "meta.json", meta)
    partial_dir.rename(final_dir)
    return meta


# ---------------------------------------------------------------- 读取 M1 完整模型

def load_full_run(cfg: Dict[str, Any]) -> Tuple[Path, str, int]:
    """读取 cv.full_run_dir 指定的完整模型运行目录，返回 (目录, run_tag, E*)。

    同时检查本次配置的 layoutlm 段和数据集与完整模型一致（ckpt 除外），保证 CV 模型与完整模型训练方式相同。
    """
    cv = cfg.get("cv") or {}
    if not cv.get("full_run_dir"):
        raise ValueError("请用 cv.full_run_dir 指定 M1 完整模型的训练运行目录")
    run_dir = Path(cv["full_run_dir"])
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir
    best = json.loads((run_dir / "best_epoch.json").read_text(encoding="utf-8"))
    full_cfg = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))["config"]
    if full_cfg["data"]["dataset"] != cfg["data"]["dataset"]:
        raise ValueError(f"数据集不一致：完整模型 {full_cfg['data']['dataset']}，本次 {cfg['data']['dataset']}")
    a, b = full_cfg["layoutlm"], cfg["layoutlm"]
    diff = sorted(k for k in set(a) | set(b) if k not in ALLOWED_LAYOUTLM_DIFF and a.get(k) != b.get(k))
    if diff:
        raise ValueError("本次 layoutlm 配置与完整模型不一致：" +
                         ", ".join(f"{k}: {a.get(k)!r} → {b.get(k)!r}" for k in diff))
    if full_cfg.get("seed") != cfg.get("seed"):
        raise ValueError("随机种子与完整模型不一致")
    return run_dir, run_dir.name, int(best["best_epoch"])


# ---------------------------------------------------------------- 入口

def main(argv: Optional[list] = None) -> None:
    import gc

    import torch

    from src.common import get_device, load_config, make_run_dir, parse_cli, set_seed

    from .dataset import load_label_list, load_split
    from .infer import cache_dir_for, decode_prediction, predict_samples, write_cache
    from .train import train_model

    cfg_path, overrides = parse_cli(argv)
    cfg = load_config(cfg_path, overrides)
    set_seed(cfg["seed"])
    dataset = cfg["data"]["dataset"]
    limit = cfg["data"].get("limit")
    cv = cfg.get("cv") or {}
    full_run_dir, run_tag, best_epoch = load_full_run(cfg)
    epochs = int(cv["epochs"]) if cv.get("epochs") is not None else best_epoch
    if limit and not run_tag.endswith("_smoke"):
        raise ValueError("设置了 data.limit（试跑）时，cv.full_run_dir 必须指向 M1 的试跑目录（*_smoke），"
                         "以免把试跑结果写进正式 run_tag 的 oof_train/")
    n_folds = int(cfg["router"]["cv_folds"])
    final_dir = cache_dir_for(cfg, run_tag, "oof_train")
    partial_dir = final_dir.with_name("oof_train.partial")
    if final_dir.exists():
        raise FileExistsError(f"oof_train 缓存已存在，不覆盖：{final_dir}")

    run_dir = make_run_dir(cfg, f"lm_cv_{dataset}" + ("_smoke" if limit else ""))
    log_file = open(run_dir / "cv.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    device = get_device(cfg["device"])
    _, _, id2label = load_label_list(cfg)
    single_value = cfg["layoutlm"].get("single_value_fields") or []
    samples = load_split(cfg, "train")
    folds = make_folds([s.id for s in samples], n_folds, cfg["seed"])
    _write_json(run_dir / "folds.json", folds)
    rel_run_dir = str(run_dir.relative_to(REPO_ROOT)).replace("\\", "/")
    log(f"运行目录 {run_dir}；完整模型 {full_run_dir}（E*={best_epoch}），本次每折训练 {epochs} 轮；"
        f"{n_folds} 折，共 {len(samples)} 张；缓存 {partial_dir}")

    def train_predict(k: int, train: List[Sample], test: List[Sample]):
        fold_dir = run_dir / f"fold{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        set_seed(cfg["seed"])
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        result = train_model(cfg, train, None, fold_dir, fixed_epochs=epochs,
                             log=lambda m: log(f"[第 {k} 折] {m}"),
                             save_ckpt=bool(cv.get("save_fold_models")), return_model=True)
        outs = predict_samples(result.model, result.processor, test, cfg, device,
                               log=lambda m: log(f"[第 {k} 折] {m}"))
        records = []
        for s, o in zip(test, outs):
            r = decode_prediction(s, o.logits, id2label, single_value)
            r["fold"] = k
            records.append(r)
        peak_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None
        # 每折结束后释放模型（优化器在 train_model 内已释放），清空显存缓存
        result.model = None
        result.processor = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        log(f"[第 {k} 折] 显存峰值 {peak_gb} GB；最后一轮学习率 {result.history[-1]['lr']:.3e}")
        info = {"run_dir": rel_run_dir, "git_commit": git_commit(), "epochs": epochs,
                "peak_mem_gb": peak_gb, "final_lr": result.history[-1]["lr"],
                "final_train_loss": result.history[-1]["train_loss"]}
        return (outs, records), info

    def write_fold(pdir: Path, k: int, test: List[Sample], payload) -> None:
        outs, records = payload
        for s, o in zip(test, outs):
            write_cache(pdir, s.id, o, fold=k)
        path = fold_preds_path(pdir, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    status = run_folds(samples, folds, n_folds, partial_dir, train_predict, write_fold, log=log)
    labels, _, _ = load_label_list(cfg)
    meta = {
        "dataset": dataset, "split": "train", "cache_split": "oof_train", "run_tag": run_tag,
        "full_run_dir": str(full_run_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        "best_epoch_full": best_epoch, "epochs_per_fold": epochs, "n_folds": n_folds, "seed": cfg["seed"],
        "labels": labels, "hidden_dtype": "float16", "logits_dtype": "float32",
        "num_samples": len(samples), "limit": limit, "single_value_fields": single_value,
        "note": "小模型 5 折交叉验证预测（out-of-fold），用于训练路由网络。",
    }
    meta = finalize_folds(partial_dir, final_dir, folds, n_folds, meta)
    log(f"本次运行的折 {status['ran']}，跳过 {status['skipped']}；缓存已写入 {final_dir}")
    log(f"涉及的 cv 运行目录：{meta['cv_run_dirs']}")
    log_file.close()


if __name__ == "__main__":
    main(sys.argv[1:])

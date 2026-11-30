# M3：路由单元、错误类型、改对/改错指标

日期：2026-11-30。规格见 `docs/algorithm.md` 1.1、1.3、8.1、8.2 节（本次同步更新了 1.1 节的 FieldUnit 定义和 8.2 节的多值字段判定规则）。
**测试集只构造了单元，没有统计任何与真实值有关的数字。**

## 1. 代码版本与产物

- 代码提交：单元构造 **`47e0442`**；错误类型的拆分/合并规则修改为 **`55a3c39`**。
  单元文件在 `47e0442` 之后生成，错误类型报告在 `55a3c39` 之后重新生成，记录的提交号都与代码一致。
  规则修改只影响错误类型报告，不影响单元文件。
- 单元文件：`outputs/cache/units/<dataset>/<小模型 run_tag>/{oof_train,validation,test}.jsonl` + `meta.json`
  - SROIE：`outputs/cache/units/sroie/20261117_234201_lm_sroie/`
  - CORD：`outputs/cache/units/cord/20261117_235032_lm_cord/`
- 错误类型报告：`outputs/20261130_220259_error_types_sroie/`、`outputs/20261130_220300_error_types_cord/`
  （规则修改前的旧报告 `outputs/20261130_215750_error_types_*` 保留，不再使用）
  （`report.json`，以及每个出错单元的 `unit_error_types_{oof_train,validation}.jsonl`，含 error_type 和 error_types_all）。
- FieldUnit 新增 `pred_spans`（选中的各预测片段的词下标，分开存）；`span_idxs` 为其并集。
- 大模型结果尚未合并（`vlm_values` / `vlm_correct` 为 None）。M5 之后用 `join_vlm` 合并到新的 tag
  `<小模型 tag>__<大模型版本>__<prompt_version>`，不改动本次的单元文件；合并时检查来源：
  `oof_train` 只收 `cv` / `zeroshot`，`validation` / `test` 只收 `full` / `zeroshot`。

路由字段（`fields_to_route: auto`，训练集中至少出现在 50 张票据里，写在 `meta.json`）：
- SROIE（4 种）：ADDRESS、COMPANY、DATE、TOTAL
- CORD（17 种）：MENU.CNT、MENU.NM、MENU.PRICE、MENU.SUB.CNT、MENU.SUB.NM、MENU.SUB.PRICE、MENU.UNITPRICE、
  SUB_TOTAL.DISCOUNT_PRICE、SUB_TOTAL.ETC、SUB_TOTAL.SERVICE_PRICE、SUB_TOTAL.SUBTOTAL_PRICE、SUB_TOTAL.TAX_PRICE、
  TOTAL.CASHPRICE、TOTAL.CHANGEPRICE、TOTAL.CREDITCARDPRICE、TOTAL.MENUQTY_CNT、TOTAL.TOTAL_PRICE
- 不在列表中的字段直接用小模型结果，照常参与 F1 评估（`merge_final_fields`）。

## 2. 验收

### a. 单元数

| 数据集 | 划分 | 票据数 | 每张单元数 | 单元总数 |
|---|---|---|---|---|
| SROIE | oof_train | 563 | 4 | 2252 |
| SROIE | validation | 63 | 4 | 252 |
| SROIE | test | 347 | 4 | 1388 |
| CORD | oof_train | 800 | 17 | 13600 |
| CORD | validation | 100 | 17 | 1700 |
| CORD | test | 100 | 17 | 1700 |

每张票据的单元数都恰好是 4 / 17（报告中的 `units_per_sample` 只有一个取值）。

### b. 与 M2 的一致性

| 数据集 | 划分 | 由单元算出的小模型出错数 | M2 summary 中的数字 | 结论 |
|---|---|---|---|---|
| SROIE | oof_train | 201 | 201 | 一致 |
| SROIE | validation | 17 | 17 | 一致 |
| CORD（17 种路由字段） | oof_train | 478 | 478 | 一致 |
| CORD（17 种路由字段） | validation | 37 | 37 | 一致 |

### c. 错误类型分布

两种统计：**主类型**（每个出错单元只计一次，取优先级最高的一类，占比之和为 1）；
**出现过的类型**（一个单元可同时计入多类，只对多值字段有区别）。

**SROIE**（全部是单值字段，两种统计相同）

| 类型 | oof_train（201） | validation（17） |
|---|---|---|
| missing（漏抽） | 17（8.5%） | 1（5.9%） |
| spurious（多抽） | 2（1.0%） | 0 |
| wrong_entity（误抽） | 21（10.4%） | 1（5.9%） |
| boundary（边界错误） | 52（25.9%） | 3（17.6%） |
| char（值内字符错误） | **104（51.7%）** | 12（70.6%） |
| unlabeled（无词级标签） | 5（2.5%） | 0 |

oof_train 各字段的主类型：ADDRESS 主要是 char（85）和 boundary（23）；COMPANY 主要是 boundary（27）和 char（17）；
TOTAL 主要是 wrong_entity（14）和 missing（8）；DATE 是 missing（4）、unlabeled（4）、char（1）。

**char 与 M2 的“OCR 上限 116”的对应关系**（oof_train）：

| 116 个 OCR 上限单元（用真实词级标签解码也对不上） | 个数 |
|---|---|
| char（小模型片段与真实片段完全相同，错在 OCR 文本） | 104 |
| boundary（小模型片段本身也选错了，按优先级归入 boundary） | 6 |
| unlabeled（词级标签缺失，真实片段解码为空） | 5 |
| wrong_entity | 1 |
| 小模型碰巧正确 | 0 |

char 的 104 个**全部**属于这 116 个上限单元，差额 12 个完全由上表解释：
上限单元中小模型片段也选错的，按优先级归入了 boundary / wrong_entity；标签缺失的归入 unlabeled。验证集同理：13 个上限单元 = char 12 + missing 1。

结论：SROIE 一半以上的小模型错误（char）在小模型的能力范围之外，只有看图的大模型可能修正；这正是路由的价值所在，
也说明“小模型错”不等于“值得送大模型”（大模型同样可能读不对这些字符），需要用修正收益作为训练目标。

**CORD**（17 种路由字段）

| 类型 | oof_train 主类型（478） | oof_train 出现过 | validation 主类型（37） | validation 出现过 |
|---|---|---|---|---|
| missing | 175（36.6%） | 175 | 14（37.8%） | 14 |
| spurious | 232（48.5%） | 232 | 14（37.8%） | 14 |
| wrong_entity | 13（2.7%） | 14 | 4（10.8%） | 4 |
| boundary | 58（12.1%） | **68** | 5（13.5%） | 5 |
| char | 0 | 0 | 0 | 0 |
| unlabeled | 0 | 0 | 0 | 0 |

- CORD 的真实值就是标注词的原文（OCR 上限只有 1 个单元），所以没有 char 类。
- missing / spurious 再细分（oof_train）：missing 175 = 整字段漏抽 127 + 多值中少了片段 48；
  spurious 232 = 整字段多抽 109 + 多值中多了片段 123。整字段漏抽/多抽（共 236 个）按字段组：
  TOTAL.* 77（漏 39、多 38）、SUB_TOTAL.* 72（漏 46、多 26）、MENU.* 87（漏 42、多 45）。
  前两组都是“有的票据有、有的票据没有”的字段，小模型判断“该字段是否存在”时容易出错。
- boundary 的“出现过”（68）多于主类型（58）：多值单元里常常同时有边界错误和更高优先级的漏抽/多抽。
- **拆分与合并记为 boundary**（algorithm.md 8.2 节第 3 条）：未配上的预测片段若词全部落在某个已配对的真实片段里（拆分），
  或未配上的真实片段的词全部落在某个已配对的预测片段里（合并），记为 boundary，不再记为 spurious / missing。
  与修改前相比，主类型的变化：
  - oof_train：spurious → boundary 18 个，missing → boundary 3 个，wrong_entity → missing 1 个；
  - validation：spurious → boundary 5 个；SROIE 没有变化（全是单值字段）。
  - wrong_entity → missing 的 1 个：该单元中原来与某个未配上的真实片段配成 wrong_entity 的预测片段其实是拆分出来的，
    改记 boundary 后那个真实片段就剩下来，记为 missing。
  - “出现过的类型”中的 boundary 数没有变化（68 / 5）：发生拆分或合并时，已配对的那一对词集合本来就不同，原来就已记过 boundary。
  - 修改前用“与已配对片段有重叠”粗估的拆分单元是 20 个，实际主类型改变的是 18 个：其余单元要么多出的片段并非全部落在
    已配对的真实片段里，要么还有别的真正多出的片段，主类型仍是 spurious。

### d. routing_outcomes 单元测试

`tests/test_metrics.py` 用手工构造的单元覆盖：改对（错→对）、改错（对→错）、不变（错→仍错、对→仍对）、
不送任何单元；以及输入不一致时报错（未送去的单元最终值被改、送去了不存在的单元）。

## 3. 其他

- `pytest`：67 个测试全部通过。
- `routing_outcomes` 返回：调用比例、送去的单元数、改对数、改错数、净收益、改对率、改错率（分母为送去的单元数）。
  解析失败率在 M4 的大模型复核模块中统计。

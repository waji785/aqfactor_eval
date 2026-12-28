<div align="center">

# aqfactor-eval

**因子评估与诊断工具包**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)]()
[![Tests](https://img.shields.io/badge/tests-66%20passed-brightgreen)]()
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/data-synthetic%20only-lightgrey)]()

</div>

---

## 项目简介

`aqfactor-eval` 是一个轻量、只依赖 `numpy + pandas` 的单因子评估与代码级诊断工具包。它关注的不是“把 IC 算出来”这么简单，而是一个因子在进入模型或组合前必须回答的问题：

```text
因子代码 / 面板
      ↓
前瞻收益 + 横截面 Rank IC
      ↓
Newey-West 推断 / 多重检验 / 分半 OOS
      ↓
分组单调性 / 自相关 / 冗余 / 中性化 / 成本
      ↓
代码级诊断：脏数据? 未来函数? 行顺序依赖? 市值时点?
      ↓
PASS / WARN / BLOCKER + HTML / JSON / CSV 报告
```

它**不是**：

- ❌ 行情下载器 / 数据缓存 / 数据供应商 SDK
- ❌ 因子库 / 策略库 / 模型权重 / 实盘参数
- ❌ 完整组合回测引擎（组合评估见 `aqbt-eval`）
- ❌ 投资建议或收益承诺

Demo 与测试全部使用**合成数据**，不包含任何真实行情、私有因子或 Token。

---

## 为什么需要它

一个因子最常见的失败方式不是“代码跑不起来”，而是：

- IC 看起来很高，但代码用了未来价格；
- 因子依赖输入行顺序，换一种读取顺序结果就变了；
- 日频因子没问题，做成 bar 级后却用了当天尚未完全公布的市值；
- IC 显著只是因为全样本里测了 1000 个因子，多重检验后只是噪声；
- 20 日 forward return 高度重叠，普通 t 值把显著性放大了；
- 因子只是小市值 / 行业暴露，中性化后 IC 归零；
- 覆盖率只有 40%，但在有效样本里“看起来很强”；
- 只在不可交易样本上有效，或者成本后没有收益；
- 只有全样本平均 IC 好看，前半段有效、后半段失效。

`aqfactor-eval` 把这些问题拆成可复用的统计检验和代码诊断，并给出明确的状态与报告。

---

## 核心能力

| 模块 | 能力 |
| :-- | :-- |
| Panel 契约 | `normalize_panel` 统一代码/日期/时间别名，严格检查主键重复；`add_forward_returns` 按股票因果生成 `fwd_h` |
| Rank IC | 向量化逐日横截面 Spearman IC，保留两阶段有效性守卫与慢速参考实现 |
| 统计推断 | IC / ICIR / 正比例 / 逐年一致性；Newey-West 均值与斜率 t；正态双侧 p |
| 多重检验 | `sqrt(2 ln N)` 阈值与 `n_tests` 家族规模显式记录 |
| 分组分析 | 等频分位组合收益、单调性、top-minus-bottom spread；避免重复值丢组 |
| 稳定性 | 分半样本外 IC / t / 对称度 / 结论；因子 rank autocorrelation；多 horizon 衰减 |
| 冗余 | 与参照因子集合的最大绝对 Spearman 相关；参照列覆盖不足时 fail loud |
| 中性化 | 行业 + log 市值横截面 OLS 残差；原始 vs 中性化 IC、retention 与 verdict |
| 成本门 | `net = gross - turnover × roundtrip_bp / 10000` 与通过判断 |
| 代码诊断 | 覆盖率、极值、静态源码扫描、行顺序不变性、未来截断、bar 级市值时点、可交易性代理 |
| 可视化诊断 | 零依赖内联 SVG：IC 时序/累计 IC、IC 分布、分位收益、衰减曲线、中性化对比、分半 OOS、abs(IC) vs abs(t_NW) 散点、Gate 矩阵 |
| 报告 | 合成 Demo、CSV / JSON / 独立 HTML 报告（内嵌 SVG）、`charts/*.svg`、CLI |
| 可复现 | `TestSpec` 固定评估参数；所有阈值命名并集中配置 |

---

## 架构

```mermaid
flowchart TB
    subgraph DATA["输入（由使用者提供）"]
        A1["long-format panel<br/>stock_code, trade_date[, time]"]
        A2["因子列 / 因子函数"]
    end

    subgraph CORE["aqfactor-eval 核心"]
        B1["panel.py<br/>规范化 + forward return"]
        B2["metrics.py<br/>rank IC / quantile / autocorr / redundancy"]
        B3["stats.py<br/>Newey-West / p-value / MT threshold"]
        B4["evaluation.py<br/>IC + 分半 + 中性化 + 成本 -> ledger row"]
        B5["diagnostics.py<br/>order / future / static / cap / tradability"]
        B6["viz.py<br/>zero-dependency inline SVG"]
        B7["report.py<br/>HTML / JSON / CSV"]
        B8["synthetic.py + demo.py<br/>纯合成数据演示"]
    end

    DATA --> B1 --> B2 --> B4 --> B7
    B3 --> B4
    DATA --> B5 --> B6 --> B7
    B4 --> B6
    B8 --> B4
    B8 --> B5
```

---

## 安装

```bash
git clone <repo-url>
cd aqfactor-eval
python -m pip install -e ".[dev]"
```

或直接从源码运行：

```bash
PYTHONPATH=src python -m aqfactor_eval --version
```

依赖：

- Python >= 3.10
- `numpy >= 1.24`
- `pandas >= 2.0`

不需要 NumPy 之外的数值库（不需要 SciPy / statsmodels / Polars / DuckDB），也不需要 `matplotlib` / `plotly` 等绘图库。

---

## 快速开始

### 1. 命令行 Demo（合成数据）

```bash
aqfe demo --out-dir demo_output
```

输出：

```text
demo_output/
  demo_report.html           # 合并报告：评估 + 诊断 + 内嵌 SVG 图表
  diagnostics_report.html    # 诊断报告（含 Gate 矩阵）
  factor_evaluation.csv      # 因子评估结果
  diagnostics_summary.csv    # 诊断汇总
  diagnostics_details.json   # 每个检查的指标与消息
  demo_payload.json          # 完整结果（含图表路径）
  charts/
    ic_vs_t_scatter.svg      # |IC| vs |t_NW| 与多重检验阈值线
    gate_matrix.svg          # 因子诊断 Gate 矩阵
    synthetic_alpha_*.svg    # 单因子详情：IC/累计 IC、分布、分位、衰减、中性化、分半 OOS
```

Demo 会展示：

- `synthetic_alpha`：有真实合成信号的因子 → 统计显著且诊断 PASS；
- `momentum_20`：内部排序的动量因子；
- `noise`：无信号因子 → 不显著；
- `lookahead_5d`：故意使用未来价格 → IC 很高但 **future truncation BLOCKER**；
- `row_order_dependent`：未分组 `shift(1)` → **order invariance BLOCKER**；
- `low_coverage`：约 40% 覆盖率 → **coverage WARN**。

### 2. Python API

```python
from aqfactor_eval import (
    TestSpec,
    add_forward_returns,
    evaluate_factor,
    make_synthetic_panel,
)

panel = make_synthetic_panel(n_stocks=260, n_days=160, seed=2026)
panel = add_forward_returns(panel, horizons=[5, 20], primary_horizon=20)

ev = evaluate_factor(
    panel,
    "synth_signal",
    spec=TestSpec(factor="synth_signal", fwd=20, n_tests=6),
)
row = ev.ledger_row()
print(row["ic"], row["t_nw"], row["pass_ic"], row["coverage"])
```

### 3. 代码级诊断

```python
import pandas as pd
from aqfactor_eval import FactorSpec, run_diagnostics

def my_factor(df: pd.DataFrame) -> pd.Series:
    # 因子必须对输入行顺序不敏感；时间序列操作请先按 key 排序再映射回原索引。
    d = df.sort_values(["stock_code", "trade_date"], kind="mergesort")
    out = d.groupby("stock_code", sort=False)["close"].pct_change(20)
    return out.reindex(df.index)

spec = FactorSpec(
    name="momentum_20",
    fn=my_factor,
    level="day",
    required_columns=("stock_code", "trade_date", "close"),
)
report = run_diagnostics(panel, [spec])
print(report.summary[["factor_id", "status", "coverage", "order", "future"]])
report.write("diagnostics_output")
```

### 4. 评估已有因子列 / CSV / Parquet

```bash
aqfe evaluate \
  --input panel.csv \
  --factor my_factor \
  --fwd 20 \
  --min-n 100 \
  --n-tests 100 \
  --ref-cols existing_factor_a,existing_factor_b \
  --neutralize \
  --json eval.json
```

如果输入只有 `close` 而没有 `fwd_ret`，CLI 会用 `close` 构造对应 horizon 的前瞻收益。

### 5. 中性化

```python
from aqfactor_eval import neutralize_factor, neutralized_ic

resid = neutralize_factor(panel, "my_factor")
summary = neutralized_ic(panel, "my_factor", fwd_col="fwd_ret", n_tests=100)
```

### 6. 可视化诊断（零依赖 SVG）

`aqfe demo` 会自动生成自包含 SVG 图表并内嵌到 HTML 报告。也可以直接调用图表 API：

```python
from aqfactor_eval import ic_series_svg, gate_matrix_svg, single_factor_charts, write_svg

# 单因子详情图表（返回 title -> SVG 字符串）
charts = single_factor_charts(
    ics,
    dates=dates,
    quantile=ev.quantile,
    decay=decay_table,
    neutralization=ev.neutralization,
    half_sample=ev.split_half,
    title_prefix="my_factor",
)
write_svg("charts/my_factor_ic.svg", charts["my_factor: IC and cumulative IC"])

# 多因子总览
write_svg("charts/ic_vs_t.svg", ic_vs_t_scatter_svg(eval_df, threshold=mt_threshold))
write_svg("charts/gates.svg", gate_matrix_svg(diag.summary))
```

设计原则：

- 纯 Python 生成 **inline SVG**，不依赖 `matplotlib` / `plotly` / 浏览器 / 字体文件；
- 无 JavaScript、无外部 URL，离线 HTML 可直接分享；
- 图表标签使用英文，避免 Linux/CI 中文字体缺失；
- 只展示方法论与诊断信息，不内置真实账本或私有研究看板。

单因子详情包含：

| 图表 | 作用 |
| :-- | :-- |
| IC 时序 + 累计 IC | 看信号是否长期存在，还是集中在一小段 |
| IC 分布直方图 | 看均值是否被少数极端日主导 |
| 分位收益柱状图 | 看多空单调性与 top-minus-bottom |
| IC 衰减曲线 | 看因子在不同 horizon 的衰减速度 |
| 原始 vs 中性化 IC | 看是否只是市值/行业暴露 |
| 分半 OOS IC | 看前后半段是否稳定、是否反号 |

多因子总览包含：

| 图表 | 作用 |
| :-- | :-- |
| `abs(IC) vs abs(t_NW)` 散点 | 同时看效应量与显著性，标出多重检验阈值线，按诊断状态着色 |
| Diagnostics Gate 矩阵 | 一眼看出每个因子在 Order / Future / Static / CapTiming / Coverage / Overall 上的 PASS / WARN / BLOCKER |

---

## 评估方法论要点

完整公式与边界见 [docs/methodology.md](docs/methodology.md)。

| 主题 | 本库口径 |
| :-- | :-- |
| 前瞻收益 | 按股票分组 `close[t+h] / close[t] - 1`；最后 h 行为 NaN |
| Rank IC | 逐日横截面 Spearman；去除 NaN 后 `>= min_n`，去除 ±inf 后 `>= min_finite` |
| IC 汇总 | 日均 IC、ICIR、正比例、逐年一致性、recent IC |
| Newey-West | Bartlett 权重；均值/斜率；重叠 forward return 使用 `lag >= fwd` |
| 多重检验 | `sqrt(2 ln N)`；`N` 为研究批次真正测试的假设数；非正式 FDR |
| 分组单调性 | 日内 rank 等频分组、日间等权平均 |
| 分半样本外 | 前后半 IC 同号且对称度 >= 0.25 为 stable；反号为 sign_flip |
| 自相关 | 相邻交易日横截面 rank 的 Spearman 相关均值 |
| 冗余 | 与参照因子的最大绝对 Spearman；参照列覆盖不足 50% 直接报错 |
| 中性化 | 每个交易日独立 OLS 对 log 市值 + 行业哑变量回归取残差 |
| 成本 | 往返 bp；`net = gross - turnover * roundtrip_bp / 10000` |

---

## 代码诊断检查

| 检查 | PASS / WARN / BLOCKER | 能发现什么 |
| :-- | :-- | :-- |
| `panel_integrity` | key 重复/空值为 BLOCKER | 主键异常 |
| `coverage` | 覆盖率 < 0.5 为 WARN；全空为 BLOCKER | 因子稀疏/不可用 |
| `extremes` | 尾部 > 100× p99 尺度为 WARN | 极端值 |
| `static_source_scan` | 命中危险模式为 WARN | 负 shift、`fwd_ret`、`center=True`、`bfill` 等 |
| `order_invariance` | 打乱行顺序后变化为 BLOCKER | 未分组 shift / 依物理行号计算 |
| `future_truncation` | 截断未来数据后 cutoff 值变化为 BLOCKER | 全样本 rank/zscore、未来数据、前视 |
| `cap_timing` | bar 级因子使用当日市值为 BLOCKER | 盘中市值/股本时点错误 |
| `tradability` | 可交易比例 < 0.8 为 WARN | 停牌/零量/ST/涨跌停代理 |

> 静态扫描是启发式告警；动态未来截断才是泄漏与否的主要依据。诊断也不能替代代码审查和经济逻辑检查。

---

## CLI 命令

```text
aqfe demo --out-dir demo_output [--stocks 260 --days 240]
aqfe evaluate --input <csv/parquet> --factor <col> [--fwd 20]
             [--fwd-col <col>] [--price-col close] [--min-n 100]
             [--n-tests 1] [--ref-cols a,b] [--neutralize]
             [--json eval.json] [--charts-dir charts] [--report-html report.html]
             [--print-json]
aqfe --version
```

---

## 项目结构

```text
aqfactor_eval/
├── .github/workflows/ci.yml
├── docs/methodology.md
├── examples/quickstart.py
├── src/aqfactor_eval/
│   ├── config.py          # 命名常量与多重检验阈值
│   ├── spec.py            # TestSpec / FactorEvaluation
│   ├── panel.py           # 面板规范化 / forward return
│   ├── stats.py           # Newey-West / Spearman / p-value
│   ├── metrics.py         # IC / quantile / autocorr / redundancy / split-half
│   ├── neutralization.py  # 行业 + 市值中性化
│   ├── evaluation.py      # 评估流水线 / 成本门
│   ├── diagnostics.py     # 代码级诊断
│   ├── viz.py             # 零依赖 inline SVG 图表
│   ├── report.py          # HTML / JSON 报告（内嵌 SVG）
│   ├── synthetic.py       # 合成面板与合成因子
│   ├── demo.py            # 合成 demo
│   ├── cli.py             # aqfe CLI
│   └── __main__.py
├── tests/
├── LICENSE
├── Makefile
├── pyproject.toml
└── README.md
```

---

## 测试与 CI

```bash
make test
# 等价于：
PYTHONPATH=src python -m unittest discover -s tests -v
```

测试覆盖：

- panel 别名/排序/重复键与 forward return 正确性；
- Newey-West 与手工公式、OLS 斜率对齐；
- Rank IC 向量化实现与慢速参考实现逐元素一致（含 NaN / ±inf / 两阶段守卫）；
- 分组单调性、重复值分组、自相关、冗余 fail loud、分半样本外；
- 行业+市值中性化与 size exposure 识别；
- 诊断：未来截断、全局 rank 泄漏、行顺序依赖、bar 级未来截断、市值时点、覆盖率、极值、可交易性、错误处理、报告输出；
- 可视化：SVG XML 合法性、无 `<script>` / 外部 URL、确定性输出、HTML/文本转义、空数据占位、所有图表函数；
- CLI demo 与 evaluate 命令（含 `--charts-dir` / `--report-html`）；
- 源码独立性检查（无私有路径、无供应商依赖、无 Token、无绘图库依赖）。

CI 在 Python 3.10 / 3.12 上运行测试与合成 Demo，并上传报告 artifact。

---

## 边界与取舍

- **只做单因子评估与代码诊断**：组合构建、交易执行、容量模型属于其他层；
- **不提供真实数据**：所有演示均为合成数据；使用者需要自行提供 long-format 面板；
- **不保证发现所有未来函数**：动态截断只检查选定日期/时点，静态扫描是启发式；
- **统计显著 ≠ 经济有效**：仍需交易成本、容量、换手、组合约束和独立样本外验证；
- **中性化是线性暴露控制**：不能证明因果关系，也不能替代风险模型；
- **成本门是简化模型**：不含冲击成本、融券约束与容量；
- **Bar 级检查聚焦市值时点**：更细的订单簿/成交序列因果需要专门的数据契约与审计；
- **可视化只做方法诊断**：SVG 图表是静态报告，不替代交互式研究看板，也不包含真实账本榜单或私有因子暴露图。

---

## 相关项目

- `aqdata-quality`：PIT 数据质量门禁与语义清洗；
- `aqbt-eval`：组合回测评估、配对检验、Newey-West、成本容量与 walk-forward。

---

## License

MIT License，见 [LICENSE](LICENSE)。

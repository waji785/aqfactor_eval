# aqfactor-eval 方法论

本文档说明 `aqfactor-eval` 使用的统计口径、诊断规则和边界。目标不是“把 IC 算出来”，而是让一个因子在进入模型或组合前，能够回答以下问题：

1. 它的预测关系是否稳定，还是只有一个全样本平均 IC？
2. 它是否只是市值或行业暴露？
3. 它的 IC 显著性是否经得起重叠前瞻收益的自相关和多重检验？
4. 它是否真的按因果顺序计算，还是偷偷用了未来数据、依赖物理行顺序，或在 bar 级错误使用当日市值？
5. 它是否只在不可交易 / 缺失严重的样本上有效？

所有函数只依赖 `numpy + pandas`，仓库内所有演示均使用合成数据。

---

## 1. Panel 契约与前瞻收益

### 1.1 标准面板

标准 long-format 面板至少包含两列：

```text
stock_code   证券代码（6 位字符串，如 000001）
trade_date   交易日（datetime64）
```

可选：

```text
time         分钟 / bar 时间戳字符串（如 09:30），存在时作为第三主键
```

`normalize_panel` 接受常见别名（`code/ts_code/symbol`、`Date/date`、`Time`），并做以下规范化：

- 去掉代码的 `.SH` / `.SZ` / `.BJ` 后缀，纯数字代码补零到 6 位；
- 日期转为 `datetime64[ns]` 并归一到日；
- 按 `(stock_code, trade_date[, time])` 稳定排序；
- 主键重复、日期非法或缺少主键时直接报错，不静默去重或补行。

### 1.2 前瞻收益

对股票 `i` 在日期 `t`，持有期 `h` 的前瞻收益：

```text
fwd_h(i, t) = close(i, t + h) / close(i, t) - 1
```

`add_forward_returns` 按股票分组、按日期排序后使用 `shift(-h)`，并保证：

- 不同股票之间不会串行；
- 每只股票最后 `h` 个交易日为 `NaN`；
- 不会用 `PreClose` 等不同复权口径的字段替代价格列；
- 主 horizon 默认 `h = 20`，写入 `fwd_ret`。

> 注意：本库只负责计算 `forward return` 和评估因子，**不负责复权价格、停牌、ST、上市天数或涨跌停过滤**。这些属于数据清洗与 universe 构造层。

---

## 2. 核心统计指标

### 2.1 逐日横截面 Rank IC

对每个交易日 `t`，取因子值与前瞻收益的非空、有限交集，计算 Spearman 秩相关：

```text
IC_t = Spearman( factor_t , fwd_ret_t )
```

`daily_rank_ic` 的向量化实现分三步：

1. 日内平均秩；
2. 日内去均值；
3. 秩内积 / 平方和开方。

实现保留与参考实现完全一致的两阶段守卫：

1. 去掉因子或收益为 NaN 的行后，单日观测数 `>= min_n`（默认 100）；
2. 去掉 `±inf` 后，单日有限观测数 `>= min_finite`（默认 50）。

这样可避免：

- 少量极端值的日内样本产生伪 IC；
- `inf` 导致整日 IC 被错误计算或静默丢弃；
- 因子覆盖率低但未被发现。

### 2.2 IC 汇总指标

`ic_stats` 输出：

| 字段 | 含义 |
| :-- | :-- |
| `n` | 有效 IC 天数 |
| `ic` | 日均 IC |
| `ic_std` | IC 日序列样本标准差 |
| `icir` | `ic / ic_std` |
| `t_nw` | 均值的 Newey-West HAC t 值，lag 默认等于 `fwd` |
| `p_nw` | 正态近似双侧 p 值 |
| `positive_rate` | `IC_t > 0` 的比例 |
| `recent_ic` | 最近 `recent_window` 个 IC 的均值 |
| `yearly` | 分年度平均 IC |
| `n_years` / `positive_years` | 年数 / 正 IC 年数 |
| `yearly_consistent` | 同号年数 `>= n_years - 1` |

### 2.3 Newey-West HAC 推断

若持有期为 `h` 天，相邻交易日的 `h` 日前瞻收益高度重叠，普通 i.i.d. t 值会高估显著性。`newey_west_mean_t` 使用 Bartlett 权重：

```text
e_t = x_t - mean(x)
S = (1/N) Σ e_t² + 2 Σ_{l=1..L} (1 - l/(L+1)) (1/N) Σ_{t=l+1..N} e_t e_{t-l}
t_NW = mean(x) / sqrt(S / N)
```

默认 `L = lag = fwd`，最少观测 `min_obs = 30`。`newey_west_slope_t` 提供 `y = a + b·x` 的 Newey-West 斜率 t 值。

> `sqrt(2 ln N)` 只是本库采用的、便于比较的多重检验尺度，不等同于严格的 Bonferroni 或 Benjamini-Hochberg FDR。正式研究应对目标错误率做显式控制；`n_tests` 必须填写整个研究批次实际测试过的因子数量（包括未来会加入的候选），不能只填当前展示的因子数量。

### 2.4 分组前瞻收益与单调性

`quantile_group_returns` / `quantile_summary`：

- 每日按因子值建 `q` 个**等频**分组；
- 每个交易日先求各组前瞻收益均值；
- 再对交易日等权平均，得到各分组的平均前瞻收益；
- `monotonicity` = 分组编号与组均值的 Spearman 相关；
- `top_minus_bottom` = 最高组均值 - 最低组均值。

分组使用日内 rank + 等频切桶，而不是 `pd.qcut` 直接对值切分，原因是后者在存在大量重复值时会合并切点，静默丢掉最低或最高组。

### 2.5 因子持续性（Rank Autocorrelation）

`rank_autocorrelation` 对相邻交易日分别做横截面 rank，然后在重叠股票上计算 Spearman 相关，跨日平均得到 `ac1`：

- `ac1` 越高，因子排名越稳定、换手越低；
- `ac1` 越低或为负，排名变化越快，对交易成本和换手更敏感；
- 它只是持续性诊断，不是成本模型。

### 2.6 冗余检查

`max_correlation_with` 计算候选因子与一组参照因子的最大绝对 Spearman 相关：

- 参照列缺失比例超过 `1 - min_coverage`（默认 50%）时**直接抛出 `ValueError`**；
- 不允许静默只比较“碰巧存在”的少数几列，因为那会给出“与现有因子低相关”的假结论；
- 空参照集返回 NaN，表示未检查，而不是 0 相关。

### 2.7 分半样本外

`split_half_oos` 按时间顺序将 IC 序列切成前后两半：

```text
ic_half1 = 前半段平均 IC
ic_half2 = 后半段平均 IC
t_half2  = 后半段 Newey-West t
symmetry = min(|ic_half1|, |ic_half2|) / max(|ic_half1|, |ic_half2|)
```

结论：

| verdict | 条件 |
| :-- | :-- |
| `insufficient` | 有效天数 `< 2 × min_days`（默认 60） |
| `sign_flip` | 两半符号相反 |
| `one_half_only` | 同号但对称度 `< 0.25` |
| `stable` | 同号且对称度 `>= 0.25` |

### 2.8 多 horizon 衰减

`horizon_ic_table` 对给定 `horizons` 分别计算 IC / ICIR / NW t / 正比例，用来观察因子预测力随持有期衰减的速度，而不是只看单一 20 日 horizon。

---

## 3. 中性化

`neutralize_factor` 在每个交易日独立执行横截面 OLS：

```text
factor_i = α + β · log(market_cap_i) + Σ_k γ_k · 1(industry_i = k) + ε_i
```

返回残差 `ε_i`。

`neutralized_ic` 同时计算原始因子与残差因子的 IC 和 NW t，输出：

- `raw_ic` / `raw_t`；
- `neutral_ic` / `neutral_t`；
- `retention = neutral_ic / raw_ic`（原始 IC 接近 0 时为 NaN）；
- `verdict`：
  - `retains_signal`：中性化后仍通过多重检验阈值（若提供 `n_tests`），或显著性保留；
  - `not_significant_after_neutral`：原始显著但中性化后不显著；
  - `mostly_exposure`：未提供 `n_tests` 且中性化后 IC 绝对值不足原始 25%；
  - `unavailable`：无法计算。

注意：

- 中性化是暴露控制，不是因果识别；
- 线性行业哑变量 + log 市值是常见近似，不能消除非线性暴露或遗漏变量；
- 若 `market_cap` 缺失，行不参与当日回归；
- 行业哑变量过多时会退化为仅控制 log 市值，避免横截面过拟合。

---

## 4. 成本门

```python
net_return = gross_return - turnover * roundtrip_bp / 10000
```

- `turnover` 是组合换手比例（0.5 = 换手 50%）；
- `roundtrip_bp` 是往返成本（30 = 0.30%）；
- `cost_gate` 返回 `net_return` 及是否大于 `min_net`。

成本门只是敏感性/门槛工具，不包含冲击成本、容量和融券约束；更完整的回测评估可以使用 `aqbt-eval`。

---

## 5. 因子代码诊断

统计指标无法发现“因子看起来很强，但代码用了未来数据”的问题。`run_diagnostics` 对每个 `FactorSpec` 执行以下检查。

### 5.1 Panel 完整性

- 主键是否重复或为空；
- 面板行数、股票数、日期数和日期范围。

### 5.2 覆盖率与极值

- `coverage`：有限值比例，低于 `min_coverage`（默认 0.5）为 `WARN`；全空为 `BLOCKER`；
- `extremes`：`max(|x|) / max(|p01|, |p99|, 1e-12) > 100` 为 `WARN`。

### 5.3 静态源码扫描

通过 `inspect.getsource` 查找常见危险模式：

- `shift(-k)` / 负向 shift；
- `fwd_ret` / `future_return` / `forward_return` 等未来变量引用；
- `center=True` 居中滚动窗口；
- `bfill()` 后向填充；
- bar 级因子排序只按 `stock_code, trade_date` 而未包含 `time`。

静态扫描仅产生 `WARN`，不能证明一定泄漏；真正的结论来自动态截断检查。

### 5.4 行顺序不变性（Order Invariance）

将面板按固定随机种子打乱行顺序，重新调用因子函数，按 `(stock_code, trade_date[, time])` 对齐后比较：

- 最大差 `<= tolerance` 且 NaN 模式一致：`PASS`；
- 任一不一致：`BLOCKER`。

这专门捕捉：

- 未按股票分组的 `shift` / `diff` / `cumsum`；
- 依赖物理行号的位置赋值；
- 因子内部排序后未按原索引返回。

> 因子应当对输入行顺序不敏感；时间序列类因子应在函数内按 `(stock_code, trade_date[, time])` 排序后再计算，并按输入索引对齐返回。

### 5.5 未来截断（Future Truncation）

选择历史截断点：

- 日频因子：只保留 `trade_date <= cutoff_day` 的日期，比较 cutoff day 的因子值；
- bar 级因子：只保留 cutoff day 当天 `time <= cutoff_time` 的 bar，比较 cutoff 时点的因子值。

若截断未来数据后，截断时点的因子值发生变化或 NaN 模式变化，则为 `BLOCKER`。

可发现的问题包括：

- 负向 shift；
- 全样本 rank / zscore；
- 居中滚动窗口；
- 使用未来日期做横截面归一化；
- 使用未来行填充当前值。

若因子在截断面板上因历史窗口不足而抛异常，则返回 `SKIP`，不会误判为泄漏；因此生产因子应优雅处理短历史窗口。

### 5.6 市值时点（Cap Timing）

仅对声明为 `level="bar"` 且面板含 `time` 的因子执行：

- 将 `market_cap` / `CircMv` / `float_shares` / `shares` 替换为每只股票上一交易日值；
- 重新计算因子并逐 key 比较。

若因子值变化，说明 bar 级因子使用了当日尚未完全可知的市值/股本，标记 `BLOCKER`。日频因子跳过该检查。

### 5.7 可交易性代理

当面板有 `volume` 时，计算满足以下条件的比例：

- `volume > 0`；
- `is_st == 0`（若有该列）；
- `|pct_chg| < 9.5`（若有该列）。

可交易比例低于 0.8 为 `WARN`。该检查是代理指标，不替代真实涨跌停、停牌、流动性和容量模型。

### 5.8 汇总状态

| 状态 | 含义 |
| :-- | :-- |
| `PASS` | 全部检查通过或跳过 |
| `WARN` | 需要人工复核（覆盖率低、极值、静态模式、可交易性偏低） |
| `SKIP` | 不适用或检查被禁用 |
| `MISSING_DATA` | 缺少必需列 |
| `ERROR` | 因子函数执行异常 |
| `BLOCKER` | 发现明确的行顺序依赖、未来泄漏、市值时点问题或无有限值 |

---

## 6. 合成 Demo 的设计

`aqfe demo` 生成完全合成的日频面板，并故意放入多类因子：

| 因子 | 目的 | 预期 |
| :-- | :-- | :-- |
| `synthetic_alpha` | 外生持久信号驱动未来收益 | 高 IC + diagnostics PASS |
| `momentum_20` | 内部排序的 20 日动量 | 通过检查，IC 较弱 |
| `noise` | 无信号噪声 | 统计上不显著 |
| `lookahead_5d` | 使用未来 5 日收益 | IC 高但 diagnostics BLOCKER |
| `row_order_dependent` | 未分组 `shift(1)` | IC 高但 order BLOCKER |
| `low_coverage` | 只有约 40% 股票有值 | coverage WARN |

Demo 的核心信息：

> **IC 高不等于可用。统计显著、逻辑干净、可交易、可复现，缺一不可。**

---

## 7. 可视化诊断

可视化不是装饰，而是把前述统计结论和 gate 状态压缩成可快速审查的图形。所有图表由 `viz.py` 使用标准库 + NumPy + pandas 生成 **自包含 inline SVG**，不依赖 `matplotlib` / `plotly`，不包含 JavaScript 或外部 URL；标签统一使用英文，避免跨平台中文字体缺失。

### 7.1 单因子详情

| 图表 | 编码的结论 |
| :-- | :-- |
| IC 时序 + 累计 IC | 上栏逐日 IC 与零轴；下栏累计 IC，观察信号是否集中在少数时段 |
| IC 分布直方图 | IC 的集中趋势、离散度和尾部；标出均值线与正比例 |
| 分位收益柱状图 | 等频分组的前瞻收益均值；标注单调性与 top-minus-bottom |
| IC 衰减曲线 | 不同 horizon 的 IC，观察衰减速度 |
| 原始 vs 中性化 IC | 原始 IC 与行业/市值中性化残差 IC 的对比，并标注 retention 与 verdict |
| 分半 OOS IC | 前后半段 IC 与 verdict，颜色区分是否同号 |

### 7.2 多因子总览

- **`abs(IC) vs abs(t_NW)` 散点**：每个点是一个因子；横轴为 |IC|、纵轴为 |t_NW|；水平虚线为多重检验阈值；颜色映射诊断状态（PASS / WARN / BLOCKER / SKIP）；悬停/ `<title>` 给出完整数值；
- **Diagnostics Gate 矩阵**：行 = 因子，列 = Order / Future / Static / CapTime / Trad / Extremes / Coverage / Overall；单元格颜色区分 PASS / WARN / BLOCKER / SKIP / ERROR；覆盖率列直接显示百分比并按阈值着色。

### 7.3 输出与安全约束

- 报告 HTML 内嵌 SVG，离线可直接打开；
- `aqfe demo` 同时写出 `charts/*.svg` 和对应 HTML / JSON / CSV；
- `aqfe evaluate --charts-dir DIR --report-html FILE` 可为单个因子生成图表与独立报告；
- SVG 生成器只做 XML 文本转义，不输出 `<script>`、事件处理器或外部资源；
- 测试覆盖：XML 合法性、无 `<script>` / 外链、确定性（同一输入生成同一 SVG）、空数据占位、特殊字符转义。

---

## 8. 边界与声明

- 本项目只提供评估方法论与代码级诊断，不构成投资建议；
- 不包含行情下载、Token、数据缓存、生产因子池、策略权重或真实研究结果；
- 所有 demo 与测试使用合成数据；
- 不保证诊断能发现所有未来函数：静态扫描是启发式，动态截断只覆盖所选日期/时点；研究纪律和代码审查仍然必要；
- 统计显著不是经济因果，因子有效性还需结合交易成本、容量、组合约束与样本外持续跟踪；
- 可视化仅用于方法诊断与演示，不替代交互式研究看板，也不包含真实账本榜单或私有因子暴露图。

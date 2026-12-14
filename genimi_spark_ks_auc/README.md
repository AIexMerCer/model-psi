# PySpark 季度 KS & AUC 计算任务 (`genimi_spark_ks_auc`)

## 1. 任务简介

本模块用于从 Hive 分区表 `msyz_ads.ads_xw_strategy_summary_a_d` 中读取指定分区 `pt={pt}` 的实控人模型评分明细 `[proj_no, pre_project_no, apply_date, y_controller_model, model_controller_score]`，按授信申请时间 `apply_date` 划分季度（`YYYY-QN`），计算每个季度的 **KS** 与 **AUC** 指标，并将结果写入 Hive 分区表 `msyz_ads.ads_xw_model_ks_auc`。

同时提供本地 CSV 模拟模式（`--mode=local`）及全套单元测试，用于在无 Hive 集群的本地环境中完成完整验证。

---

## 2. 依赖白名单合规说明

所有 `.py` 文件严格遵守仅使用以下 8 个标准库/开源库的限制，无任何额外第三方或系统库依赖：

- `pyspark`
- `pandas`
- `numpy`
- `sys`
- `getopt`
- `logging`
- `base64`
- `datetime`

---

## 3. 文件结构

```text
genimi_spark_ks_auc/
├── spark_ks_auc_job.py                          # PySpark 主计算任务（支持 hive 与 local 双模式）
├── ddl_ads_xw_model_ks_auc.sql                  # 目标 Hive 分区表建表 DDL
├── generate_mock_data.py                        # 模拟源表数据生成脚本
├── test_ks_auc.py                               # 自动化交叉验证与边界测试脚本
├── README.md                                    # 使用说明文档
├── data/
│   └── mock_ads_xw_strategy_summary_a_d.csv     # 模拟源表数据（6,805 条，含多季度、多分区与脏数据）
└── output/
    └── ads_xw_model_ks_auc_pt_20261214.csv      # 本地模拟运行输出样例
```

---

## 4. 核心口径与算法实现

### 4.1 样本标记与灰客户处理
- `y_controller_model = 0`：好客户（Good）
- `y_controller_model = 0.5`：灰客户（Grey）
- `y_controller_model = 1`：坏客户（Bad）
- **统计口径**：计算 `KS` 和 `AUC` 时**剔除灰客户**，仅使用明确好坏样本（`0` 和 `1`）；同时保留 `total_cnt`、`good_cnt`、`bad_cnt`、`grey_cnt`、`bad_rate`、`avg_score` 辅助监控字段以保障数据可追溯性。

### 4.2 评分卡参数映射 (`Base=600, PDO=-60`)
根据标准评分卡公式：
$$\text{Score} = \text{Base} + \frac{\text{PDO}}{\ln 2} \cdot \ln(\text{Odds}_{\text{bad}})$$

反推坏客户对数几率（Risk Score）：
$$\text{risk\_score} = \frac{(\text{model\_controller\_score} - 600) \times \ln 2}{-60}$$

由于 `PDO = -60 < 0`，**模型分越低，坏客户违约风险越大**。直接采用对数几率排序可避免 `sigmoid` 在极端分值下的数值饱和问题，且天然保证排序方向严格正确。

### 4.3 分布式精确 KS & AUC 计算（纯 Catalyst + Window）
按 `(obs_date, risk_score)` 聚合统计每个唯一分值上的好客户数 `g_cnt` 与坏客户数 `b_cnt`（保证同分值 Tie 精确处理，无需 Python UDF）：

- **KS**：沿 `risk_score` 降序计算累计坏客户占比与累计好客户占比之差的最大绝对值：
  $$\text{KS} = \max \left| \frac{\text{cum\_b}}{\text{tot\_b}} - \frac{\text{cum\_g}}{\text{tot\_g}} \right|$$
- **AUC**：基于精确 Mann-Whitney U 统计量计算 ROC 曲线下面积（同分值权重 `0.5`）：
  $$\text{AUC} = \frac{\sum \left( g_{\text{cnt}} \times (\text{prev\_cum\_b} + 0.5 \times b_{\text{cnt}}) \right)}{\text{tot\_b} \times \text{tot\_g}}$$

---

## 5. 目标 Hive 表结构 (`msyz_ads.ads_xw_model_ks_auc`)

| 字段名 | 类型 | 说明 | 是否分区键 |
| :--- | :--- | :--- | :--- |
| `model_name` | `STRING` | 模型名称 | 否 |
| `model_version` | `STRING` | 模型版本 | 否 |
| `obs_date` | `STRING` | 观察日期（季度，格式 `YYYY-QN`） | 否 |
| `etl_time` | `STRING` | 跑批时间（`yyyy-MM-dd HH:mm:ss`） | 否 |
| `ks` | `DOUBLE` | 季度 KS 指标（剔除灰客户） | 否 |
| `auc` | `DOUBLE` | 季度 AUC 指标（剔除灰客户） | 否 |
| `total_cnt` | `BIGINT` | 当季有效评分总样本数（好+灰+坏） | 否 |
| `good_cnt` | `BIGINT` | 当季好客户样本数（`y=0`） | 否 |
| `bad_cnt` | `BIGINT` | 当季坏客户样本数（`y=1`） | 否 |
| `grey_cnt` | `BIGINT` | 当季灰客户样本数（`y=0.5`） | 否 |
| `bad_rate` | `DOUBLE` | 当季好坏样本坏客户率 | 否 |
| `avg_score` | `DOUBLE` | 当季有效好坏样本平均模型分 | 否 |
| `pt` | `STRING` | 数据分区日期 | **是** |

写入采用 `INSERT OVERWRITE TABLE msyz_ads.ads_xw_model_ks_auc PARTITION (pt='{pt}')` 分区覆写策略，确保任务重跑幂等。

---

## 6. 运行方式

### 6.1 生产集群运行 (`spark-submit` + Hive)
```bash
spark-submit \
  --master yarn \
  --deploy-mode cluster \
  genimi_spark_ks_auc/spark_ks_auc_job.py \
  --mode=hive \
  --pt=20261214 \
  --model_name=xw_controller_model \
  --model_version=v1.0 \
  --base_score=600 \
  --pdo=-60
```

亦支持通过 `--params_b64` 传入 Base64 编码的 `key=value` 参数配置。

### 6.2 本地模拟运行
1. 生成模拟数据（可选，仓库已自带样例数据）：
```bash
python genimi_spark_ks_auc/generate_mock_data.py
```

2. 运行 PySpark 本地模拟任务：
```bash
python genimi_spark_ks_auc/spark_ks_auc_job.py \
  --mode=local \
  --pt=20261214 \
  --input_path=genimi_spark_ks_auc/data/mock_ads_xw_strategy_summary_a_d.csv \
  --output_path=genimi_spark_ks_auc/output/ads_xw_model_ks_auc_pt_20261214.csv
```

3. 运行自动化测试套件：
```bash
python genimi_spark_ks_auc/test_ks_auc.py
```

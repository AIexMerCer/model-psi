-- ============================================================================
-- Source Hive table reference: msyz_ads.ads_xw_strategy_summary_a_d
--   Columns used:
--     proj_no                STRING  -- 项目编号
--     pre_project_no         STRING  -- 前置项目编号
--     apply_date             STRING  -- 授信申请时间 (用于按季度划分 obs_date)
--     y_controller_model     DOUBLE  -- 好坏灰样本标记: 0=好客户, 0.5=灰客户, 1=坏客户
--     model_controller_score DOUBLE  -- 实控人模型评分 (Base=600, PDO=-60)
--   Partition column:
--     pt                     STRING  -- 数据分区字段
-- ============================================================================

CREATE DATABASE IF NOT EXISTS msyz_ads;

CREATE TABLE IF NOT EXISTS msyz_ads.ads_xw_model_ks_auc (
    model_name    STRING  COMMENT '模型名称',
    model_version STRING  COMMENT '模型版本',
    obs_date      STRING  COMMENT '观察日期(季度, 格式YYYY-QN)',
    etl_time      STRING  COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)',
    ks            DOUBLE  COMMENT '季度KS指标(剔除灰客户)',
    auc           DOUBLE  COMMENT '季度AUC指标(剔除灰客户)',
    total_cnt     BIGINT  COMMENT '当季有效评分总样本数(好+灰+坏)',
    good_cnt      BIGINT  COMMENT '当季好客户样本数(y=0)',
    bad_cnt       BIGINT  COMMENT '当季坏客户样本数(y=1)',
    grey_cnt      BIGINT  COMMENT '当季灰客户样本数(y=0.5)',
    bad_rate      DOUBLE  COMMENT '当季好坏样本坏客户率',
    avg_score     DOUBLE  COMMENT '当季有效好坏样本平均模型分'
)
COMMENT '小微模型季度KS与AUC监控指标结果表'
PARTITIONED BY (pt STRING COMMENT '数据分区日期')
STORED AS PARQUET;

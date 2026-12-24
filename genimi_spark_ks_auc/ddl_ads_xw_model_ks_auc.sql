-- ============================================================================
-- Multi-model KS & AUC monitoring table (secondary partitioned by pt, model_code)
-- ============================================================================

CREATE DATABASE IF NOT EXISTS msyz_ads;

CREATE TABLE IF NOT EXISTS msyz_ads.ads_xw_model_ks_auc (
    model_name      STRING  COMMENT '模型名称',
    model_version   STRING  COMMENT '模型版本',
    obs_granularity STRING  COMMENT '观察时间粒度(quarter/month)',
    obs_date        STRING  COMMENT '观察周期(YYYY-QN 或 YYYY-MM)',
    etl_time        STRING  COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)',
    ks              DOUBLE  COMMENT '周期KS指标(剔除灰客户)',
    auc             DOUBLE  COMMENT '周期AUC指标(剔除灰客户)',
    total_cnt       BIGINT  COMMENT '当期有效评分总样本数(好+灰+坏)',
    good_cnt        BIGINT  COMMENT '当期好客户样本数',
    bad_cnt         BIGINT  COMMENT '当期坏客户样本数',
    grey_cnt        BIGINT  COMMENT '当期灰客户样本数',
    bad_rate        DOUBLE  COMMENT '当期好坏样本坏客户率',
    avg_score       DOUBLE  COMMENT '当期有效好坏样本平均模型分'
)
COMMENT '小微多模型周期KS与AUC监控指标结果表'
PARTITIONED BY (
    pt         STRING COMMENT '数据分区日期(yyyyMMdd)',
    model_code STRING COMMENT '模型唯一编码(二级分区键, 隔离多模型写入)'
)
STORED AS PARQUET;

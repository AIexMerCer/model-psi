CREATE DATABASE IF NOT EXISTS msyz_ads;

CREATE TABLE IF NOT EXISTS msyz_ads.ads_xw_model_psi (
    model_name      STRING  COMMENT '模型名称(含开发基底/相对PSI标识)',
    model_version   STRING  COMMENT '模型版本',
    obs_granularity STRING  COMMENT '观察时间粒度(quarter/month)',
    obs_date        STRING  COMMENT '观察周期(YYYY-QN 或 YYYY-MM)',
    bins            STRING  COMMENT '分箱区间描述',
    base_line       DECIMAL(32,10) COMMENT '基准占比(开发基准或上一周期实际占比)',
    actual_line     DECIMAL(32,10) COMMENT '当前周期实际占比',
    psi_bin         DECIMAL(32,10) COMMENT '分箱PSI贡献值',
    etl_time        STRING  COMMENT '跑批时间(yyyy-MM-dd HH:mm:ss)',
    actual_cnt      BIGINT  COMMENT '当前周期该分箱实际样本数'
)
COMMENT '小微多模型PSI监控结果表(含开发基底PSI与环比相对PSI)'
PARTITIONED BY (
    pt         STRING COMMENT '数据分区日期(yyyyMMdd)',
    model_code STRING COMMENT '模型唯一编码(二级分区键, 隔离多模型写入)'
)
STORED AS PARQUET;

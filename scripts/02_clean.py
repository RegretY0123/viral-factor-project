# 清洗 + 打爆款标签（残差法）
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def parse_duration(d):
    """把 ISO8601 时长（如 PT24M22S / PT1H2M3S / PT45S）转成秒"""
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", str(d).strip())
    if not m:
        return np.nan
    h = int(m.group(1) or 0)
    mi = int(m.group(2) or 0)
    s = int(m.group(3) or 0)
    return h * 3600 + mi * 60 + s


def main():
    df = pd.read_csv(config.RAW_CSV)
    print(f"[清洗] 原始数据 {len(df)} 条")

    df = df.drop_duplicates("video_id")
    df = df[df["播放"] > 0].reset_index(drop=True)

    # 时长是 PT 格式，得手动转秒
    df["时长秒"] = df["时长"].apply(parse_duration)

    df["发布时间"] = pd.to_datetime(df["发布时间"], errors="coerce", utc=True)
    df["年龄"] = (pd.Timestamp.now(tz="UTC") - df["发布时间"]).dt.total_seconds() / 86400.0
    before = len(df)
    df = df[df["年龄"] >= config.MIN_AGE_DAYS].reset_index(drop=True)
    print(f"[清洗] 过滤年龄 < {config.MIN_AGE_DAYS} 天的视频：{before} -> {len(df)} 条")

    # 残差法：先拟合基线，拿"超预期播放"当爆款，消掉新视频/大频道的天然优势
    df["订阅数"] = df["订阅数"].clip(lower=1)
    df["log播放"] = np.log1p(df["播放"])
    df["log年龄"] = np.log(df["年龄"])
    df["log订阅"] = np.log1p(df["订阅数"])

    X = pd.get_dummies(df[["log年龄", "log订阅", "关键词"]], columns=["关键词"])
    reg = LinearRegression().fit(X, df["log播放"])
    df["预期log播放"] = reg.predict(X)
    df["残差"] = df["log播放"] - df["预期log播放"]

    df["爆款"] = (df["残差"] >= df["残差"].quantile(config.BAOKUAN_QUANTILE)).astype(int)

    print(f"[清洗] 有效数据 {len(df)} 条")
    print("[清洗] 各关键词样本数与爆款分布:")
    print(df.groupby("关键词")["爆款"].agg(["count", "sum"]))

    df.to_csv(config.CLEAN_CSV, index=False, encoding="utf-8-sig")
    print(f"[完成] 已保存到 {config.CLEAN_CSV}")


if __name__ == "__main__":
    main()

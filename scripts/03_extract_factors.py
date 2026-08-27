# 提因子：LLM 抽文本 + OpenCV 抽封面，支持断点续跑和标题去重
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from common import extract_text_factor, extract_cover_factor

BATCH = 20   # 每处理多少条落盘一次


def _append_factors(new_df):
    if os.path.exists(config.FACTORS_PROGRESS_CSV):
        new_df.to_csv(config.FACTORS_PROGRESS_CSV, mode="a", header=False,
                      index=False, encoding="utf-8-sig")
    else:
        new_df.to_csv(config.FACTORS_PROGRESS_CSV, index=False, encoding="utf-8-sig")


def main():
    df = pd.read_csv(config.CLEAN_CSV)
    if config.MAX_ROWS:
        df = df.head(config.MAX_ROWS)

    # 断点续跑：读进度文件，跳过已处理的 video_id
    processed_ids = set()
    if os.path.exists(config.FACTORS_PROGRESS_CSV):
        try:
            processed_ids = set(pd.read_csv(config.FACTORS_PROGRESS_CSV, usecols=["video_id"])["video_id"])
            print(f"[断点续跑] 检测到进度文件，已处理 {len(processed_ids)} 条，跳过")
        except Exception as e:
            print(f"[断点续跑] 进度文件读取失败，从头开始: {e}")

    todo = df[~df["video_id"].isin(processed_ids)].reset_index(drop=True)
    print(f"[因子] 本次需处理 {len(todo)} 条")

    text_cache = {}   # 相同标题只调一次 LLM
    cover_cache = {}  # 相同封面只下载处理一次

    pending = []
    for idx, row in todo.iterrows():
        tkey = (row["标题"], str(row["描述"])[:200])
        if tkey not in text_cache:
            text_cache[tkey] = extract_text_factor(row["标题"], row["描述"])
        tf = text_cache[tkey]

        curl = row["封面url"]
        if curl not in cover_cache:
            got = extract_cover_factor(curl)
            cover_cache[curl] = got if got else {"亮度": np.nan, "饱和度": np.nan,
                                                 "主色调": np.nan, "色彩丰富度": np.nan}
        cf = cover_cache[curl]

        pending.append({"video_id": row["video_id"], **tf, **cf})

        if len(pending) >= BATCH:
            _append_factors(pd.DataFrame(pending))
            print(f"  已处理并保存 {idx + 1}/{len(todo)}")
            pending = []
            time.sleep(0.5)

    if pending:
        _append_factors(pd.DataFrame(pending))

    # 合并：clean_videos + 因子 -> 完整特征表
    factors = pd.read_csv(config.FACTORS_PROGRESS_CSV)
    factors = factors.drop_duplicates("video_id", keep="last")   # 防止进度文件重复导致 merge 爆炸
    out = df.merge(factors, on="video_id", how="left")
    out.to_csv(config.FEATURES_CSV, index=False, encoding="utf-8-sig")
    print(f"[完成] 特征表已保存到 {config.FEATURES_CSV}，共 {len(out)} 条")


if __name__ == "__main__":
    main()

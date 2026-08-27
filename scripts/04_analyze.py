# 对比爆款 vs 普通的因子差异，画几张图
import os
import sys

import matplotlib
matplotlib.use("Agg")   # 不弹窗，直接把图保存成文件
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 数值型因子（可直接算均值对比）
NUM_COLS = ["情绪强度", "有数字", "有悬念词", "有疑问句", "亮度", "饱和度", "主色调", "色彩丰富度", "时长秒"]


def main():
    df = pd.read_csv(config.FEATURES_CSV)
    print(f"[分析] 数据 {len(df)} 条")

    # 1. 爆款 vs 普通 的因子均值对比表
    print("[分析] 爆款(1) vs 普通(0) 因子均值对比:")
    print(df.groupby("爆款")[NUM_COLS].mean().round(3))

    # 2. 画 4 张图
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    sns.boxplot(x="爆款", y="情绪强度", data=df, ax=axes[0, 0])
    axes[0, 0].set_title("情绪强度 vs 爆款")

    sns.countplot(x="爆款", hue="有数字", data=df, ax=axes[0, 1])
    axes[0, 1].set_title("标题含数字分布")

    sns.boxplot(x="爆款", y="亮度", data=df, ax=axes[1, 0])
    axes[1, 0].set_title("封面亮度 vs 爆款")

    sns.countplot(x="钩子类型", hue="爆款", data=df, ax=axes[1, 1])
    axes[1, 1].set_title("钩子类型分布")

    plt.tight_layout()
    out = os.path.join(config.DATA_DIR, "analysis.png")
    plt.savefig(out, dpi=120)
    print(f"[完成] 图表已保存到 {out}")


if __name__ == "__main__":
    main()

# 随机森林建模，时间切分评估，输出特征重要性
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from common import build_features   # 特征构建集中到 common，避免训练/推理口径漂移


def merge_onehot_importance(imp):
    merged = {}
    for col, val in imp.items():
        if col.startswith(("钩子类型_", "关键词_")):
            key = col.split("_")[0] + "(汇总)"
            merged[key] = merged.get(key, 0.0) + float(val)
        else:
            merged[col] = float(val)
    return pd.Series(merged).sort_values(ascending=False)


def main():
    df = pd.read_csv(config.FEATURES_CSV)
    df["发布时间"] = pd.to_datetime(df["发布时间"], errors="coerce", utc=True)
    df = df.sort_values("发布时间").reset_index(drop=True)

    # 报告数据质量
    if "llm_failed" in df.columns:
        print(f"[质量] LLM 失败样本: {int(df['llm_failed'].sum())} / {len(df)}")
    cover_nan = int(df[["亮度", "饱和度", "主色调", "色彩丰富度"]].isna().any(axis=1).sum())
    print(f"[质量] 封面因子缺失样本: {cover_nan} / {len(df)}")

    # ===== 时间切分：前 80% 训练，后 20% 测试 =====
    n = len(df)
    split = int(n * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)

    fill_values = train_df[config.NUMERIC_FEATURES].median().to_dict()
    train_df[config.NUMERIC_FEATURES] = train_df[config.NUMERIC_FEATURES].fillna(fill_values)
    test_df[config.NUMERIC_FEATURES] = test_df[config.NUMERIC_FEATURES].fillna(fill_values)

    X_train = build_features(train_df)
    y_train = train_df["爆款"]
    X_test = build_features(test_df)
    y_test = test_df["爆款"]

    print(f"[切分] 训练 {len(y_train)} 条(较早)，测试 {len(y_test)} 条(最新)")
    print(f"[基线] 测试集多数类占比: {max(y_test.mean(), 1 - y_test.mean()):.4f}，"
          f"正例占比: {y_test.mean():.4f}")

    # class_weight=balanced 处理不平衡；min_samples_leaf=3 防小样本过拟合
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   min_samples_leaf=3, random_state=42)
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]

    print(f"[测试] AUC: {roc_auc_score(y_test, prob):.4f}")
    print(f"[测试] PR-AUC: {average_precision_score(y_test, prob):.4f}")

    # ===== 阈值选择：找 F1 最大的阈值 =====
    precision, recall, thresholds = precision_recall_curve(y_test, prob)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best_i = int(np.nanargmax(f1))
    best_thr = float(thresholds[best_i]) if best_i < len(thresholds) else 0.5
    pred_best = (prob >= best_thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred_best, average="binary", zero_division=0)
    print(f"[阈值] 最优 F1 阈值 {best_thr:.3f} → 精确率 {p:.3f} / 召回率 {r:.3f} / F1 {f:.3f}")

    # ===== 默认 0.5 阈值的混淆矩阵 =====
    pred05 = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred05).ravel()
    print(f"[混淆矩阵@0.5] TN={tn} FP={fp} FN={fn} TP={tp}  "
          f"(准确率 {accuracy_score(y_test, pred05):.3f})")

    # ===== 特征重要性=====
    tree_imp = pd.Series(model.feature_importances_, index=X_train.columns)
    print("[重要性] 树重要性(合并one-hot) Top12:")
    print(merge_onehot_importance(tree_imp).head(12))

    perm = permutation_importance(model, X_test, y_test, n_repeats=5,
                                  random_state=42, scoring="roc_auc")
    perm_imp = pd.Series(perm.importances_mean, index=X_test.columns)
    print("[重要性] Permutation重要性(合并one-hot) Top12:")
    print(merge_onehot_importance(perm_imp).head(12))

    # ===== 用全量数据训练最终模型（用于 Demo）=====
    df[config.NUMERIC_FEATURES] = df[config.NUMERIC_FEATURES].fillna(fill_values)
    X = build_features(df)
    y = df["爆款"]

    final_model = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                         min_samples_leaf=3, random_state=42)
    final_model.fit(X, y)

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"model": final_model, "columns": list(X.columns),
         "fill_values": fill_values, "threshold": best_thr},
        config.MODEL_PATH,
    )
    print(f"[完成] 模型已保存（含最优阈值 {best_thr:.3f}）到 {config.MODEL_PATH}")


if __name__ == "__main__":
    main()

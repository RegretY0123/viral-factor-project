# 训练和推理共用的东西都放这：LLM 调用、封面因子、规则特征、build_features
import json
import time

import cv2
import numpy as np
import pandas as pd
import requests
from openai import OpenAI

import config

# 唯一的提示词：训练和推理都从这里取，避免两处 prompt 漂移
PROMPT = """你是短视频内容分析师。分析下面视频的标题和描述，提取爆款相关因子。
只返回 JSON，不要任何解释，字段如下：
{{"有数字": 0或1, "有悬念词": 0或1, "有疑问句": 0或1, "情绪强度": 1到5的整数,
 "钩子类型": "悬念/痛点/利益/热点/其他", "是否口播型": 0或1}}
标题：{title}
描述：{desc}"""

VALID_HOOKS = {"悬念", "痛点", "利益", "热点", "其他"}
HEADERS = {"User-Agent": "Mozilla/5.0 (viral-factor-analysis; educational project)"}

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
    return _client


def _to_flag(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v) if v in (0, 1) else 0
    s = str(v).strip().lower()
    return 1 if s in ("1", "true", "yes", "是") else 0


def sanitize_text_factor(raw):
    # LLM 偶尔漏字段或者返回字符串，这里统一兜底
    if not isinstance(raw, dict):
        return {"有数字": 0, "有悬念词": 0, "有疑问句": 0,
                "情绪强度": 3, "钩子类型": "其他", "是否口播型": 0}
    out = {
        "有数字": _to_flag(raw.get("有数字")),
        "有悬念词": _to_flag(raw.get("有悬念词")),
        "有疑问句": _to_flag(raw.get("有疑问句")),
        "是否口播型": _to_flag(raw.get("是否口播型")),
    }
    try:
        out["情绪强度"] = int(round(float(raw.get("情绪强度", 3))))
    except (TypeError, ValueError):
        out["情绪强度"] = 3
    out["情绪强度"] = max(1, min(5, out["情绪强度"]))   # clamp 到 [1,5]
    hook = str(raw.get("钩子类型", "")).strip()
    out["钩子类型"] = hook if hook in VALID_HOOKS else "其他"
    return out


def extract_text_factor(title, desc=""):
    # 失败时返回 NaN + llm_failed=1，别伪造默认值，否则失败样本会被当成"无数字"污染训练
    prompt = PROMPT.format(title=title, desc=str(desc)[:200])
    for attempt in range(3):
        try:
            resp = _get_client().chat.completions.create(
                model=config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            content = resp.choices[0].message.content.strip()
            if content.startswith("```"):
                content = content.strip("`")
                if content.lower().startswith("json"):
                    content = content[4:]
            out = sanitize_text_factor(json.loads(content))
            out["llm_failed"] = 0
            return out
        except Exception as e:
            print(f"  [LLM重试{attempt+1}] {e}")
            time.sleep(2)
    # 失败：数值因子置 NaN（下游用中位数填补），钩子类型用"其他"，并打标记
    return {"有数字": np.nan, "有悬念词": np.nan, "有疑问句": np.nan,
            "情绪强度": np.nan, "钩子类型": "其他", "是否口播型": np.nan,
            "llm_failed": 1}


def extract_cover_factor(url):
    try:
        img_bytes = requests.get(url, headers=HEADERS, timeout=15).content
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float64)
        # 色相是环形的（红在 0 和 179 两端），直接 mean 会错，得用圆形均值
        hue = hsv[:, :, 0]
        rad = np.deg2rad(hue * 2.0)
        mean_vec = np.mean(np.exp(1j * rad))
        hue_mean = np.rad2deg(np.angle(mean_vec)) / 2.0
        if hue_mean < 0:
            hue_mean += 180.0
        return {
            "亮度": float(hsv[:, :, 2].mean()),
            "饱和度": float(hsv[:, :, 1].mean()),
            "主色调": float(hue_mean),
            "色彩丰富度": float(1.0 - abs(mean_vec)),
        }
    except Exception as e:
        print(f"  [封面] 处理失败: {e}")
        return None


def _is_emoji(c):
    cp = ord(c)
    return (0x1F000 <= cp <= 0x1FAFF) or (0x2600 <= cp <= 0x27BF) or \
           (0x1F1E6 <= cp <= 0x1F1FF) or cp in (0xFE0F, 0x200D)


def extract_rule_features(title, desc=""):
    title = str(title or "")
    desc = str(desc or "")
    digits = sum(c.isdigit() for c in title)
    return {
        "标题长度": len(title),
        "标题数字占比": round(digits / len(title), 4) if title else 0.0,
        "标题emoji数": sum(1 for c in title if _is_emoji(c)),
        "标题标点数": sum(1 for c in title if c in "，。！？!?,.;:、（）()【】[]"),
        "是否含价格": 1 if any(k in title for k in ("¥", "￥", "$", "元", "块", "折", "优惠", "价", "券")) else 0,
        "描述长度": len(desc),
    }


def build_features(df):
    X = df[config.NUMERIC_FEATURES].copy()
    # 规则特征：从标题/描述确定性计算，训练和推理一致，不依赖 LLM
    rule_rows = [extract_rule_features(t, d) for t, d in zip(df["标题"], df["描述"])]
    rule = pd.DataFrame(rule_rows, index=df.index)
    X = pd.concat([X, rule], axis=1)
    for col in config.CATEGORICAL_FEATURES:
        X = pd.concat([X, pd.get_dummies(df[col], prefix=col)], axis=1)
    return X

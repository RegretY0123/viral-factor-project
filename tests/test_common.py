# 纯函数单测，跑法：python -m pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import _to_flag, extract_rule_features, sanitize_text_factor


def test_to_flag():
    assert _to_flag(1) == 1
    assert _to_flag(0) == 0
    assert _to_flag("0") == 0
    assert _to_flag(True) == 1
    assert _to_flag("是") == 1
    assert _to_flag("随便") == 0


def test_sanitize_missing_fields_fill_defaults():
    out = sanitize_text_factor({"有数字": 1})
    assert out["有数字"] == 1
    assert out["钩子类型"] == "其他"          # 缺字段回填
    assert 1 <= out["情绪强度"] <= 5


def test_sanitize_clamp_and_enum():
    out = sanitize_text_factor({"情绪强度": 99, "钩子类型": "不存在的类型"})
    assert out["情绪强度"] == 5               # clamp 到上限
    assert out["钩子类型"] == "其他"          # 不在枚举内归"其他"


def test_sanitize_non_dict():
    out = sanitize_text_factor("不是字典")
    assert out["情绪强度"] == 3
    assert out["钩子类型"] == "其他"


def test_rule_features():
    r = extract_rule_features("39.9元 3件套 超值", "限时优惠")
    assert r["标题数字占比"] > 0
    assert r["是否含价格"] == 1
    assert r["标题长度"] > 0
    assert r["描述长度"] > 0


def test_rule_features_empty():
    r = extract_rule_features("", "")
    assert r["标题长度"] == 0
    assert r["标题数字占比"] == 0.0
    assert r["是否含价格"] == 0

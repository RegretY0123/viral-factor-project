import os

# 密钥放 .env 里，别写进代码
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")

KEYWORDS = ["科技", "数码", "美食", "健身", "美妆", "旅游", "家居", "游戏"]
PAGES_PER_KEYWORD = 5
# relevance 偏热门，date 偏近期，两个都采。8词*2排序*5页大概 8000 unit，接近日配额，别一天跑两遍
ORDERS = ["relevance", "date"]

BAOKUAN_QUANTILE = 0.75

MAX_ROWS = None  # 小规模测试时设成 300

NUMERIC_FEATURES = ["有数字", "有悬念词", "有疑问句", "情绪强度",
                    "是否口播型", "亮度", "饱和度", "主色调", "色彩丰富度", "时长秒"]
CATEGORICAL_FEATURES = ["钩子类型", "关键词"]

MIN_AGE_DAYS = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_CSV = os.path.join(DATA_DIR, "raw_videos.csv")
CLEAN_CSV = os.path.join(DATA_DIR, "clean_videos.csv")
FEATURES_CSV = os.path.join(DATA_DIR, "features.csv")
FACTORS_PROGRESS_CSV = os.path.join(DATA_DIR, "factors_progress.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")

REQUEST_INTERVAL = 1.0

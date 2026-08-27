# 采 YouTube 数据，额外拉一下频道订阅数
import os
import sys
import time

import pandas as pd
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
VIDEO_URL = "https://www.googleapis.com/youtube/v3/videos"
CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"
HEADERS = {"User-Agent": "Mozilla/5.0 (viral-factor-analysis; educational project)"}


def _get(url, params, max_retries=3):
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        except requests.RequestException as e:
            wait = 2 ** attempt
            print(f"  [网络错误] {e}，{wait}s 后重试({attempt+1}/{max_retries})")
            time.sleep(wait)
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = 2 ** attempt
            print(f"  [退避] HTTP {resp.status_code}，{wait}s 后重试({attempt+1}/{max_retries})")
            time.sleep(wait)
            continue
        if resp.status_code == 403:
            body = resp.text
            if "quotaExceeded" in body:
                raise RuntimeError("YouTube 配额已用尽(quotaExceeded)，请明天再试或更换 Key")
            if "apiKeyInvalid" in body or "keyInvalid" in body:
                raise RuntimeError("YouTube API Key 无效，请检查 .env 里的 YOUTUBE_API_KEY")
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("重试多次仍失败")


def search_videos(keyword, order, page_token=None):
    params = {
        "part": "snippet",
        "q": keyword,
        "type": "video",
        "maxResults": 50,
        "order": order,
        "relevanceLanguage": "zh-Hans",
        "key": config.YOUTUBE_API_KEY,
    }
    if page_token:
        params["pageToken"] = page_token
    return _get(SEARCH_URL, params)


def get_video_details(video_ids):
    params = {
        "part": "statistics,contentDetails,snippet",
        "id": ",".join(video_ids),
        "key": config.YOUTUBE_API_KEY,
    }
    return _get(VIDEO_URL, params)


def get_channel_subscribers(channel_ids):
    result = {}
    for i in range(0, len(channel_ids), 50):
        batch = channel_ids[i:i + 50]
        params = {"part": "statistics", "id": ",".join(batch), "key": config.YOUTUBE_API_KEY}
        try:
            data = _get(CHANNELS_URL, params)
            for it in data.get("items", []):
                # 有些频道隐藏订阅数，statistics 里可能没有该字段，按 0 处理
                result[it["id"]] = int(it.get("statistics", {}).get("subscriberCount", 0) or 0)
        except Exception as e:
            print(f"  [警告] 拉取订阅数失败(部分频道): {e}")
        time.sleep(config.REQUEST_INTERVAL)
    return result


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    rows = []

    queries = [(o, k) for o in config.ORDERS for k in config.KEYWORDS]
    for order, keyword in queries:
        print(f"[采集] 关键词: {keyword}（排序: {order}）")
        page_token = None
        for page in range(config.PAGES_PER_KEYWORD):
            try:
                data = search_videos(keyword, order, page_token)
                items = data.get("items", [])
                video_ids = [it["id"]["videoId"] for it in items]
                if not video_ids:
                    break
                details = get_video_details(video_ids)
                for it in details.get("items", []):
                    stats = it.get("statistics", {})
                    rows.append({
                        "video_id": it["id"],
                        "关键词": keyword,                       # 记录搜索关键词=内容主题
                        "channelId": it["snippet"].get("channelId"),
                        "标题": it["snippet"]["title"],
                        "描述": it["snippet"]["description"],
                        "分区": it["snippet"].get("categoryId"),
                        "封面url": it["snippet"]["thumbnails"]["high"]["url"],
                        "播放": int(stats.get("viewCount", 0)),
                        "点赞": int(stats.get("likeCount", 0)),
                        "评论": int(stats.get("commentCount", 0)),
                        "时长": it["contentDetails"]["duration"],
                        "发布时间": it["snippet"]["publishedAt"],
                    })
                print(f"  第 {page+1} 页完成，累计 {len(rows)} 条")
                page_token = data.get("nextPageToken")
                if not page_token:
                    break
                time.sleep(config.REQUEST_INTERVAL)
            except Exception as e:
                print(f"  [警告] 第 {page+1} 页出错: {e}")
                break

    df = pd.DataFrame(rows)
    df = df.drop_duplicates("video_id")

    # 拉取频道订阅数
    print(f"[采集] 去重后 {len(df)} 条，拉取频道订阅数...")
    channel_ids = df["channelId"].dropna().unique().tolist()
    sub_map = get_channel_subscribers(channel_ids)
    df["订阅数"] = df["channelId"].map(sub_map).fillna(0).astype(int)

    df.to_csv(config.RAW_CSV, index=False, encoding="utf-8-sig")
    print(f"[完成] 共采集 {len(df)} 条，已保存到 {config.RAW_CSV}")


if __name__ == "__main__":
    main()

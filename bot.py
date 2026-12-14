"""
多模態學習情緒辨識 Discord Bot(展示穩定版)

展示穩定機制:
1. 總時間上限:超過 TOTAL_DEADLINE 秒就停止等待,改用快取結果
2. 快取備援:每次分析成功都存進 cache.json(用影片內容當鑰匙),失敗時回放
3. 情緒類別鎖定:用 response_schema 限制 Gemini 只能回清單內的情緒
4. 一次只分析一支影片,避免同時送出多個請求而觸發 429
5. 進度訊息會即時更新,畫面不會一直停著沒反應
6. !test 指令:展示前一鍵檢查 Gemini 是否連得上、速度多快
7. 自動處理 Mac 的 SSL 憑證問題,不用再手動 export
"""

import os

# 自動設定 SSL 憑證(取代每次手動 export SSL_CERT_FILE)
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

import time
import json
import asyncio
import hashlib
import tempfile

import cv2
import discord
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not DISCORD_TOKEN or not GEMINI_API_KEY:
    raise SystemExit("❌ .env 裡缺少 DISCORD_TOKEN 或 GEMINI_API_KEY,請檢查後再啟動。")

gemini = genai.Client(api_key=GEMINI_API_KEY)

intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)

# ===== 設定 =====
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
MAX_SECONDS = 10           # 最多分析幾秒
IMG_SIZE = 512             # 圖片最長邊像素
JPEG_QUALITY = 85          # JPEG 品質(越低越快、越小)
MAX_FILE_MB = 50           # 影片大小上限

TOTAL_DEADLINE = 45        # 整次分析最多等幾秒,超過就改用快取
TIMEOUT_MS = 25000         # 單次 Gemini 請求逾時(毫秒)
ATTEMPTS_PER_MODEL = 2     # 每個模型最多試幾次
MODELS = [
    "gemini-flash-lite-latest",   # 主模型
    "gemini-flash-latest",        # 備用模型
]

# 群體模式(多人)設定
GROUP_KEYWORDS = ("群體", "多人", "!group")  # 傳影片時訊息裡有這些字就用群體模式
GROUP_IMG_SIZE = 1024      # 多人畫面臉比較小,解析度調高
GROUP_DEADLINE = 75        # 多人分析比較久,總時間上限放寬
GROUP_TIMEOUT_MS = 45000   # 多人模式單次請求逾時
MAX_PEOPLE = 10            # 最多辨識幾位學生

CACHE_FILE = "cache.json"
CACHE_FIRST = False        # True = 只要快取裡有這支影片,就直接秒回快取結果(最保險的展示模式)

EMOTIONS = ["專注", "疑惑", "無聊", "疲倦", "恍然大悟", "挫折", "分心", "平靜", "開心", "無人臉"]
ALERT_EMOTIONS = ["疑惑", "挫折", "無聊", "疲倦", "分心"]

EMOTION_GUIDE = (
    "可選情緒:專注、疑惑、無聊、疲倦、恍然大悟、挫折、分心、平靜、開心。"
    "專注:視線穩定看向前方或螢幕,表情放鬆安靜。"
    "疑惑:皺眉、歪頭、眼神遲疑、嘴角微抿。"
    "無聊:眼神放空、托腮、嘴角下垂。"
    "疲倦:打哈欠、眼皮下垂、頭歪或趴下。"
    "恍然大悟:眼睛突然睜大並微笑、點頭。"
    "挫折:皺眉、嘆氣、抓頭、表情緊繃。"
    "分心:視線離開螢幕、看手機或轉頭。"
    "若表情有皺眉、歪頭或不確定的樣子,優先判斷為疑惑,不要輕易判成平靜。"
)

PROMPT = (
    "以下是一段學習者上課或看教學影片時的每秒截圖,依序為第 0 秒、第 1 秒……"
    "請根據臉部表情、視線方向與肢體動作,判斷每一秒的學習情緒。"
    + EMOTION_GUIDE +
    "若畫面中沒有人臉,emotion 填「無人臉」。"
    "每一張截圖都要回傳一筆結果,second 對應截圖的秒數。"
    "reason 請用一句簡短的話說明。"
)

GROUP_PROMPT = (
    "以下是一段課堂或小組學習影片的每秒截圖,依序為第 0 秒、第 1 秒……畫面中有多位學生。"
    f"第一步:找出畫面中的每一位學生(最多 {MAX_PEOPLE} 位),依照第 0 秒畫面中的位置,"
    "由左到右、由前到後編號為 A、B、C……,並在 people 裡用一句話描述位置與外觀"
    "(例如:左前方、橘色毛衣、長髮)。之後每一秒都必須用同一個編號指同一個人,"
    "請靠衣服顏色、髮型、座位來追蹤,不要因為有人移動就換編號。"
    "第二步:對每一秒、每一位學生,根據臉部表情、視線方向與肢體動作判斷學習情緒。"
    + EMOTION_GUIDE +
    "小組討論時看向發言的同學、看筆電或看資料,都算專注;滑手機做與課程無關的事才算分心。"
    "某位學生在某一秒被擋住或看不到臉時,emotion 填「無人臉」。"
    "每一張截圖都要回傳一筆結果,second 對應截圖的秒數,每一秒都要列出所有編號的學生。"
    "reason 請用一句簡短的話說明。"
)

# 強制 Gemini 回傳固定格式,emotion 只能是清單內的值
RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "results": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "second": types.Schema(type=types.Type.INTEGER),
                    "emotion": types.Schema(type=types.Type.STRING, enum=EMOTIONS),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["second", "emotion", "reason"],
            ),
        )
    },
    required=["results"],
)

GROUP_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "people": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "id": types.Schema(type=types.Type.STRING),
                    "description": types.Schema(type=types.Type.STRING),
                },
                required=["id", "description"],
            ),
        ),
        "results": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "second": types.Schema(type=types.Type.INTEGER),
                    "people": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "id": types.Schema(type=types.Type.STRING),
                                "emotion": types.Schema(type=types.Type.STRING, enum=EMOTIONS),
                                "reason": types.Schema(type=types.Type.STRING),
                            },
                            required=["id", "emotion", "reason"],
                        ),
                    ),
                },
                required=["second", "people"],
            ),
        ),
    },
    required=["people", "results"],
)

analysis_lock = asyncio.Lock()


# ===== 快取 =====
def video_key(path):
    """用影片內容算出指紋,同一支影片不管檔名叫什麼都會對到同一筆快取。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cache():
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_cache(key, filename, results, mode="single"):
    cache = load_cache()
    cache[key] = {
        "filename": filename,
        "mode": mode,
        "results": results,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = CACHE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CACHE_FILE)  # 先寫暫存檔再取代,中途當掉也不會弄壞快取


def find_cache(cache, key, filename, mode="single"):
    """先用影片指紋找;找不到再用檔名找(備援用)。單人和群體模式的結果分開存。"""
    if key in cache:
        return cache[key]["results"]
    for entry in cache.values():
        if entry.get("filename") == filename and entry.get("mode", "single") == mode:
            return entry["results"]
    return None


# ===== 影像處理 =====
def extract_frames(path, img_size=IMG_SIZE):
    """回傳 (每秒一張的 JPEG 清單, 影片總長秒數)。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return [], 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 30
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = total / fps if total > 0 else 0
    step = max(1, int(round(fps)))

    frames, count = [], 0
    while len(frames) < MAX_SECONDS:
        if count % step == 0:
            ret, frame = cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]
            scale = img_size / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                frames.append(buf.tobytes())
        else:
            # 不需要的畫面只跳過、不解碼,比較快
            if not cap.grab():
                break
        count += 1
    cap.release()
    return frames, duration


# ===== Gemini =====
def call_gemini(model, contents, timeout_ms, schema=RESPONSE_SCHEMA):
    resp = gemini.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=schema,
            http_options=types.HttpOptions(timeout=int(timeout_ms)),
        ),
    )
    return json.loads(resp.text)


def normalize(results, n):
    """確保每一秒都有結果、欄位齊全,避免回覆時當掉。"""
    by_sec = {}
    for r in results:
        try:
            s = int(r.get("second"))
        except Exception:
            continue
        emo = r.get("emotion")
        by_sec[s] = {
            "second": s,
            "emotion": emo if emo in EMOTIONS else "無法判斷",
            "reason": r.get("reason") or "—",
        }
    return [
        by_sec.get(i, {"second": i, "emotion": "無法判斷", "reason": "模型未回傳這一秒"})
        for i in range(n)
    ]


def normalize_group(data, n):
    """整理群體模式的結果:每位學生都有完整的逐秒情緒。"""
    people, seen = [], set()
    for p in data.get("people", []):
        pid = str(p.get("id", "")).strip()
        if pid and pid not in seen and len(people) < MAX_PEOPLE:
            seen.add(pid)
            people.append({"id": pid, "description": p.get("description") or ""})

    by_sec = {}
    for r in data.get("results", []):
        try:
            s = int(r.get("second"))
        except Exception:
            continue
        per = {}
        for x in r.get("people", []):
            if not isinstance(x, dict):
                continue
            emo = x.get("emotion")
            per[str(x.get("id", "")).strip()] = {
                "emotion": emo if emo in EMOTIONS else "無法判斷",
                "reason": x.get("reason") or "—",
            }
        by_sec[s] = per

    timeline = {}
    for p in people:
        timeline[p["id"]] = [
            {"second": i, **by_sec.get(i, {}).get(
                p["id"], {"emotion": "無人臉", "reason": "這一秒沒有偵測到"})}
            for i in range(n)
        ]
    return {"people": people, "timeline": timeline}


def analyze(frames, deadline, mode="single"):
    group = mode == "group"
    contents = [GROUP_PROMPT if group else PROMPT]
    for i, img in enumerate(frames):
        contents.append(f"第 {i} 秒:")
        contents.append(types.Part.from_bytes(data=img, mime_type="image/jpeg"))

    last_err = None
    for model in MODELS:
        for attempt in range(ATTEMPTS_PER_MODEL):
            remaining = deadline - time.time()
            if remaining < 5:
                raise TimeoutError("超過時間上限仍未完成") from last_err
            try:
                print(f"Trying {model} (attempt {attempt + 1}), 剩 {remaining:.0f} 秒")
                cap = GROUP_TIMEOUT_MS if group else TIMEOUT_MS
                timeout_ms = min(cap, (remaining - 1) * 1000)
                if group:
                    data = call_gemini(model, contents, timeout_ms, GROUP_SCHEMA)
                    result = normalize_group(data, len(frames))
                    if not result["people"]:
                        raise KeyError("模型沒有回傳任何學生")
                    return result
                data = call_gemini(model, contents, timeout_ms)
                return normalize(data["results"], len(frames))
            except Exception as e:
                last_err = e
                msg = str(e)
                print(f"  failed: {msg[:150]}")
                retryable = isinstance(e, (json.JSONDecodeError, KeyError)) or any(
                    k in msg
                    for k in ("503", "429", "500", "UNAVAILABLE", "timed out", "Timeout", "timeout")
                )
                if retryable and attempt < ATTEMPTS_PER_MODEL - 1:
                    time.sleep(2)
                    continue
                break  # 換下一個模型
    raise last_err


def gemini_health_check():
    """!test 用:對每個模型送一句簡單文字,回報能不能用、花多久。"""
    lines = []
    for model in MODELS:
        t = time.time()
        try:
            gemini.models.generate_content(
                model=model,
                contents="回覆 OK",
                config=types.GenerateContentConfig(
                    http_options=types.HttpOptions(timeout=15000),
                ),
            )
            lines.append(f"✅ {model}:正常({time.time() - t:.1f} 秒)")
        except Exception as e:
            lines.append(f"❌ {model}:{str(e)[:100]}")
    return lines


# ===== 回覆 =====
def group_segments(results):
    """把連續相同情緒的秒數合併成區間。"""
    segs = []
    for r in results:
        if segs and segs[-1]["emotion"] == r["emotion"] and r["second"] == segs[-1]["end"] + 1:
            segs[-1]["end"] = r["second"]
        else:
            segs.append({
                "start": r["second"],
                "end": r["second"],
                "emotion": r["emotion"],
                "reason": r["reason"],
            })
    return segs


def fmt_range(seg):
    if seg["start"] == seg["end"]:
        return f"第 {seg['start']} 秒"
    return f"第 {seg['start']}～{seg['end']} 秒"


def build_reply(results, elapsed, source, duration):
    segs = group_segments(results)
    lines = ["🎬 情緒區間:"]
    for s in segs:
        lines.append(f"{fmt_range(s)}:{s['emotion']}({s['reason']})")

    counts = {}
    for r in results:
        counts[r["emotion"]] = counts.get(r["emotion"], 0) + 1
    summary = "、".join(f"{k} {v} 秒" for k, v in counts.items())

    lines.append("")
    lines.append(f"📊 統計:{summary}")
    lines.append(f"🔄 情緒變化 {len(segs) - 1} 次")

    alerts = []
    for emo in ALERT_EMOTIONS:
        ranges = [fmt_range(s) for s in segs if s["emotion"] == emo]
        if ranges:
            alerts.append(f"・{emo}:{'、'.join(ranges)}")
    if alerts:
        lines.append("⚠️ 需要留意的時間點:")
        lines.extend(alerts)
    else:
        lines.append("✅ 沒有偵測到需要特別留意的情緒")

    if duration > MAX_SECONDS + 0.5:
        lines.append(f"ℹ️ 影片長 {duration:.0f} 秒,只分析前 {MAX_SECONDS} 秒")
    lines.append(f"⏱ 耗時 {elapsed:.1f} 秒")
    if source == "cache_first":
        lines.append("(展示模式:使用先前分析結果)")
    elif source == "cache_fallback":
        lines.append("(備援:即時分析未完成,使用先前分析結果)")
    return "\n".join(lines)


def build_group_reply(result, elapsed, source, duration):
    people = result["people"]
    timeline = result["timeline"]
    lines = [f"👥 群體模式:偵測到 {len(people)} 位學生"]

    calm = ("專注", "平靜")
    alerts = {emo: [] for emo in ALERT_EMOTIONS}
    focus = valid = 0
    for p in people:
        pid = p["id"]
        lines.append("")
        lines.append(f"【{pid}】{p['description']}")
        segs = group_segments(timeline[pid])
        for s in segs:
            if s["emotion"] in calm or s["emotion"] == "無人臉":
                lines.append(f"  {fmt_range(s)}:{s['emotion']}")
            else:
                lines.append(f"  {fmt_range(s)}:{s['emotion']}({s['reason']})")
            if s["emotion"] in alerts:
                alerts[s["emotion"]].append(f"{pid} {fmt_range(s)}")
        for r in timeline[pid]:
            if r["emotion"] not in ("無人臉", "無法判斷"):
                valid += 1
                if r["emotion"] == "專注":
                    focus += 1

    lines.append("")
    if valid:
        lines.append(f"📊 全體專注比例:{focus / valid * 100:.0f}%({focus} / {valid} 人次)")

    alert_lines = [f"・{emo}:{'、'.join(v)}" for emo, v in alerts.items() if v]
    if alert_lines:
        lines.append("⚠️ 需要留意:")
        lines.extend(alert_lines)
    else:
        lines.append("✅ 沒有偵測到需要特別留意的情緒")

    if duration > MAX_SECONDS + 0.5:
        lines.append(f"ℹ️ 影片長 {duration:.0f} 秒,只分析前 {MAX_SECONDS} 秒")
    lines.append(f"⏱ 耗時 {elapsed:.1f} 秒")
    lines.append("(多人辨識為視覺推測,編號依位置追蹤,可能有誤)")
    if source == "cache_first":
        lines.append("(展示模式:使用先前分析結果)")
    elif source == "cache_fallback":
        lines.append("(備援:即時分析未完成,使用先前分析結果)")
    return "\n".join(lines)


async def safe_edit(msg, text):
    try:
        await msg.edit(content=text)
    except Exception:
        pass


async def handle_video(message, att, mode="single"):
    if att.size and att.size > MAX_FILE_MB * 1024 * 1024:
        await message.channel.send(f"影片太大(超過 {MAX_FILE_MB} MB),請剪短一點再傳。")
        return

    if analysis_lock.locked():
        await message.channel.send("上一支影片還在分析,這支會接著處理…")

    async with analysis_lock:
        group = mode == "group"
        limit = GROUP_DEADLINE if group else TOTAL_DEADLINE
        label = "多人學習情緒" if group else "學習情緒"
        status = await message.channel.send(
            "📥 收到影片(👥 群體模式),下載中…" if group else "📥 收到影片,下載中…"
        )
        start = time.time()
        source = "live"
        duration = 0

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, att.filename)
            await att.save(path)
            key = await asyncio.to_thread(video_key, path)
            if group:
                key += ":group"
            cache = load_cache()

            if CACHE_FIRST and key in cache:
                results = cache[key]["results"]
                source = "cache_first"
            else:
                await safe_edit(status, "🎞️ 擷取畫面中…")
                frames, duration = await asyncio.to_thread(
                    extract_frames, path, GROUP_IMG_SIZE if group else IMG_SIZE
                )
                if not frames:
                    await safe_edit(status, "❌ 無法讀取影片內容,請換一支影片或轉成 mp4 再傳。")
                    return

                await safe_edit(
                    status,
                    f"🤖 已擷取 {len(frames)} 張畫面,AI 分析{label}中(最多約 {limit} 秒)…",
                )
                try:
                    deadline = time.time() + limit
                    results = await asyncio.wait_for(
                        asyncio.to_thread(analyze, frames, deadline, mode),
                        timeout=limit + 5,
                    )
                    save_cache(key, att.filename, results, mode)
                except Exception as e:
                    print(f"分析失敗:{type(e).__name__}: {str(e)[:200]}")
                    cached = find_cache(cache, key, att.filename, mode)
                    if cached:
                        results = cached
                        source = "cache_fallback"
                    else:
                        await safe_edit(
                            status,
                            f"❌ 分析失敗:{str(e)[:200]}\n請稍後再傳一次影片。",
                        )
                        return

        await safe_edit(status, "✅ 分析完成")
        if group:
            text = build_group_reply(results, time.time() - start, source, duration)
        else:
            text = build_reply(results, time.time() - start, source, duration)
        for i in range(0, len(text), 1900):
            await message.channel.send(text[i:i + 1900])


# ===== Discord 事件 =====
@bot.event
async def on_ready():
    print(f"Logged in as {bot.user}")
    print(f"快取中有 {len(load_cache())} 支影片;CACHE_FIRST = {CACHE_FIRST}")


@bot.event
async def on_message(message):
    if message.author == bot.user:
        return

    cmd = message.content.strip().lower()
    if cmd == "!help":
        await message.channel.send(
            "📖 使用方式\n"
            f"・直接上傳影片(mp4 / mov 等),我會分析前 {MAX_SECONDS} 秒每一秒的學習情緒\n"
            "・多人影片:上傳時在訊息裡打「群體」或「多人」,會分別辨識每位學生\n"
            "・!test:檢查 AI 連線狀態\n"
            "・!help:顯示這段說明"
        )
        return
    if cmd == "!test":
        await message.channel.send("🔍 檢查中…")
        lines = await asyncio.to_thread(gemini_health_check)
        lines.append(f"💾 快取中有 {len(load_cache())} 支影片")
        await message.channel.send("\n".join(lines))
        return

    mode = "group" if any(k in message.content for k in GROUP_KEYWORDS) else "single"
    for att in message.attachments:
        if att.filename.lower().endswith(VIDEO_EXTS):
            await handle_video(message, att, mode)


bot.run(DISCORD_TOKEN)
import os
import time
import asyncio
import json
import tempfile

import cv2
import discord
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")
MAX_SECONDS = 10          # 最多分析幾秒
IMG_SIZE = 512            # 圖片最長邊像素
TIMEOUT_MS = 60000        # 單次請求逾時 60 秒
MODELS = [
    "gemini-flash-latest",        # 主模型
    "gemini-flash-lite-latest",   # 備用模型
]

# 需要在彙整中特別提醒教學者的情緒
ALERT_EMOTIONS = ["疑惑", "挫折", "無聊", "疲倦", "分心"]

PROMPT = (
    "以下是一段學習者上課或看教學影片時的每秒截圖,依序為第 0 秒、第 1 秒……"
    "請根據臉部表情、視線方向與肢體動作,判斷每一秒的學習情緒。"
    "可選情緒:專注、疑惑、無聊、疲倦、恍然大悟、挫折、分心、平靜、開心。"
    "專注:視線穩定看向前方或螢幕,表情放鬆安靜。"
    "疑惑:皺眉、歪頭、眼神遲疑、嘴角微抿。"
    "無聊:眼神放空、托腮、嘴角下垂。"
    "疲倦:打哈欠、眼皮下垂、頭歪或趴下。"
    "恍然大悟:眼睛突然睜大並微笑、點頭。"
    "挫折:皺眉、嘆氣、抓頭、表情緊繃。"
    "分心:視線離開螢幕、看手機或轉頭。"
    "若表情有皺眉、歪頭或不確定的樣子,優先判斷為疑惑,不要輕易判成平靜。"
    "若畫面中沒有人臉,emotion 填「無人臉」。"
    "reason 請用一句簡短的話說明。"
    "只回傳 JSON,格式:"
    '{"results":[{"second":0,"emotion":"疑惑","reason":"一句話原因"}]}'
)


def extract_frames(path):
    """Return a list of JPEG bytes, one per second."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(round(fps))
    frames, count = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % step == 0:
            h, w = frame.shape[:2]
            scale = IMG_SIZE / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame)
            frames.append(buf.tobytes())
            if len(frames) >= MAX_SECONDS:
                break
        count += 1
    cap.release()
    return frames


def call_gemini(model, contents):
    resp = gemini.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        ),
    )
    return json.loads(resp.text)["results"]


def analyze(frames):
    contents = [PROMPT]
    for i, img in enumerate(frames):
        contents.append(f"第 {i} 秒:")
        contents.append(types.Part.from_bytes(data=img, mime_type="image/jpeg"))

    last_err = None
    for model in MODELS:
        for attempt in range(3):
            try:
                print(f"Trying {model} (attempt {attempt + 1})")
                return call_gemini(model, contents)
            except Exception as e:
                last_err = e
                msg = str(e)
                print(f"  failed: {msg[:120]}")
                retryable = any(
                    k in msg
                    for k in ("503", "429", "UNAVAILABLE", "timed out", "Timeout", "timeout")
                )
                if retryable:
                    time.sleep(3 * (attempt + 1))
                    continue
                break  # 其他錯誤:換下一個模型
    raise last_err


def build_reply(results, elapsed):
    lines = [
        f"第 {r['second']} 秒:{r['emotion']}({r['reason']})"
        for r in results
    ]

    # 情緒統計
    counts = {}
    for r in results:
        counts[r["emotion"]] = counts.get(r["emotion"], 0) + 1
    summary = "、".join(f"{k} {v} 秒" for k, v in counts.items())

    lines.append("")
    lines.append(f"📊 統計:{summary}")

    # 需要教學者注意的時間點彙整
    alerts = []
    for emo in ALERT_EMOTIONS:
        secs = [str(r["second"]) for r in results if r["emotion"] == emo]
        if secs:
            alerts.append(f"・{emo}:第 {'、'.join(secs)} 秒")
    if alerts:
        lines.append("⚠️ 需要留意的時間點:")
        lines.extend(alerts)
    else:
        lines.append("✅ 沒有偵測到需要特別留意的情緒")

    lines.append(f"⏱ 耗時 {elapsed:.1f} 秒")
    return "\n".join(lines)


@bot.event
async def on_ready():
    print(f"Logged in as {bot.user}")


@bot.event
async def on_message(message):
    if message.author == bot.user:
        return

    for att in message.attachments:
        if not att.filename.lower().endswith(VIDEO_EXTS):
            continue

        await message.channel.send("收到影片,分析學習情緒中,請稍等(約 10~30 秒)...")
        start = time.time()

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, att.filename)
            await att.save(path)

            try:
                frames = await asyncio.to_thread(extract_frames, path)
                if not frames:
                    await message.channel.send("無法讀取影片內容。")
                    return
                results = await asyncio.to_thread(analyze, frames)
            except Exception as e:
                await message.channel.send(
                    f"分析失敗:{str(e)[:300]}\n請稍後再傳一次影片。"
                )
                return

        text = build_reply(results, time.time() - start)
        for i in range(0, len(text), 1900):
            await message.channel.send(text[i:i + 1900])


bot.run(os.getenv("DISCORD_TOKEN"))
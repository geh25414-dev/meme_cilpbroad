"""動態影音梗一鍵切片與語音／字幕對齊（Video-to-GIF Meme Radar）：
支援 YouTube / YouTube Shorts / B站 / Threads 影片連結，
自動透過 yt-dlp + imageio-ffmpeg 裁切 1.5~2.5 秒循環 GIF、將台詞字幕燒進底部，
並索引至 ChromaDB (source_type='video_gif_meme') 與 Chinese-CLIP。
"""
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from typing import Any
from urllib.parse import quote

import httpx
import imageio_ffmpeg
import yt_dlp
from bs4 import BeautifulSoup
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from clip_engine import is_clip_ready_locally, upsert_clip_image_item
from knowledge_distiller import distill_media_bytes_to_kb, get_collection, get_embedding

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_GIF_DIR = os.path.join(BASE_DIR, "meme_storage", "video_gifs")


def _load_cjk_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\kaiu.ttf",
        r"C:\Windows\Fonts\NotoSansCJKtc-Bold.otf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _parse_vtt_timestamp(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(parts[0])


def _parse_subtitle_cues(sub_path: str) -> list[tuple[float, float, str]]:
    """解析 VTT/SRT 字幕檔為 (start, end, text) 清單。"""
    if not sub_path or not os.path.isfile(sub_path):
        return []
    with open(sub_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    cues: list[tuple[float, float, str]] = []
    time_re = re.compile(
        r"(\d{1,2}:?\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{1,2}:?\d{2}:\d{2}[.,]\d{3})"
    )
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        m = time_re.search(lines[i])
        if m:
            start_s = _parse_vtt_timestamp(m.group(1))
            end_s = _parse_vtt_timestamp(m.group(2))
            i += 1
            text_parts: list[str] = []
            while i < len(lines) and lines[i].strip():
                cleaned = re.sub(r"<[^>]+>", "", lines[i]).strip()
                if cleaned and not cleaned.isdigit():
                    text_parts.append(cleaned)
                i += 1
            text = " ".join(text_parts).strip()
            if text and (end_s - start_s) >= 0.4:
                if not cues or cues[-1][2] != text:
                    cues.append((start_s, end_s, text))
        else:
            i += 1
    return cues


def _burn_subtitle_on_gif_bytes(gif_bytes: bytes, caption: str) -> bytes:
    """在記憶體中將字幕燒錄到 GIF 每一幀底部，不寫入硬碟暫存檔。"""
    clean_cap = (caption or "").strip()
    if not clean_cap:
        return gif_bytes

    with Image.open(io.BytesIO(gif_bytes)) as im:
        frames: list[Image.Image] = []
        durations: list[int] = []
        font = _load_cjk_font(size=18)

        for frame in ImageSequence.Iterator(im):
            rgba = frame.convert("RGBA")
            w, h = rgba.size
            draw = ImageDraw.Draw(rgba)
            display_txt = clean_cap[:28] + ("…" if len(clean_cap) > 28 else "")
            bbox = draw.textbbox((0, 0), display_txt, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = max(6, (w - tw) // 2)
            ty = max(4, h - th - 10)
            # 黑色描邊 + 白字
            for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2)]:
                draw.text((tx + dx, ty + dy), display_txt, font=font, fill=(0, 0, 0, 235))
            draw.text((tx, ty), display_txt, font=font, fill=(255, 255, 255, 255))
            frames.append(rgba.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
            durations.append(int(frame.info.get("duration", 80) or 80))

        if not frames:
            return gif_bytes
        out = io.BytesIO()
        frames[0].save(
            out,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        return out.getvalue()


def _extract_media_from_sjs_node(node: Any, post_code: str, found: dict[str, Any]) -> None:
    """遞迴搜尋 Threads Relay SSR JSON，精準鎖定目標 post_code 的影音與圖片欄位。"""
    if isinstance(node, dict):
        node_code = str(node.get("code") or "").strip()
        is_target = bool(post_code) and node_code == post_code
        if is_target or (not post_code and ("video_versions" in node or "image_versions2" in node)):
            v_vers = node.get("video_versions")
            if isinstance(v_vers, list) and v_vers:
                for v in v_vers:
                    if isinstance(v, dict) and str(v.get("url") or "").startswith("http"):
                        dur = float(node.get("video_duration") or v.get("duration") or 0.0)
                        found.setdefault("video_candidates", []).append((str(v["url"]), dur))
                        break
            img_v2 = node.get("image_versions2")
            if isinstance(img_v2, dict):
                cands = img_v2.get("candidates")
                if isinstance(cands, list) and cands:
                    best = max(
                        (c for c in cands if isinstance(c, dict) and str(c.get("url") or "").startswith("http")),
                        key=lambda c: int(c.get("width") or 0) * int(c.get("height") or 0),
                        default=None,
                    )
                    if best:
                        found.setdefault("image_candidates", []).append(str(best["url"]))
        for val in node.values():
            _extract_media_from_sjs_node(val, post_code, found)
    elif isinstance(node, list):
        for item in node:
            _extract_media_from_sjs_node(item, post_code, found)


def _probe_video_duration_seconds(video_url: str, ffmpeg_exe: str) -> float:
    """快速探測遠端影片時長（秒）；失敗時回傳 0.0。"""
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", video_url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=8,
        )
        stderr_txt = proc.stderr.decode("utf-8", errors="ignore")
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_txt)
        if m:
            h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return h * 3600 + mn * 60 + s
    except Exception:
        pass
    return 0.0


def resolve_threads_post_media(raw_url: str) -> dict[str, Any]:
    """從 Threads SSR JSON (data-sjs) 與 Meta 標籤精準解析貼文真實媒體，過濾 >30 秒假佔位長片。"""
    clean_url = (raw_url or "").strip().replace("threads.com", "threads.net")
    m_code = re.search(r"/post/([A-Za-z0-9_-]+)", clean_url)
    post_code = m_code.group(1) if m_code else ""

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
        "Sec-Fetch-Mode": "navigate",
    }
    with httpx.Client(headers=headers, follow_redirects=True, timeout=8.0) as client:
        resp = client.get(clean_url)
        if resp.status_code != 200:
            raise ValueError(f"無法讀取 Threads 貼文（HTTP {resp.status_code}）")
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    found: dict[str, Any] = {"video_candidates": [], "image_candidates": []}

    for script in soup.select('script[type="application/json"][data-sjs]'):
        raw_json = script.string or script.get_text()
        if not raw_json or (post_code and post_code not in raw_json):
            continue
        try:
            parsed = json.loads(raw_json)
            _extract_media_from_sjs_node(parsed, post_code, found)
        except Exception:
            continue

    og_video = ""
    og_image = ""
    for meta in soup.select("meta[property]"):
        prop = str(meta.get("property") or "").lower()
        content = str(meta.get("content") or "").strip().replace("&amp;", "&")
        if not content.startswith("http"):
            continue
        if prop in {"og:video", "og:video:secure_url"} and not og_video:
            og_video = content
        elif prop == "og:image" and not og_image:
            if not any(bad in content.lower() for bad in ["s150x150", "s100x100", "static.cdninstagram"]):
                og_image = content

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    filtered_dummy = False
    for v_url, json_dur in found["video_candidates"]:
        dur = json_dur if json_dur > 0 else _probe_video_duration_seconds(v_url, ffmpeg_exe)
        if dur > 30.0:
            filtered_dummy = True
            continue
        return {
            "status": "ok",
            "media_type": "video",
            "media_url": v_url,
            "is_animated": True,
            "duration": round(dur, 2),
            "post_code": post_code,
        }

    if og_video:
        dur = _probe_video_duration_seconds(og_video, ffmpeg_exe)
        if dur > 30.0:
            filtered_dummy = True
        else:
            return {
                "status": "ok",
                "media_type": "video",
                "media_url": og_video,
                "is_animated": True,
                "duration": round(dur, 2),
                "post_code": post_code,
            }

    for img_url in found["image_candidates"] + ([og_image] if og_image else []):
        if img_url.startswith("http"):
            return {
                "status": "ok",
                "media_type": "image",
                "media_url": img_url,
                "is_animated": False,
                "filtered_dummy_video": filtered_dummy,
                "post_code": post_code,
            }

    if filtered_dummy:
        raise ValueError("偵測到 Threads 回傳超過 30 秒的混淆假佔位影片，且找不到真實貼文圖片")
    raise ValueError("找不到該 Threads 貼文的有效圖片或短片")


def synthesize_audio_mp4_bytes(
    audio_bytes: bytes,
    title: str = "迷因音效",
    cover_bytes: bytes | None = None,
    max_duration: int = 15,
) -> bytes:
    """0.3~0.6 秒內將音效 + 封面圖（或黑底迷因標題圖）合成極小體積 H.264/AAC MP4，支援 LINE/IG/Messenger 貼上播放。"""
    if not audio_bytes:
        raise ValueError("音訊位元組為空")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="memerag_a2mp4_") as tmp_dir:
        audio_path = os.path.join(tmp_dir, "input_audio.mp3")
        cover_path = os.path.join(tmp_dir, "cover.png")
        out_path = os.path.join(tmp_dir, "output.mp4")

        with open(audio_path, "wb") as f:
            f.write(audio_bytes)

        cover_img: Image.Image | None = None
        if cover_bytes:
            try:
                cover_img = Image.open(io.BytesIO(cover_bytes)).convert("RGB").resize((480, 270))
            except Exception:
                cover_img = None

        if cover_img is None:
            cover_img = Image.new("RGB", (480, 270), color=(24, 24, 27))
            draw = ImageDraw.Draw(cover_img)
            font = _load_cjk_font(size=24)
            # 裝飾簡易聲波條
            bars = [18, 42, 68, 35, 80, 52, 90, 44, 72, 30, 58, 24]
            for i, bh in enumerate(bars):
                x = 96 + i * 24
                y0 = 105 - bh // 2
                y1 = 105 + bh // 2
                draw.rounded_rectangle([x, y0, x + 12, y1], radius=4, fill=(34, 211, 238))
            clean_title = (title or "迷因音效").strip()[:22]
            bbox = draw.textbbox((0, 0), clean_title, font=font)
            tw = bbox[2] - bbox[0]
            tx = max(12, (480 - tw) // 2)
            draw.text((tx, 185), clean_title, font=font, fill=(244, 244, 245))

        cover_img.save(cover_path, format="PNG")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-loop",
            "1",
            "-i",
            cover_path,
            "-i",
            audio_path,
            "-t",
            str(max(1, min(int(max_duration), 15))),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "12",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-shortest",
            "-movflags",
            "+faststart",
            out_path,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
        if proc.returncode != 0 or not os.path.isfile(out_path):
            err_msg = proc.stderr.decode("utf-8", errors="ignore")[-300:]
            raise RuntimeError(f"MP4 合成失敗：{err_msg}")
        with open(out_path, "rb") as f:
            return f.read()


def slice_video_url_to_gifs(
    video_url: str,
    max_clips: int = 4,
    clip_duration: float = 2.0,
) -> dict[str, Any]:
    """下載短影音並依字幕／高光時間軸切出循環 GIF，寫入 ChromaDB 與 Chinese-CLIP。"""
    clean_url = (video_url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError("請提供有效的 http/https 影片連結")

    os.makedirs(VIDEO_GIF_DIR, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    clip_duration = max(1.2, min(float(clip_duration), 3.0))
    max_clips = max(1, min(int(max_clips), 6))

    # Threads 專用防呆：先從 data-sjs / Meta 解析真實媒體，禁止抓 >30 秒假佔位長片
    if "threads.net" in clean_url.lower() or "threads.com" in clean_url.lower():
        resolved = resolve_threads_post_media(clean_url)
        if resolved.get("media_type") != "video":
            raise ValueError("該 Threads 貼文僅包含靜態圖片（已過濾假佔位影片），請改用一般存圖")
        clean_url = str(resolved["media_url"])

    with tempfile.TemporaryDirectory(prefix="memerag_v2gif_") as tmp_dir:
        out_tpl = os.path.join(tmp_dir, "video.%(ext)s")
        ydl_opts = {
            "format": "best[height<=480][ext=mp4]/best[height<=480]/best",
            "outtmpl": out_tpl,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["zh-TW", "zh-Hant", "zh", "en", "ja"],
            "subtitlesformat": "vtt/srt/best",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)

        video_title = str(info.get("title") or "動態影音梗").strip()
        total_dur = float(info.get("duration") or 12.0)
        if total_dur > 30.0 and ("threads" in clean_url.lower() or "cdninstagram" in clean_url.lower() or "fbcdn" in clean_url.lower()):
            raise ValueError("偵測到超過 30 秒的混淆佔位長片，已自動丟棄")

        video_file = ""
        sub_files: list[str] = []
        for fn in os.listdir(tmp_dir):
            full = os.path.join(tmp_dir, fn)
            low = fn.lower()
            if low.endswith((".vtt", ".srt")):
                sub_files.append(full)
            elif low.endswith((".mp4", ".webm", ".mkv", ".mov")) and not video_file:
                video_file = full

        if not video_file or not os.path.isfile(video_file):
            raise RuntimeError("無法下載該影片串流，請確認連結是否公開或受支援")

        cues: list[tuple[float, float, str]] = []
        for sf in sub_files:
            parsed = _parse_subtitle_cues(sf)
            if parsed:
                cues = parsed
                break

        segments: list[tuple[float, str]] = []
        if cues:
            step = max(1, len(cues) // max_clips)
            for idx in range(0, len(cues), step):
                s_time, _, txt = cues[idx]
                segments.append((max(0.0, s_time), txt))
                if len(segments) >= max_clips:
                    break
        else:
            usable = max(clip_duration, total_dur - clip_duration)
            interval = usable / max(1, max_clips)
            for i in range(max_clips):
                segments.append((round(i * interval, 2), video_title))

        clip_ready = is_clip_ready_locally()
        collection = get_collection()
        created_clips: list[dict[str, Any]] = []

        for idx, (start_sec, cue_text) in enumerate(segments):
            raw_gif_path = os.path.join(tmp_dir, f"clip_{idx}.gif")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-ss",
                f"{start_sec:.2f}",
                "-t",
                f"{clip_duration:.2f}",
                "-i",
                video_file,
                "-vf",
                "fps=12,scale=340:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse",
                "-loop",
                "0",
                raw_gif_path,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
            if proc.returncode != 0 or not os.path.isfile(raw_gif_path):
                continue

            with open(raw_gif_path, "rb") as f:
                raw_gif_bytes = f.read()
            if not raw_gif_bytes:
                continue

            final_gif_bytes = _burn_subtitle_on_gif_bytes(raw_gif_bytes, cue_text)
            sha = hashlib.sha256(final_gif_bytes).hexdigest()[:16]
            clip_id = f"vgif_{sha}"
            saved_path = os.path.join(VIDEO_GIF_DIR, f"{clip_id}.gif")
            with open(saved_path, "wb") as out_f:
                out_f.write(final_gif_bytes)

            distill_res = distill_media_bytes_to_kb(
                media_id=clip_id,
                image_bytes=final_gif_bytes,
                mime_type="image/gif",
                user_hint=f"{video_title} {cue_text}".strip(),
                source_type="video_gif_meme",
            )
            # 更新 local_path 与 is_animated 到 ChromaDB metadata
            try:
                existing = collection.get(ids=[clip_id], include=["metadatas", "documents"])
                if existing.get("ids"):
                    meta = dict((existing.get("metadatas") or [{}])[0] or {})
                    doc = str((existing.get("documents") or [""])[0] or "")
                    meta["local_path"] = saved_path
                    meta["is_animated"] = True
                    meta["source_url"] = clean_url
                    meta["ocr_text"] = cue_text or meta.get("ocr_text", "")
                    collection.upsert(
                        ids=[clip_id],
                        embeddings=[get_embedding(doc or cue_text or video_title)],
                        documents=[doc or f"{video_title} {cue_text}"],
                        metadatas=[meta],
                    )
            except Exception:
                pass

            if clip_ready:
                try:
                    with Image.open(io.BytesIO(final_gif_bytes)) as pil_im:
                        upsert_clip_image_item(
                            doc_id=clip_id,
                            pil_img=pil_im.convert("RGB"),
                            metadata={
                                "source_type": "video_gif_meme",
                                "local_path": saved_path,
                                "is_animated": True,
                                "canonical_name": distill_res.get("canonical_name", video_title),
                                "ocr_text": cue_text,
                            },
                            document_text=f"{video_title} {cue_text}",
                            local_only=True,
                        )
                except Exception:
                    pass

            created_clips.append(
                {
                    "media_id": clip_id,
                    "title": f"{distill_res.get('canonical_name') or video_title}",
                    "caption": cue_text,
                    "url": f"/api/local_meme/stream?path={quote(saved_path)}",
                    "local_path": saved_path,
                    "is_animated": True,
                }
            )

    return {
        "status": "ok",
        "video_title": video_title,
        "clips_count": len(created_clips),
        "clips": created_clips,
    }

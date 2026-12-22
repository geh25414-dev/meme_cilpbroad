import asyncio
import codecs
import re
from typing import Optional
from urllib.parse import quote_plus

from playwright.async_api import Browser, BrowserContext, Playwright, Route, async_playwright


def _unescape_google_url(raw: str) -> str:
    try:
        if "\\u" in raw or "\\x" in raw:
            return codecs.decode(raw, "unicode_escape")
    except Exception:
        pass
    return raw.replace(r"\/", "/")


class ResidentGoogleImagesRetriever:
    """常駐式無頭 Chromium Google Images 檢索器，攔截字型與追蹤腳本以達到極速出圖。"""

    def __init__(self) -> None:
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._lock = asyncio.Lock()

    async def _route_interceptor(self, route: Route) -> None:
        req = route.request
        rtype = req.resource_type
        url_lower = req.url.lower()
        if rtype in ("font", "stylesheet", "media"):
            await route.abort()
            return
        if any(
            tracker in url_lower
            for tracker in (
                "googletagmanager",
                "google-analytics",
                "doubleclick.net",
                "googlesyndication",
                "adservice",
            )
        ):
            await route.abort()
            return
        await route.continue_()

    async def start(self) -> None:
        async with self._lock:
            if self._browser is not None and self._context is not None:
                return

            launch_args = [
                "--disable-gpu",
                "--no-sandbox",
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
            ]
            try:
                if self._playwright is None:
                    self._playwright = await async_playwright().start()

                # 優先使用 Playwright 內建 Chromium Headless Shell（真正無視窗，絕不會出現在 Windows Alt+Tab）
                attempts = [
                    ("Playwright 內建 Chromium (Headless Shell)", {"headless": True, "args": launch_args}),
                    ("Microsoft Edge (msedge)", {"channel": "msedge", "headless": True, "args": launch_args}),
                    ("Google Chrome (chrome)", {"channel": "chrome", "headless": True, "args": launch_args}),
                ]
                launched_name = ""
                for label, kwargs in attempts:
                    try:
                        self._browser = await self._playwright.chromium.launch(**kwargs)
                        launched_name = label
                        break
                    except Exception as exc:
                        print(f"[GoogleRetriever] 嘗試啟動 {label} 失敗：{exc}")

                if self._browser is None:
                    raise RuntimeError("Edge / Chrome / Playwright Chromium 皆無法啟動")

                self._context = await self._browser.new_context(
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    ),
                    locale="zh-TW",
                    viewport={"width": 1280, "height": 900},
                )
                await self._context.route("**/*", self._route_interceptor)
                print(f"[MemeRAG] 常駐式 Playwright 瀏覽器已啟動完成（{launched_name}，已啟用資源攔截加速）")
            except Exception as exc:
                print(f"[GoogleRetriever] 警告：無法啟動瀏覽器，網頁搜圖功能暫時停用 ({exc})")
                if self._browser is not None:
                    try:
                        await self._browser.close()
                    except Exception:
                        pass
                    self._browser = None
                self._context = None
                if self._playwright is not None:
                    try:
                        await self._playwright.stop()
                    except Exception:
                        pass
                    self._playwright = None

    async def stop(self) -> None:
        async with self._lock:
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
                self._context = None
            if self._browser is not None:
                try:
                    await self._browser.close()
                except Exception:
                    pass
                self._browser = None
            if self._playwright is not None:
                try:
                    await self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None

    async def search_single(
        self,
        query: str,
        gif_only: bool = False,
        hl: str = "zh-TW",
        gl: str = "TW",
        limit: int = 12,
        source_label: str = "Google Images",
    ) -> list[dict]:
        if self._context is None:
            await self.start()
        if self._context is None:
            return []

        encoded_q = quote_plus(query.strip())
        url = f"https://www.google.com/search?tbm=isch&hl={hl}&gl={gl}&q={encoded_q}"
        if gif_only:
            url += "&tbs=itp:animated"

        page = await self._context.new_page()
        results: list[dict] = []
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=10000)
            await page.wait_for_timeout(350)
            html = await page.content()

            raw_matches = re.findall(
                r'\["(https?://[^"\\]+)",\s*(\d+),\s*(\d+)\]', html
            )
            thumb_matches = re.findall(
                r'https://encrypted-tbn0\.gstatic\.com/images\?q=tbn:[^"\\\s]+',
                html,
            )

            seen_urls: set[str] = set()
            valid_thumbs = [
                _unescape_google_url(t).strip()
                for t in thumb_matches
                if t.startswith("https://") and "data:image/" not in t.lower()
            ]
            thumb_idx = 0
            for raw_u, h_str, w_str in raw_matches:
                clean_u = _unescape_google_url(raw_u).strip()
                lower = clean_u.lower()
                if (
                    not (lower.startswith("http://") or lower.startswith("https://"))
                    or lower.startswith("data:")
                    or "data:image/" in lower
                    or "gstatic.com" in lower
                    or "google.com" in lower
                    or "googleapis.com" in lower
                    or "fbsbx.com" in lower
                ):
                    continue
                if int(h_str) < 60 or int(w_str) < 60:
                    continue
                if clean_u in seen_urls:
                    continue
                seen_urls.add(clean_u)

                thumb_u = ""
                if thumb_idx < len(valid_thumbs):
                    thumb_u = valid_thumbs[thumb_idx]
                    thumb_idx += 1

                is_anim = (
                    gif_only
                    or ".gif" in lower
                    or ".webp" in lower
                    or "tenor.com" in lower
                    or "giphy.com" in lower
                )
                # 優先使用穩定的 Google 縮圖作為網格主圖，同時保留原始高畫質 full_url 供點擊複製/懸停播放
                display_url = thumb_u if thumb_u else clean_u
                results.append(
                    {
                        "url": display_url,
                        "full_url": clean_u,
                        "thumbnail_url": thumb_u,
                        "title": query,
                        "is_animated": is_anim,
                        "source": source_label,
                        "match_reason": "",
                    }
                )
                if len(results) >= limit:
                    break
        except Exception as exc:
            print(f"[GoogleImages] 查詢 '{query}' 失敗：{exc}")
        finally:
            try:
                await page.close()
            except Exception:
                pass

        return results

    async def search_parallel(
        self,
        tasks: list[tuple[str, bool, str, str, int, str]],
        max_total: int = 12,
    ) -> list[dict]:
        """平行開啟分頁查詢多組擴展關鍵字，合併結果並依 URL 去重。"""
        if not tasks:
            return []

        coros = [
            self.search_single(
                query=q,
                gif_only=gif_only,
                hl=hl,
                gl=gl,
                limit=limit,
                source_label=src_label,
            )
            for (q, gif_only, hl, gl, limit, src_label) in tasks
        ]
        batches = await asyncio.gather(*coros, return_exceptions=True)

        merged: list[dict] = []
        seen: set[str] = set()
        for batch in batches:
            if isinstance(batch, Exception) or not isinstance(batch, list):
                continue
            for item in batch:
                u = item.get("full_url") or item.get("url", "")
                if u and u not in seen:
                    seen.add(u)
                    merged.append(item)
                if len(merged) >= max_total:
                    break
            if len(merged) >= max_total:
                break
        return merged[:max_total]

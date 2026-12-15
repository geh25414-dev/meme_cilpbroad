import argparse
import asyncio
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.async_api import async_playwright

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from knowledge_distiller import (  # noqa: E402
    _find_existing_kb_source,
    distill_text_context_to_kb,
    validate_safe_url,
)

DEFAULT_MOEGIRL_CATEGORY = (
    "https://zh.moegirl.org.cn/Category:ACG%E7%BB%8F%E5%85%B8%E5%8F%B0%E8%AF%8D"
)
NON_CONTENT_PREFIXES = (
    "category:",
    "special:",
    "file:",
    "template:",
    "help:",
    "user:",
    "talk:",
    "mediawiki:",
    "module:",
    "萌娘百科:",
    "分類:",
    "分类:",
    "特殊:",
    "文件:",
    "模板:",
)


def extract_category_links_from_html(
    html_text: str,
    base_url: str = "https://zh.moegirl.org.cn/",
) -> list[dict]:
    """從萌娘百科 Category 頁面 HTML（.mw-category 或 #mw-pages）萃取有效詞條連結。"""
    soup = BeautifulSoup(html_text, "html.parser")
    container = (
        soup.select_one(".mw-category")
        or soup.select_one("#mw-pages")
        or soup.select_one("#mw-content-text")
        or soup
    )

    items: list[dict] = []
    seen_urls: set[str] = set()

    for a in container.select("a[href]"):
        href = str(a.get("href") or "").strip()
        if (
            not href
            or href.startswith("#")
            or "index.php" in href.lower()
            or "action=edit" in href
            or "redlink=1" in href
        ):
            continue

        if not (
            href.startswith("/")
            or href.lower().startswith("https://zh.moegirl.org.cn/")
            or href.lower().startswith("http://zh.moegirl.org.cn/")
        ):
            continue

        full_url = urljoin(base_url, href)
        parsed = urlparse(full_url)
        if parsed.scheme not in ("http", "https"):
            continue
        clean_url = f"https://{parsed.netloc}{parsed.path}"

        decoded_path = unquote(parsed.path.lstrip("/"))
        lower_path = decoded_path.lower()
        if (
            not decoded_path
            or lower_path == "index.php"
            or any(lower_path.startswith(p) for p in NON_CONTENT_PREFIXES)
        ):
            continue
        if "cloudflare" in parsed.netloc.lower():
            continue

        title = a.get_text(" ", strip=True) or decoded_path
        if clean_url in seen_urls:
            continue
        seen_urls.add(clean_url)
        items.append({"title": title, "url": clean_url})

    return items


def _matches_filter(item: dict, filter_keywords: list[str]) -> bool:
    if not filter_keywords:
        return True
    blob = f"{item.get('title', '')} {unquote(item.get('url', ''))}".lower()
    return any(kw.lower() in blob for kw in filter_keywords)


async def _wait_if_cloudflare(page) -> None:
    """若偵測到 Cloudflare 人機驗證頁，提示使用者於可視化視窗中手動點擊驗證框並等待內容區出現。"""
    try:
        title = (await page.title()) or ""
    except Exception:
        title = ""
    cur_url = (page.url or "").lower()
    t_lower = title.lower()
    if (
        "just a moment" in t_lower
        or "請稍候" in title
        or "请稍候" in title
        or "attention required" in t_lower
        or "cloudflare" in cur_url
    ):
        print("\n[MoegirlCategory] 偵測到 Cloudflare 驗證頁，請在彈出的瀏覽器視窗中手動點擊 Cloudflare 驗證框...")
        await page.wait_for_selector("#mw-pages, .mw-category, #mw-content-text", timeout=180000)
        await page.wait_for_timeout(1200)
        print("[MoegirlCategory] 已通過 Cloudflare 驗證，繼續執行！")


async def _extract_entry_text_from_page(page, entry_url: str) -> tuple[str, str, str]:
    """沿用已通過驗證的 Playwright 分頁讀取詞條正文（排除導航欄與頁尾雜訊）。"""
    await page.goto(entry_url, wait_until="domcontentloaded", timeout=25000)
    await _wait_if_cloudflare(page)
    try:
        await page.wait_for_selector("#mw-content-text, article, main", timeout=10000)
    except Exception:
        pass
    await page.wait_for_timeout(800)

    data = await page.evaluate(
        """() => {
            const title = (document.querySelector('h1')?.innerText || document.title || '').trim();
            const descEl = document.querySelector('meta[name="description"], meta[property="og:description"]');
            const mainContainer = document.querySelector('#mw-content-text .mw-parser-output, #mw-content-text, article, main');
            let cleanText = '';
            if (mainContainer) {
                const clone = mainContainer.cloneNode(true);
                clone.querySelectorAll('script, style, nav, footer, aside, .navbox, .vertical-navbox, .toc, #toc, .mw-editsection, .reference, .reflist').forEach(el => el.remove());
                cleanText = (clone.innerText || clone.textContent || '').replace(/\\s+/g, ' ').trim();
            } else {
                cleanText = (document.body ? document.body.innerText : '').trim();
            }
            return {
                title,
                description: descEl ? (descEl.content || '') : '',
                bodyText: cleanText.slice(0, 3500)
            };
        }"""
    )
    return (
        str(data.get("title") or "").strip(),
        str(data.get("bodyText") or "").strip(),
        str(data.get("description") or "").strip(),
    )


async def run_moegirl_category_ingest(
    source: str,
    limit: int = 50,
    interval: float = 3.0,
    dry_run: bool = False,
    force: bool = False,
    filter_expr: str = "",
) -> None:
    filter_keywords = [k.strip() for k in filter_expr.split(",") if k.strip()] if filter_expr else []
    source_clean = (source or "").strip().strip('"').strip("'")
    is_http_url = source_clean.lower().startswith(("http://", "https://"))

    entries: list[dict] = []
    seen_urls: set[str] = set()

    if not is_http_url:
        local_path = Path(source_clean)
        if not local_path.is_file():
            raise FileNotFoundError(f"找不到本機 HTML 檔案：{local_path}")
        print(f"[MoegirlCategory] 偵測到本機 HTML 檔案：{local_path}")
        html_text = local_path.read_text(encoding="utf-8", errors="ignore")
        if not html_text.strip():
            raise ValueError(f"本機 HTML 檔案內容為空：{local_path}")
        raw_items = extract_category_links_from_html(html_text, base_url="https://zh.moegirl.org.cn/")
        for item in raw_items:
            if _matches_filter(item, filter_keywords) and item["url"] not in seen_urls:
                seen_urls.add(item["url"])
                entries.append(item)
                if limit > 0 and len(entries) >= limit:
                    break

        print(
            f"[MoegirlCategory] 從 HTML 原始解析出 {len(raw_items)} 筆詞條，套用 --filter 後剩餘 {len(entries)} 筆。"
        )
        if dry_run:
            for i, item in enumerate(entries, 1):
                print(f"  [{i}] {item['title']} ({item['url']})")
            return

    async with async_playwright() as p:
        # 使用可視化視窗（headless=False），方便使用者在遇到 Cloudflare 驗證時手動點擊確認並沿用 Session Cookie
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            locale="zh-TW",
            viewport={"width": 1280, "height": 860},
        )
        page = await context.new_page()

        try:
            if is_http_url:
                clean_url = validate_safe_url(source_clean)
                print(f"[MoegirlCategory] 正在開啟可視化瀏覽器載入分類頁：{clean_url}")
                await page.goto(clean_url, wait_until="domcontentloaded", timeout=25000)
                await _wait_if_cloudflare(page)
                try:
                    await page.wait_for_selector("#mw-pages, .mw-category, #mw-content-text", timeout=10000)
                except Exception:
                    pass
                await page.wait_for_timeout(1000)

                # 支援自動點擊「下一頁」收集多頁分類詞條
                for _page_idx in range(20):
                    html_text = await page.content()
                    page_items = extract_category_links_from_html(html_text, base_url=page.url)
                    for item in page_items:
                        if _matches_filter(item, filter_keywords) and item["url"] not in seen_urls:
                            seen_urls.add(item["url"])
                            entries.append(item)
                            if limit > 0 and len(entries) >= limit:
                                break
                    if limit > 0 and len(entries) >= limit:
                        break

                    clicked_next = False
                    for next_sel in (
                        "#mw-pages a:has-text('下一页')",
                        "#mw-pages a:has-text('下一頁')",
                        "#mw-pages a:has-text('next page')",
                    ):
                        try:
                            loc = page.locator(next_sel).first
                            if await loc.count() > 0 and await loc.is_visible():
                                await loc.click(timeout=4000)
                                clicked_next = True
                                await page.wait_for_timeout(1500)
                                await _wait_if_cloudflare(page)
                                break
                        except Exception:
                            continue
                    if not clicked_next:
                        break

                print(f"[MoegirlCategory] 共萃取 {len(entries)} 筆有效詞條連結。")
                if dry_run:
                    for i, item in enumerate(entries, 1):
                        print(f"  [{i}] {item['title']} ({item['url']})")
                    return

            ingested = 0
            skipped = 0
            failed = 0

            for idx, item in enumerate(entries, 1):
                entry_url = item["url"]
                title = item["title"]
                if not force:
                    dup_id = await asyncio.to_thread(_find_existing_kb_source, entry_url)
                    if dup_id:
                        print(f"[{idx}/{len(entries)}] {title} -> 已存在於知識庫，跳過")
                        skipped += 1
                        continue

                print(f"[{idx}/{len(entries)}] 讀取並蒸餾詞條：{title} ({entry_url})")
                try:
                    # 沿用同一個已通過 Cloudflare 驗證的瀏覽器分頁抓取內文
                    page_title, body_text, desc = await _extract_entry_text_from_page(page, entry_url)
                    if not body_text or len(body_text) < 20:
                        raise ValueError("未能擷取到有效正文內容")

                    res = await distill_text_context_to_kb(
                        title=page_title or title,
                        body_text=body_text,
                        source_url=entry_url,
                        description=desc,
                        user_id="moegirl_category",
                        force=force,
                    )
                    if res.get("status") == "skipped":
                        print("  -> 已存在於知識庫，跳過")
                        skipped += 1
                    else:
                        ingested += 1
                        print(
                            f"  -> 成功！別名：{res.get('zh_aliases', [])[:4]} | 訓練對：+{res.get('training_pairs_added', 0)}"
                        )
                except Exception as exc:
                    failed += 1
                    print(f"  -> 略過（失敗）：{exc}")

                if idx < len(entries) and interval > 0:
                    await asyncio.sleep(interval)

            print(
                f"\n[MoegirlCategory] 批次完成：成功 {ingested} 筆 | 跳過 {skipped} 筆 | 失敗 {failed} 筆"
            )
        finally:
            await browser.close()


def main():
    parser = argparse.ArgumentParser(
        description="萌娘百科 Category 分類頁批次蒸餾腳本：可視化瀏覽器通過 Cloudflare 驗證並沿用 Session 抓取內文蒸餾寫入 ChromaDB。"
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=DEFAULT_MOEGIRL_CATEGORY,
        help="萌娘百科 Category: 網址或本地儲存的分類頁 .html 檔案路徑",
    )
    parser.add_argument("--limit", type=int, default=50, help="最多處理幾筆詞條（預設 50）")
    parser.add_argument("--interval", type=float, default=3.0, help="每篇詞條請求間隔秒數（預設 3.0）")
    parser.add_argument("--filter", dest="filter_expr", default="", help="依關鍵字篩選詞條（逗號分隔，如 JOJO,海綿寶寶）")
    parser.add_argument("--dry-run", action="store_true", help="僅顯示解析出的詞條清單，不實際蒸餾")
    parser.add_argument("--force", action="store_true", help="強制重新蒸餾已存在的詞條")
    args = parser.parse_args()

    asyncio.run(
        run_moegirl_category_ingest(
            source=args.source,
            limit=args.limit,
            interval=args.interval,
            dry_run=args.dry_run,
            force=args.force,
            filter_expr=args.filter_expr,
        )
    )


if __name__ == "__main__":
    main()

"""Open the built report in Chromium and check it works. Also refreshes the README screenshot.

    uv run playwright install chromium   # once
    uv run python scripts/check_report.py
"""

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "docs" / "index.html").as_uri()


def main():
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for label, width, scheme in (("desktop", 1280, "light"), ("phone", 375, "dark")):
            page = browser.new_page(viewport={"width": width, "height": 900}, color_scheme=scheme)
            page.on("console", lambda m: m.type == "error" and errors.append(m.text))
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(PAGE)

            assert page.locator("#scores tbody tr").count() == 4, "expected one row per strategy"
            assert page.locator("#comparisons tbody tr").count() == 4
            assert page.locator("#sweep tbody tr").count() == 4
            assert page.locator("#columns section").count() == 4
            overflow = page.evaluate("document.documentElement.scrollWidth - innerWidth")
            assert overflow <= 0, f"{label}: page scrolls sideways by {overflow}px"

            before = page.locator("#claim").inner_text()
            page.select_option("#query", index=1)
            assert page.locator("#claim").inner_text() != before, "picking a query did nothing"
            page.select_option("#filter", "Dense beats BM25")
            assert page.locator("#columns li.hit").count() > 0, "no relevant paper marked"

            if label == "desktop":
                page.screenshot(path=ROOT / "docs" / "screenshot.png")
            page.screenshot(path=ROOT / "results" / f"{label}.png", full_page=True)
            page.close()
        browser.close()
    assert not errors, errors
    print("report ok: desktop and phone, light and dark, no console errors")


if __name__ == "__main__":
    main()

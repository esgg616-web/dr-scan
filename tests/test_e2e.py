"""ทดสอบหน้าเว็บจริงในเบราว์เซอร์ (Chromium แบบไม่มีหน้าจอ) ทุกครั้งที่อัปโหลดขึ้น GitHub

รันเองได้: pip install playwright && python -m playwright install chromium แล้ว pytest -q tests/test_e2e.py
ตรวจ WCAG ด้วย: npm install --prefix /tmp/axe axe-core แล้วตั้ง AXE_JS=/tmp/axe/node_modules/axe-core/axe.min.js
ภาพทดสอบสร้างขึ้นเองตอนรัน (ภาพจำลอง ไม่ใช่ภาพผู้ป่วย)
"""
import csv
import functools
import json
import http.server
import io
import os
import socket
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]


def fundus(path, seed, size=640):
    """ภาพจำลองที่หน้าตาคล้ายภาพจอประสาทตา: วงกลมสีส้มบนพื้นดำ มีเส้นเลือดและจานประสาทตา"""
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    m = size // 30
    d.ellipse((m, m, size - m, size - m), fill=(200, 95, 40))
    for _ in range(30):
        x0, y0, x1, y1 = rng.integers(size // 6, size * 5 // 6, 4)
        d.line((x0, y0, x1, y1), fill=(120, 35, 20), width=int(rng.integers(2, 6)))
    d.ellipse((size * 0.6, size * 0.42, size * 0.72, size * 0.54), fill=(250, 200, 120))
    a = np.asarray(im).astype(float)
    inside = a.sum(2) > 0
    a[inside] += rng.normal(0, 6, (inside.sum(), 3))
    Image.fromarray(np.clip(a, 0, 255).astype("uint8")).save(path)
    return str(path)


def landscape(path):
    y = np.linspace(0, 1, 400)[:, None, None]
    a = np.concatenate([np.broadcast_to(90 + 90 * y, (400, 400, 1)), np.broadcast_to(160 + 50 * y, (400, 400, 1)),
                        np.broadcast_to(230 - 110 * y, (400, 400, 1))], 2)
    Image.fromarray(a.astype("uint8")).save(path)
    return str(path)


@pytest.fixture(scope="module")
def site():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    handler.log_message = lambda *a, **k: None
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}/"
    srv.shutdown()


@pytest.fixture(scope="module")
def page(site):
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
        pg = ctx.new_page()
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.goto(site)
        pg.wait_for_function("document.getElementById('modelStatus').textContent.includes('พร้อม')", timeout=120000)
        yield pg
        browser.close()


def test_single_image(page, tmp_path):
    page.set_input_files("#fileInput", fundus(tmp_path / "a.png", 1))
    page.click("#analyzeBtn")
    page.wait_for_selector("#resultCard:not(.hidden)", timeout=60000)
    assert page.inner_text("#resultLabel").strip()
    assert page.locator("#barList .bar-row").count() == 5
    assert page.evaluate("Engine.info().integrity") == "ok"  # model.onnx ตรงกับรหัสใน model_config.json
    assert not page.errors


def test_not_fundus_is_rejected(page, tmp_path):
    page.set_input_files("#fileInput", landscape(tmp_path / "b.png"))
    page.click("#analyzeBtn")
    page.wait_for_function("document.getElementById('resultLabel').textContent.includes('ไม่ใช่ภาพจอประสาทตา')", timeout=60000)
    assert not page.errors


def test_two_eyes(page, tmp_path):
    page.click(".mode-btn[data-mode=pair]")
    for eye, seed in (("R", 2), ("L", 3)):
        with page.expect_file_chooser() as fc:
            page.click(f".eye-slot[data-eye={eye}]")
        fc.value.set_files(fundus(tmp_path / f"{eye}.png", seed))
    assert page.locator("#pairWarn").is_hidden()
    page.click("#analyzeBtn")
    page.wait_for_selector("#pairCard:not(.hidden)", timeout=60000)
    assert page.locator("#pairEyes .eye-tile").count() == 2
    page.click(".mode-btn[data-mode=single]")
    assert not page.errors


def test_batch_csv_and_truth(page, tmp_path):
    files = [fundus(tmp_path / f"img_{i}.png", 10 + i) for i in range(3)] + [landscape(tmp_path / "img_3.png")]
    page.click(".mode-btn[data-mode=batch]")
    page.set_input_files("#batchInput", files)
    page.click("#analyzeBtn")
    page.wait_for_function("document.getElementById('batchProgress').classList.contains('hidden')"
                           " && document.querySelectorAll('#batchTable tr.row').length === 4", timeout=120000)
    with page.expect_download() as dl:
        page.click("#csvBtn")
    rows = list(csv.DictReader(io.StringIO(Path(dl.value.path()).read_text(encoding="utf-8-sig"))))
    assert len(rows) == 4 and "flag" in rows[0]
    truth = tmp_path / "truth.csv"
    truth.write_text("file,grade\nimg_0.png,0\nimg_1.png,2\nimg_2.png,0\n", encoding="utf-8")
    page.set_input_files("#truthInput", str(truth))
    page.wait_for_function("document.getElementById('batchEval').textContent.includes('Quadratic Weighted Kappa')", timeout=10000)
    page.click(".mode-btn[data-mode=single]")
    assert not page.errors


def test_viewer_red_free(page, tmp_path):
    page.set_input_files("#fileInput", fundus(tmp_path / "v.png", 5))
    page.click("#analyzeBtn")
    page.wait_for_selector("#resultCard:not(.hidden)", timeout=60000)
    page.click("#viewBtn")
    page.wait_for_function("document.getElementById('viewer').open && document.getElementById('vwLoading').classList.contains('hidden')", timeout=20000)
    page.click(".vw-modes button[data-mode=redfree]")
    page.wait_for_timeout(500)
    r, g, b = page.evaluate("(() => { const c = document.getElementById('vwCanvas');"
                            " return Array.from(c.getContext('2d').getImageData(c.width / 2 | 0, c.height / 2 | 0, 1, 1).data).slice(0, 3); })()")
    assert r == g == b and r > 0
    page.keyboard.press("Escape")
    assert not page.errors


def test_display_settings_persist(page):
    page.click("#displayBtn")
    page.click("#displayDlg label:has(input[value=contrast])")
    page.click("#displayDlg label:has(input[name=text][value='3'])")
    page.keyboard.press("Escape")
    page.reload()
    assert page.evaluate("[document.documentElement.dataset.theme, document.documentElement.dataset.text]") == ["contrast", "3"]
    page.click("#displayBtn")
    page.click("#displayReset")
    page.keyboard.press("Escape")
    page.wait_for_function("document.getElementById('modelStatus').textContent.includes('พร้อม')", timeout=120000)
    assert not page.errors


AXE_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]


def axe_violations(page, include=None):
    return page.evaluate("""async (inc) => {
      const r = await axe.run(inc ? {include: [inc]} : document, {resultTypes: ['violations'], runOnly: {type: 'tag', values: %s}});
      return r.violations.map(v => v.id + ': ' + v.nodes.slice(0, 3).map(n => n.target.join(' ')).join(', '));
    }""" % AXE_TAGS, include)


def test_accessibility_wcag(page, tmp_path):
    """ตรวจมาตรฐานการเข้าถึง WCAG 2.2 ระดับ AA ด้วย axe-core ในทุกธีม (ต้องมี axe-core จาก npm)"""
    axe = Path(os.environ.get("AXE_JS", ROOT / "node_modules" / "axe-core" / "axe.min.js"))
    if not axe.exists():
        pytest.skip("ไม่มี axe-core: npm install axe-core แล้วตั้ง AXE_JS")
    page.add_script_tag(content=axe.read_text(encoding="utf-8"))
    page.set_input_files("#fileInput", fundus(tmp_path / "w.png", 7))
    page.click("#analyzeBtn")
    page.wait_for_selector("#resultCard:not(.hidden)", timeout=60000)
    page.evaluate("document.getElementById('behindBox').open = true;"
                  " document.documentElement.dataset.motion = 'reduce'")  # ไม่ให้สีที่กำลังเปลี่ยนธีมค้างครึ่งทาง
    found = {}
    for theme in ("light", "dark", "contrast"):
        page.evaluate(f"document.documentElement.dataset.theme = '{theme}'")
        page.wait_for_timeout(200)
        found[theme] = axe_violations(page)
    page.click("#displayBtn")
    found["display dialog"] = axe_violations(page, "#displayDlg")
    page.keyboard.press("Escape")
    page.click("#helpBtn")
    found["help dialog"] = axe_violations(page, "#helpDlg")
    page.keyboard.press("Escape")
    page.evaluate("delete document.documentElement.dataset.motion")
    assert not any(found.values()), found
    assert not page.errors


def test_no_missing_file_requests(page, site):
    """เปิดหน้าเว็บครั้งแรกต้องไม่มีไฟล์ที่โหลดไม่สำเร็จ (ข้อผิดพลาดสีแดงใน console)"""
    ctx = page.context.browser.new_context()
    pg = ctx.new_page()
    bad = []
    pg.on("response", lambda r: r.status >= 400 and bad.append(f"{r.status} {r.url}"))
    pg.on("console", lambda m: m.type == "error" and bad.append(m.text))
    pg.goto(site)
    pg.wait_for_function("modelReady && statsLoaded", timeout=120000)
    pg.wait_for_timeout(500)
    ctx.close()
    assert not bad, bad


def test_model_stats_file_is_used(page, site):
    """ตัวเลขในหน้า "เกี่ยวกับโมเดล" มาจาก model_stats.json เฉพาะเมื่อรหัสโมเดลตรงกับ model.onnx ที่โหลด"""
    sha = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))["model_sha256"]
    stats = {"split": "test", "n": 549, "evalSet": "ชุด test 549 รูป", "accuracy": 0.81, "qwk": 0.88, "auc": 0.93,
             "macroF1": 0.66, "cm": [[262, 5, 3, 0, 0], [3, 33, 18, 1, 0], [1, 15, 120, 9, 5], [0, 0, 11, 12, 6], [0, 5, 9, 6, 25]],
             "data": "APTOS 2019", "risk": {"threshold": 0.31, "sensitivity": {"hit": 214, "n": 224},
                                            "specificity": {"hit": 301, "n": 325}}}   # ตัวเลขสมมติ
    cfg = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
    cfg_body = json.dumps(dict(cfg, stats_file="model_stats.json"), ensure_ascii=False)
    for sha_used, source in ((sha, "file"), ("f" * 64, "embedded")):
        ctx = page.context.browser.new_context()
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        body = json.dumps(dict(stats, model_sha256=sha_used), ensure_ascii=False)
        serve = lambda b: lambda route: route.fulfill(status=200, content_type="application/json", body=b)
        ctx.route("**/model_config.json", serve(cfg_body))   # config ที่ export เขียนเมื่อมีไฟล์ตัวเลข (worker ก็ผ่าน route นี้)
        ctx.route("**/model_stats.json", serve(body))
        pg.goto(site)
        pg.wait_for_function("modelReady && statsLoaded", timeout=120000)
        pg.evaluate("document.getElementById('aboutBox').open = true")
        about = pg.inner_text("#aboutBody")
        assert pg.evaluate("MODEL_STATS.source") == source
        assert ("ชุด test 549 รูป" in about) == (source == "file")
        assert ("214 จาก 224" in about) == (source == "file")
        assert not errors
        ctx.close()

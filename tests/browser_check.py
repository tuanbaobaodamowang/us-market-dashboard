"""Offline Playwright smoke test. Run with python tests/browser_check.py [msedge]."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = "https://dashboard.test/"
QUOTE = {"price": 17.72, "pct": 1.12, "date": "2026-12-21"}
DATA = {
    "schema_version": 2,
    "quotes": {"AAPL": QUOTE, "^VIX": QUOTE, "^VIX9D": QUOTE, "^VIX3M": QUOTE,
               "^VVIX": dict(QUOTE, price=90), "^SKEW": dict(QUOTE, price=125)},
    "metrics": {
        "daily_as_of": "2026-12-21", "vix_zscore": -0.61, "vix_history_days": 60,
        "cor1m": 12.38, "dspx_vix_ratio": 2.05, "tech_below_ma20": 0,
        "spx_net_gex_b": 0, "spx_gamma_flip_dist_pct": 0, "spx_gamma_flip": 6000,
        "spx_gex_pct_1y": 65, "gex_history_days": 252, "gex_source": "Cboe SPX",
        "pc_equity_history_days": 5, "pc_total_history_days": 5, "pc_index_history_days": 5,
        "pc_equity_5dma": 0.624, "pc_total_5dma": 0.65, "pc_index_5dma": 1.03,
    },
    "treasury": {"date": "2026-12-21", "y10": 5.02, "y2": 4.86},
}


def run(browser):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    replies = [DATA]
    pending = []

    def respond(route):
        url = route.request.url
        if url == PAGE:
            route.fulfill(path=ROOT / "index.html", content_type="text/html; charset=utf-8")
        elif url.startswith(PAGE + "data.json"):
            body = replies.pop(0)
            if body == "hold":
                pending.append(route)
            elif body is None:
                route.fulfill(status=503)
            else:
                route.fulfill(json=body)
        elif "chart.js@" in url:
            route.fulfill(content_type="application/javascript", body="""
                class Chart {
                  constructor(node, config) { this.data = config.data; }
                  update() {}
                }
            """)
        else:
            route.abort()

    def content(selector):
        return page.locator("#" + selector).inner_text()

    def reset(body):
        replies.append(body)
        page.get_by_text("重置数据", exact=False).click()
        page.wait_for_function("!loading")

    def scenario(index):
        page.locator(".btn-group button").nth(index).click()

    page.route("**/*", respond)
    page.goto(PAGE)
    page.wait_for_function("!loading")
    assert not errors, errors
    assert content("v_cor1m") == "12.38" and content("v_pct") == "0.650"
    assert content("v_breadth") == "0 / 10" and content("dispGex") == "+$0.00B"
    assert "+16 bp" in content("curveDate") and content("stressScore") != "--"
    for index, stage in enumerate("一二三四", 1):
        scenario(index)
        assert "模拟" in content("dataSourceBadge")
        assert "阶段" + stage in content("regimeText"), content("regimeText")
        scenario(0)
        assert content("topVix") == "17.72" and content("v_cor1m") == "12.38"
        assert not page.locator("#priorStressLock").is_checked()
    page.locator("#in_cor1m").fill("43")
    assert "模拟" in content("dataSourceBadge") and content("v_cor1m") == "43.00"
    scenario(0)
    assert content("v_cor1m") == "12.38"

    ref = {"source": "SqueezeMetrics", "start": "2025-12-19", "as_of": "2026-12-21",
           "rank": 116, "sessions": 252, "percentile": 46.03}
    warming = dict(DATA["metrics"], gex_history_days=3, gex_reference=ref)
    reset(dict(DATA, metrics=warming))
    assert content("referenceValue") == "46.03%" and "252" in content("referencePanel")
    assert content("stressScore") == "9–29" and content("dispGexPct") == "--"
    assert "阶段一 · 全区间一致" in content("regimeText") and "参考压力 20 / 100" in content("referenceStress")
    assert content("st_r3") == "缺数据" and "3/252" in content("gexSamples")
    for source, stale in [("Cboe SPX 延迟期权链", True), ("Yahoo ^SPX 期权链 (BSM 估算)", False)]:
        provider = dict(warming, gex_source=source, spx_flip_status="estimated",
                        spx_flip_coverage_pct=99, spx_gex_stale=stale,
                        spx_last_trade_et="2026-12-22T10:04:59-05:00",
                        spx_chain_as_of_et="2026-12-22T10:05:00-05:00")
        reset(dict(DATA, metrics=provider))
        assert source in content("gexSourceTag")
        assert ("缓存沿用" in content("gexSourceTag")) == stale
        assert ("沿用最近有效快照" in content("flipNote")) == stale
        assert ("持仓量可能不全" in content("flipNote")) == ("Yahoo" in source)
        assert ("沿用缓存" in content("dataSourceBadge")) == stale
        assert "2026-12-22 10:05 ET" in content("flipNote") and "99.0%" in content("flipNote")
        assert "10:04 ET" in content("gexSourceTag")
        assert "部分指标缺失" in content("dataSourceBadge")
        assert content("stressScore") == "9–29" and "阶段一 · 全区间一致" in content("regimeText")
        assert content("dispGex") == "+$0.00B" and "6000" in content("gammaFlipPrice")
        for index, stage in enumerate("一二三四", 1):
            scenario(index)
            assert "阶段" + stage in content("regimeText")
            assert content("gexSourceTag") == "GEX 来源：模拟" and not content("flipNote")
            assert "模拟" in content("dataSourceBadge") and "缓存" not in content("dataSourceBadge")
            scenario(0)
            assert source in content("gexSourceTag") and content("stressScore") == "9–29"
            assert ("沿用最近有效快照" in content("flipNote")) == stale
        scenario(3)
    complete = dict(provider, spx_gex_stale=True, spx_gex_stale_reason="链路中断，保留原值",
                    gex_history_days=252)
    reset(dict(DATA, metrics=complete))
    assert content("dataSourceBadge") == "● 已同步 · GEX 沿用缓存"
    assert page.locator("#dataSourceBadge").get_attribute("class") == "badge-amber"
    assert "链路中断，保留原值" in content("flipNote")
    assert "BSM 估算)（缓存沿用）" in content("gexSourceTag")
    reset(DATA)
    assert content("dataSourceBadge") == "● 已同步 data.json"
    assert page.locator("#dataSourceBadge").get_attribute("class") == "badge-green"
    reset(dict(DATA, metrics=warming))
    assert "Cboe" in content("gexSourceTag") and not content("flipNote")
    assert "模拟" not in content("dataSourceBadge") and "缓存" not in content("gexSourceTag")
    page.locator("#simulateReference").click()
    assert "模拟" in content("dataSourceBadge") and "SqueezeMetrics" in content("gexSourceTag")
    assert content("stressScore") != "--" and content("dispGexPct") == "46.03%"
    scenario(0)
    assert content("dispGexPct") == "--" and content("stressScore") == "9–29"
    reset(dict(DATA, metrics=dict(warming, spx_gamma_flip_dist_pct=None, spx_gamma_flip=None,
                                  spx_flip_status="no_crossing")))
    assert content("stressScore") == "9–39" and "待确认" in content("regimeText")
    assert "未找到变号点" in content("flipNote") and content("gammaFlipPrice") == "--"
    assert "20–30" in content("referenceStress") and "待确认" in content("referenceStress")
    page.locator("#simulateReference").click()
    assert content("stressScore") == "--" and "Gamma Flip" in content("regimeText")
    scenario(0)
    for bad in (None, dict(ref, as_of="2026-12-18"), dict(ref, rank=123), dict(ref, sessions=251)):
        reset(dict(DATA, metrics=dict(warming, gex_reference=bad)))
        assert content("referenceValue") == "--"
        assert page.locator("#simulateReference").is_hidden()
        assert content("stressScore") == "9–29"
    # The third risk condition can trigger stage 3 even when the high score is <65.
    risk = dict(warming, pc_equity_5dma=0.80, pc_total_5dma=1.20, spx_gamma_flip_dist_pct=-2)
    reset(dict(DATA, metrics=risk))
    assert content("stressScore") == "16–36" and "阶段三 · 待确认" in content("regimeText")
    assert page.evaluate("""() => {
      const x = live.values;
      for (const f of [null, -5, -1.51, -1.5, 0, 5]) {
        for (const p of [null, 0, 9, 10, 50, 100]) {
          const bounds = stressBounds({...x, flip:f, gexpct:p}, 1, 0);
          const scores = [], phases = new Set();
          for (let i = -50; i <= 50; i++) for (let j = 0; j <= 100; j++) {
            const flip = f ?? i/10, pct = p ?? j;
            const score = stressScoreAt(x, flip, pct);
            scores.push(score);
            phases.add(phaseAt(score, 1 + Number(flip < -1.5 && pct < 10), 0));
          }
          if (bounds.low !== Math.min(...scores) || bounds.high !== Math.max(...scores)
              || bounds.phase !== (phases.size === 1 ? [...phases][0] : null)) return false;
        }
      }
      return true;
    }""")
    reset(dict(DATA, metrics=dict(DATA["metrics"], gex_reference=ref)))
    assert page.locator("#referencePanel").is_hidden() and content("dispGexPct") == "65%"

    scenario(3)
    incomplete = {"schema_version": 2, "quotes": {"^VIX": QUOTE},
                  "metrics": {"vix_zscore": 4, "vix_history_days": 59,
                              "spx_gex_pct_1y": 6, "gex_history_days": 2,
                              "pc_index_5dma": 1.5, "pc_index_history_days": 4}}
    reset(incomplete)
    for key in ["v_cor1m", "v_dspxr", "v_pci", "v_vixz", "v_gexpct", "dispGex",
                "stressScore", "gammaFlipPrice", "topVix3m"]:
        assert content(key) == "--", key
    assert "暂不判定" in content("regimeText") and content("st_r1") == "缺数据"
    assert "暂无数据" in content("curveDate") and "$17.72" not in content("techGrid")
    assert page.evaluate("pcChart.data.datasets[0].data") == [None] * 3
    scenario(4)
    scenario(0)
    assert content("v_cor1m") == "--" and content("v_gexpct") == "--"
    assert not page.locator("#priorStressLock").is_checked()

    scenario(3)
    reset(None)
    assert "失败" in content("dataSourceBadge") and content("topVix") == "--"
    assert content("stressScore") == "--" and "阶段三" not in content("regimeText")
    reset(dict(DATA, schema_version=1))
    assert content("v_pci") == "--" and content("dispGex") == "--"

    mixed = json.loads(json.dumps(DATA))
    mixed["quotes"]["^VIX"].update(date="2026-12-22", price=21, daily_close=18)
    mixed["quotes"]["^VIX3M"]["daily_close"] = 20
    reset(mixed)
    assert content("topVix") == "18.00" and content("v_ratio") == "0.900x"
    assert content("v_r9d") == "--"
    replies.append("hold")
    page.evaluate("void resetData()")
    page.wait_for_function("loading")
    reset(DATA)
    pending.pop().fulfill(json=incomplete)
    page.wait_for_load_state("networkidle")
    assert content("v_cor1m") == "12.38" and content("stressScore") != "--"

    replies.append("hold")
    page.evaluate("void resetData()")
    page.wait_for_function("loading")
    scenario(3)
    pending.pop().fulfill(json=incomplete)
    page.wait_for_function("!loading")
    assert "阶段三" in content("regimeText") and "模拟" in content("dataSourceBadge")
    scenario(0)
    assert content("v_cor1m") == "--"
    assert not errors, errors
    page.close()
    print("Dashboard browser checks passed")


if __name__ == "__main__":
    with sync_playwright() as playwright:
        options = {"channel": sys.argv[1]} if len(sys.argv) > 1 else {}
        if not options and sys.platform == "win32" and not Path(playwright.chromium.executable_path).exists():
            options["channel"] = "msedge"
        with playwright.chromium.launch(headless=True, **options) as browser:
            run(browser)

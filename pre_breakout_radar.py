"""급등 직전 초경량 스크리너. 이 파일 하나만으로 동작합니다.

시총 상한 없이 초대형 주도주와 Finviz 후보를 함께 채점합니다.
관심종목은 watchlist.json, 실적·기업요약 캐시는 radar_cache.db 입니다.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from plotly.subplots import make_subplots

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
except Exception:
    ET = timezone(timedelta(hours=-5))

# =============================================================================
# 1. 기본 경로 · 상수 · 코어 초대형/주도주 유니버스 (시총 상한 없음)
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
CACHE_DB = BASE_DIR / "radar_cache.db"
WATCHLIST_FILE = BASE_DIR / "watchlist.json"
_DB_LOCK = threading.Lock()

EARNINGS_TTL_SEC = 12 * 3600
PROFILE_TTL_SEC = 7 * 24 * 3600

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

CORE_MEGA_LEADERS = [
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "MU", "AMD",
    "TSM", "LLY", "JPM", "V", "MA", "UNH", "XOM", "CVX", "COST", "NFLX",
    "ORCL", "PLTR", "CRM", "NOW", "APP", "ANET", "LRCX", "KLAC", "AMAT", "ASML",
    "ARM", "MRVL", "VRT", "GE", "GEV", "CAT", "ETN", "PWR", "CEG", "VST",
    "GS", "MS", "BLK", "ISRG", "INTU", "PANW", "CRWD", "UBER", "AXON", "MELI",
]

SECTOR_ETF_MAP = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

SECTOR_KO_MAP = {
    "Technology": "기술 (IT)",
    "Financial Services": "금융",
    "Healthcare": "헬스케어",
    "Energy": "에너지",
    "Industrials": "산업재",
    "Consumer Cyclical": "경기소비재",
    "Consumer Defensive": "필수소비재",
    "Utilities": "유틸리티",
    "Basic Materials": "소재",
    "Real Estate": "부동산",
    "Communication Services": "커뮤니케이션",
}

SHOW_COLS = [
    "Ticker", "총점(100)", "시총", "섹터", "Price", "Chg_1D%",
    "수급(30)", "압축(25)", "구조(25)", "촉매(20)",
    "SAI_상태", "UDVR", "VCR", "BBW%", "52W고점비%", "어닝상태",
]


# =============================================================================
# 2. SQLite 캐시 & 관심종목(watchlist.json) 유틸
# =============================================================================
def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(CACHE_DB, timeout=30)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS kv_cache (
            ns TEXT NOT NULL,
            key TEXT NOT NULL,
            updated_ts REAL NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (ns, key)
        )
        """
    )
    return conn


def init_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        conn.commit()
        conn.close()


def cache_get(ns: str, key: str, ttl_sec: float) -> dict[str, Any] | None:
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT updated_ts, payload_json FROM kv_cache WHERE ns = ? AND key = ?",
                (ns, key.upper()),
            ).fetchone()
        finally:
            conn.close()
    if row is None or (time.time() - float(row[0])) > ttl_sec:
        return None
    try:
        payload = json.loads(row[1])
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def cache_set(ns: str, key: str, payload: dict[str, Any]) -> None:
    body = json.dumps(_jsonable(payload), ensure_ascii=False)
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO kv_cache (ns, key, updated_ts, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ns, key) DO UPDATE SET
                    updated_ts = excluded.updated_ts,
                    payload_json = excluded.payload_json
                """,
                (ns, key.upper(), time.time(), body),
            )
            conn.commit()
        finally:
            conn.close()


def load_watchlist() -> dict[str, dict[str, str]]:
    if not WATCHLIST_FILE.exists():
        return {}
    try:
        raw = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if isinstance(raw, dict):
        cleaned: dict[str, dict[str, str]] = {}
        for key, value in raw.items():
            sym = str(key).upper()
            if isinstance(value, dict):
                cleaned[sym] = {
                    "added_at": str(value.get("added_at") or ""),
                    "memo": str(value.get("memo") or ""),
                }
            else:
                cleaned[sym] = {"added_at": "", "memo": ""}
        return cleaned
    if isinstance(raw, list):
        cleaned = {}
        for item in raw:
            if isinstance(item, str) and item.strip():
                cleaned[item.strip().upper()] = {"added_at": "", "memo": ""}
            elif isinstance(item, dict) and item.get("ticker"):
                cleaned[str(item["ticker"]).upper()] = {
                    "added_at": str(item.get("added_at") or ""),
                    "memo": str(item.get("memo") or ""),
                }
        return cleaned
    return {}


def save_watchlist(wl: dict[str, dict[str, str]]) -> None:
    WATCHLIST_FILE.write_text(
        json.dumps(wl, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def format_market_cap(val: Any) -> tuple[str, str]:
    try:
        if val is None or isinstance(val, bool):
            return "N/A", "-"
        number = float(val)
    except (TypeError, ValueError):
        return "N/A", "-"
    if not np.isfinite(number) or number <= 0:
        return "N/A", "-"
    if number >= 1e12:
        return f"${number / 1e12:.2f}T", "초대형 (Mega)"
    if number >= 1e9:
        if number >= 10e9:
            tier = "대형 (Large)"
        elif number >= 2e9:
            tier = "중형 (Mid)"
        else:
            tier = "소형 (Small)"
        return f"${number / 1e9:.2f}B", tier
    if number >= 1e6:
        return f"${number / 1e6:.1f}M", "초소형 (Micro)"
    return f"${number:,.0f}", "초소형"


def _queue_brief(ticker: str) -> None:
    sym = ticker.strip().upper()
    if sym:
        st.session_state["_open_brief"] = sym


# =============================================================================
# 3. 후보 유니버스 수집 (Finviz 전 시총 + 코어 초대형주 50선)
# =============================================================================
def _scrape_finviz_tickers(filters: str, order: str, max_count: int = 40) -> list[str]:
    tickers: list[str] = []
    for start in range(1, max_count + 1, 20):
        url = f"https://finviz.com/screener.ashx?v=111&f={filters}&o={order}&r={start}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code != 200:
                break
            soup = BeautifulSoup(resp.text, "lxml")
            found = [
                a.get_text(strip=True).upper()
                for a in soup.select("a.tab-link")
                if re.fullmatch(r"[A-Z]{1,5}(?:-[A-Z])?", a.get_text(strip=True).upper())
            ]
            page_unique = list(dict.fromkeys(found))
            if not page_unique:
                break
            tickers.extend(page_unique)
            if len(page_unique) < 15:
                break
            time.sleep(0.3)
        except Exception:
            break
    return list(dict.fromkeys(tickers))[:max_count]


@st.cache_data(ttl=1800, show_spinner=False)
def build_scan_universe(include_mega_core: bool = True, custom_text: str = "") -> list[str]:
    syms: list[str] = []
    if custom_text.strip():
        custom = [
            re.sub(r"[^A-Z0-9.\-]", "", tok.upper())
            for tok in re.split(r"[\s,;]+", custom_text.strip())
            if tok.strip()
        ]
        syms.extend([item for item in custom if item])
    if include_mega_core:
        syms.extend(CORE_MEGA_LEADERS)
    syms.extend(
        _scrape_finviz_tickers(
            "cap_smallover,sh_avgvol_o300,sh_relvol_o1.5,ta_change_u3,ta_change_d2,ta_sma50_pa",
            "-relativevolume",
            max_count=40,
        )
    )
    syms.extend(
        _scrape_finviz_tickers(
            "cap_smallover,sh_avgvol_o500,ta_highlow52w_b0to15h,ta_sma50_pa",
            "-relativevolume",
            max_count=40,
        )
    )
    return list(dict.fromkeys(syms))


# =============================================================================
# 4. 섹터 ETF 상대강도 · 어닝 일정/PEAD · 기업 한글 브리핑
# =============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_sector_rs_map() -> dict[str, float]:
    """11개 미국 섹터 ETF의 최근 20거래일 SPY 대비 초과수익률(%p)."""
    etfs = ["SPY"] + list(SECTOR_ETF_MAP.values())
    try:
        raw = yf.download(etfs, period="2mo", auto_adjust=True, progress=False, threads=True)
        close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        ret20 = close_df.pct_change(20).iloc[-1] * 100.0
        spy_r = float(ret20.get("SPY", 0.0))
        return {
            sec: round(float(ret20.get(etf, spy_r)) - spy_r, 2)
            for sec, etf in SECTOR_ETF_MAP.items()
            if pd.notna(ret20.get(etf, np.nan))
        }
    except Exception:
        return {}


def _extract_first_sentences(text: str, max_sentences: int = 2) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    parts = re.split(r"(?<!\bInc)(?<!\bCorp)(?<!\bLtd)(?<!\bCo)(?<!\bU\.S)\.\s+", clean)
    selected = ". ".join(part.strip().rstrip(".") for part in parts[:max_sentences] if part.strip())
    return (selected + ".") if selected else clean[:300]


def _has_hangul(text: str) -> bool:
    return bool(re.search(r"[가-힣]", text or ""))


def _translate_ko(text: str) -> str:
    if not text:
        return "기업 개요 정보가 없습니다."
    snippet = text[:900]
    try:
        from deep_translator import GoogleTranslator

        korean = GoogleTranslator(source="en", target="ko").translate(snippet)
        if korean and _has_hangul(korean):
            return korean.strip()
    except Exception:
        pass
    try:
        from deep_translator import MyMemoryTranslator

        korean = MyMemoryTranslator(source="en-US", target="ko-KR").translate(snippet[:450])
        if korean and _has_hangul(korean):
            return korean.strip()
    except Exception:
        pass
    return text


def _pct(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return round(number * 100.0, 2)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return round(number, 2)


def fetch_company_profile(ticker: str, force_refresh: bool = False) -> dict[str, Any]:
    sym = ticker.strip().upper()
    if not force_refresh:
        cached = cache_get("profile", sym, PROFILE_TTL_SEC)
        if cached is not None:
            english = str(cached.get("summary_en") or "")
            summary = str(cached.get("summary_ko") or "")
            retry_after = float(cached.get("ko_retry_after") or 0)
            if english and not _has_hangul(summary) and time.time() >= retry_after:
                retried = _translate_ko(english)
                if _has_hangul(retried):
                    cached["summary_ko"] = retried
                    cached["ko_ok"] = True
                    cached.pop("ko_retry_after", None)
                else:
                    cached["ko_ok"] = False
                    cached["ko_retry_after"] = time.time() + 600
                cache_set("profile", sym, cached)
            return cached

    info: dict[str, Any] = {}
    try:
        info = yf.Ticker(sym).info or {}
    except Exception:
        info = {}

    is_etf = str(info.get("quoteType") or "").upper() == "ETF"
    raw_cap = info.get("totalAssets") if is_etf else info.get("marketCap")
    cap_str, cap_tier = format_market_cap(raw_cap)
    sec_en = info.get("sector") or (info.get("category") if is_etf else None) or "-"
    short_en = _extract_first_sentences(info.get("longBusinessSummary") or "", 2)
    short_ko = _translate_ko(short_en) if short_en else "제공된 기업 개요가 없습니다."
    payload = {
        "ticker": sym,
        "name": info.get("shortName") or info.get("longName") or sym,
        "is_etf": is_etf,
        "market_cap_raw": raw_cap,
        "market_cap_str": cap_str,
        "market_cap_tier": "ETF 운용자산" if is_etf else cap_tier,
        "sector_en": sec_en,
        "sector_ko": SECTOR_KO_MAP.get(sec_en, sec_en),
        "industry": info.get("industry") or ("ETF" if is_etf else "-"),
        "country": info.get("country") or "-",
        "website": info.get("website") or "",
        "summary_ko": short_ko,
        "summary_en": short_en,
        "ko_ok": _has_hangul(short_ko),
        "ko_retry_after": 0 if _has_hangul(short_ko) else time.time() + 600,
        "trailing_pe": _num(info.get("trailingPE")),
        "forward_pe": _num(info.get("forwardPE")),
        "rev_growth_pct": _pct(info.get("revenueGrowth")),
        "op_margin_pct": _pct(info.get("operatingMargins")),
        "roe_pct": _pct(info.get("returnOnEquity")),
        "short_float_pct": _pct(info.get("shortPercentOfFloat")),
        "week52_high": _num(info.get("fiftyTwoWeekHigh")),
        "week52_low": _num(info.get("fiftyTwoWeekLow")),
    }
    has_body = bool(
        info.get("shortName")
        or info.get("longName")
        or info.get("marketCap")
        or info.get("totalAssets")
        or info.get("longBusinessSummary")
    )
    if has_body:
        cache_set("profile", sym, payload)
    return payload


def fetch_earnings_status(ticker: str, force_refresh: bool = False) -> dict[str, Any]:
    sym = ticker.strip().upper()
    if not force_refresh:
        cached = cache_get("earnings", sym, EARNINGS_TTL_SEC)
        if cached is not None:
            return cached

    today_et: date = datetime.now(ET).date()
    res: dict[str, Any] = {
        "next_date": None,
        "days_to": None,
        "days_since": None,
        "last_surprise_pct": None,
        "beat_4q": "-",
        "imminent_5d": False,
        "pead_active": False,
        "tag": "➖ 일정 없음",
    }
    fetched = False
    try:
        tk = yf.Ticker(sym)
        edf = tk.get_earnings_dates(limit=10)
        next_dt: date | None = None
        last_dt: date | None = None
        surprises: list[float] = []

        if edf is not None and not edf.empty:
            idx_dt = pd.to_datetime(edf.index, utc=True).tz_convert(ET)
            edf = edf.copy()
            edf["_d"] = [ts.date() for ts in idx_dt]
            edf = edf.sort_values("_d")
            if "Reported EPS" in edf.columns:
                fut = edf[(edf["_d"] >= today_et) & edf["Reported EPS"].isna()]
            else:
                fut = edf[edf["_d"] >= today_et]
            if not fut.empty:
                next_dt = fut["_d"].iloc[0]
            if "Reported EPS" in edf.columns:
                past = edf[(edf["_d"] <= today_et) & edf["Reported EPS"].notna()].sort_values("_d", ascending=False)
                if not past.empty:
                    last_dt = past["_d"].iloc[0]
                    for _, row in past.head(4).iterrows():
                        reported, estimate = row.get("Reported EPS"), row.get("EPS Estimate")
                        if pd.notna(reported) and pd.notna(estimate) and abs(float(estimate)) >= 0.01:
                            surprises.append(
                                round(((float(reported) - float(estimate)) / abs(float(estimate))) * 100.0, 2)
                            )
                        elif pd.notna(row.get("Surprise(%)")):
                            surprises.append(round(float(row["Surprise(%)"]), 2))

        if next_dt is None:
            cal = getattr(tk, "calendar", None)
            if isinstance(cal, dict) and cal.get("Earnings Date"):
                raw_dates = cal["Earnings Date"]
                raw_dates = raw_dates if isinstance(raw_dates, (list, tuple)) else [raw_dates]
                parsed = [pd.to_datetime(item).date() for item in raw_dates if pd.to_datetime(item).date() >= today_et]
                if parsed:
                    next_dt = min(parsed)

        days_to = (next_dt - today_et).days if next_dt else None
        days_since = (today_et - last_dt).days if last_dt else None
        last_surprise = surprises[0] if surprises else None
        beat_4q = f"{sum(1 for item in surprises if item > 0)}/{len(surprises)}" if surprises else "-"
        imminent_5d = bool(days_to is not None and 0 <= days_to <= 5)
        pead_active = bool(
            days_since is not None and 1 <= days_since <= 30 and last_surprise is not None and last_surprise >= 5.0
        )
        if imminent_5d:
            tag = f"🚨 초임박 (D-{days_to})"
        elif days_to is not None and 6 <= days_to <= 14:
            tag = f"⚠️ 임박 (D-{days_to})"
        elif pead_active:
            tag = f"🚀 PEAD (D+{days_since}, {last_surprise:+.1f}%)"
        elif days_since is not None and 1 <= days_since <= 30 and last_surprise is not None and last_surprise <= -5.0:
            tag = f"📉 쇼크 (D+{days_since}, {last_surprise:+.1f}%)"
        elif days_to is not None:
            tag = f"✅ 여유 (D-{days_to})"
        else:
            tag = "➖ 미확정"
        res.update(
            {
                "next_date": next_dt.isoformat() if next_dt else None,
                "days_to": days_to,
                "days_since": days_since,
                "last_surprise_pct": last_surprise,
                "beat_4q": beat_4q,
                "imminent_5d": imminent_5d,
                "pead_active": pead_active,
                "tag": tag,
            }
        )
        fetched = True
    except Exception:
        fetched = False
    if fetched:
        cache_set("earnings", sym, res)
    return res


# =============================================================================
# 5. 핵심 4축 직교 스코어링 엔진 (적응형 SAI + VCR + 52W + 촉매)
# =============================================================================
def score_price_volume_3axes(sym: str, df: pd.DataFrame) -> dict[str, Any] | None:
    """배치 일봉만으로 축 1~3(80점)을 계산합니다."""
    if df is None or len(df) < 65:
        return None
    work = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    if len(work) < 65:
        return None

    close, high, low, volume = work["Close"], work["High"], work["Low"], work["Volume"]
    ret_1d = close.pct_change() * 100.0
    if (ret_1d.tail(252) > 150.0).any() or (ret_1d.tail(252) < -70.0).any():
        return None

    cur_close = float(close.iloc[-1])
    adv20 = float((close * volume).tail(20).mean())
    if cur_close < 10.0 or adv20 < 5_000_000:
        return None

    is_mega_liq = adv20 >= 150_000_000
    vol_thresh = 1.55 if is_mega_liq else 2.0

    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr5 = float(true_range.rolling(5).mean().iloc[-1])
    atr20 = float(true_range.rolling(20).mean().iloc[-1])
    atr_pct = (true_range.rolling(14).mean() / close) * 100.0
    vcr = round(atr5 / atr20, 2) if atr20 > 0 else 1.0

    ma20_series = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bbw = ((4.0 * std20) / ma20_series.replace(0, np.nan)).dropna()
    if len(bbw) >= 20:
        bbw_pct = round(float((bbw.tail(60) <= bbw.iloc[-1]).mean() * 100.0), 1)
    else:
        bbw_pct = 50.0

    avg_vol_prev20 = volume.shift(1).rolling(20).mean().replace(0, np.nan)
    vol_ratio = volume / avg_vol_prev20
    ibs = ((close - low) / (high - low).replace(0, np.nan)).fillna(0.5)

    sai_pts = 0.0
    sai_vr = 0.0
    sai_days_ago: int | None = None
    for idx in range(max(21, len(work) - 5), len(work)):
        ratio = float(vol_ratio.iloc[idx]) if pd.notna(vol_ratio.iloc[idx]) else 0.0
        move = float(ret_1d.iloc[idx]) if pd.notna(ret_1d.iloc[idx]) else 0.0
        atr_now = float(atr_pct.iloc[idx]) if pd.notna(atr_pct.iloc[idx]) else 2.5
        ibs_now = float(ibs.iloc[idx]) if pd.notna(ibs.iloc[idx]) else 0.5
        quiet_lim = min(3.2, max(2.5, atr_now * 0.85))
        if ratio >= vol_thresh and abs(move) <= quiet_lim and move >= -1.0 and ibs_now >= 0.55:
            if ratio >= vol_thresh * 1.4:
                points = 20.0
            elif ratio >= vol_thresh * 1.15:
                points = 16.0
            else:
                points = 12.0
            if points >= sai_pts:
                sai_pts = points
                sai_vr = round(ratio, 2)
                sai_days_ago = (len(work) - 1) - idx

    last20 = work.tail(20)
    prior = last20["Close"].shift(1).fillna(last20["Open"])
    up_vol = float(last20.loc[last20["Close"] >= prior, "Volume"].sum())
    down_vol = float(last20.loc[last20["Close"] < prior, "Volume"].sum())
    udvr = round(up_vol / max(down_vol, 1.0), 2)
    if udvr >= 1.5:
        udvr_pts = 10.0
    elif udvr >= 1.3:
        udvr_pts = 6.0
    elif udvr >= 1.15:
        udvr_pts = 3.0
    else:
        udvr_pts = 0.0
    axis1 = round(sai_pts + udvr_pts, 1)

    if vcr <= 0.78:
        vcr_pts = 15.0
    elif vcr <= 0.90:
        vcr_pts = 9.0
    elif vcr <= 1.00:
        vcr_pts = 4.0
    else:
        vcr_pts = 0.0
    if bbw_pct <= 30.0:
        bbw_pts = 10.0
    elif bbw_pct <= 45.0:
        bbw_pts = 6.0
    elif bbw_pct <= 60.0:
        bbw_pts = 3.0
    else:
        bbw_pts = 0.0
    axis2 = round(vcr_pts + bbw_pts, 1)

    high_52w = float(high.tail(252).max())
    near_52w = round((cur_close / high_52w) * 100.0, 1) if high_52w > 0 else 0.0
    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma20 = float(ma20_series.iloc[-1])
    ma20_gap = round(((cur_close / ma20) - 1.0) * 100.0, 2) if ma20 > 0 else 0.0
    if 85.0 <= near_52w <= 98.5:
        near_pts = 15.0
    elif 78.0 <= near_52w < 85.0 or near_52w > 98.5:
        near_pts = 9.0
    else:
        near_pts = 0.0
    ma50_pts = 6.0 if cur_close >= ma50 else 0.0
    ma20_pts = 4.0 if -2.0 <= ma20_gap <= 5.0 else 0.0
    axis3 = round(near_pts + ma50_pts + ma20_pts, 1)
    sai_tag = (
        f"🥷 장전 (D-{sai_days_ago}, {sai_vr:.1f}x)"
        if sai_days_ago is not None
        else f"➖ (기준 {vol_thresh:.2f}x)"
    )
    return {
        "Ticker": sym,
        "Price": round(cur_close, 2),
        "Chg_1D%": round(float(ret_1d.iloc[-1]), 2),
        "ADV20_$M": round(adv20 / 1e6, 1),
        "Base_80": round(axis1 + axis2 + axis3, 1),
        "수급(30)": axis1,
        "압축(25)": axis2,
        "구조(25)": axis3,
        "SAI_상태": sai_tag,
        "UDVR": udvr,
        "VCR": vcr,
        "BBW%": bbw_pct,
        "52W고점비%": near_52w,
        "MA20이격%": ma20_gap,
        "vol_thresh": vol_thresh,
    }


def _slice_download(raw: pd.DataFrame, sym: str) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = {str(item).upper() for item in raw.columns.get_level_values(0)}
        if sym not in level0:
            return None
        original = next(item for item in raw.columns.get_level_values(0) if str(item).upper() == sym)
        return raw[original]
    return raw


def run_full_scan(tickers: list[str], top_n_enrich: int = 35) -> pd.DataFrame:
    clean = list(dict.fromkeys(sym.strip().upper() for sym in tickers if sym and str(sym).strip()))
    if not clean:
        return pd.DataFrame()
    raw = yf.download(
        clean if len(clean) > 1 else clean[0],
        period="1y",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if not isinstance(raw, pd.DataFrame):
        return pd.DataFrame()
    base_rows: list[dict[str, Any]] = []
    for sym in clean:
        try:
            frame = _slice_download(raw, sym)
            if frame is None:
                continue
            scored = score_price_volume_3axes(sym, frame)
            if scored is not None:
                base_rows.append(scored)
        except Exception:
            continue
    if not base_rows:
        return pd.DataFrame()

    table = (
        pd.DataFrame(base_rows)
        .sort_values(["Base_80", "ADV20_$M"], ascending=[False, False])
        .head(top_n_enrich)
        .copy()
    )
    sector_rs_map = fetch_sector_rs_map()

    def _enrich(sym: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
        return sym, fetch_company_profile(sym), fetch_earnings_status(sym)

    enriched: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(_enrich, sym) for sym in table["Ticker"].tolist()]
        for future in as_completed(futures):
            try:
                sym, profile, earnings = future.result()
                enriched[sym] = (profile, earnings)
            except Exception:
                continue

    catalyst_pts: list[float] = []
    totals: list[float] = []
    caps: list[str] = []
    sectors: list[str] = []
    tags: list[str] = []
    imminent: list[bool] = []
    for _, row in table.iterrows():
        profile, earnings = enriched.get(row["Ticker"], ({}, {}))
        sector_en = profile.get("sector_en", "-")
        sector_rs = sector_rs_map.get(sector_en)
        if sector_rs is not None and sector_rs > 1.0:
            sector_pts = 10.0
        elif sector_rs is not None and sector_rs > 0.0:
            sector_pts = 6.0
        else:
            sector_pts = 0.0
        pead_pts = 10.0 if earnings.get("pead_active") else 0.0
        axis4 = round(sector_pts + pead_pts, 1)
        catalyst_pts.append(axis4)
        totals.append(round(float(row["Base_80"]) + axis4, 1))
        caps.append(str(profile.get("market_cap_str", "N/A")))
        sectors.append(str(profile.get("sector_ko", "-")))
        tags.append(str(earnings.get("tag", "➖")))
        imminent.append(bool(earnings.get("imminent_5d", False)))

    table["촉매(20)"] = catalyst_pts
    table["총점(100)"] = totals
    table["시총"] = caps
    table["섹터"] = sectors
    table["어닝상태"] = tags
    table["_imminent_5d"] = imminent
    return table.sort_values(["총점(100)", "수급(30)"], ascending=[False, False]).reset_index(drop=True)


# =============================================================================
# 6. 원클릭 기업 브리핑 팝업 (@st.dialog) & 인터랙티브 차트
# =============================================================================
def build_candle_chart(
    ticker: str,
    period: str = "6mo",
    vol_thresh: float = 1.6,
) -> tuple[go.Figure | None, float, float]:
    hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if hist is None or hist.empty or len(hist) < 5:
        return None, 0.0, 0.0
    work = hist.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    work["MA20"] = work["Close"].rolling(20).mean()
    work["MA50"] = work["Close"].rolling(50).mean()
    work["VolRatio"] = work["Volume"] / work["Volume"].shift(1).rolling(20).mean().replace(0, np.nan)
    last_close = float(work["Close"].iloc[-1])
    prev_close = float(work["Close"].iloc[-2]) if len(work) >= 2 else last_close
    change = ((last_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
    colors = [
        "#f59e0b"
        if pd.notna(row["VolRatio"]) and row["VolRatio"] >= vol_thresh
        else ("rgba(38,166,154,0.65)" if row["Close"] >= row["Open"] else "rgba(239,83,80,0.65)")
        for _, row in work.iterrows()
    ]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    fig.add_trace(
        go.Candlestick(
            x=work.index,
            open=work["Open"],
            high=work["High"],
            low=work["Low"],
            close=work["Close"],
            name=ticker,
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=work.index, y=work["MA20"], mode="lines", name="MA20", line=dict(color="#3b82f6", width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=work.index, y=work["MA50"], mode="lines", name="MA50", line=dict(color="#a855f7", width=1.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=work.index, y=work["Volume"], name=f"거래량(주황={vol_thresh:.1f}x+)", marker_color=colors),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=430,
        margin=dict(l=8, r=8, t=22, b=8),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig, round(last_close, 2), round(change, 2)


@st.dialog("📌 종목 원클릭 브리핑", width="large")
def show_briefing_dialog(ticker: str) -> None:
    sym = ticker.strip().upper()
    profile = fetch_company_profile(sym)
    earnings = fetch_earnings_status(sym)
    head, refresh = st.columns([5, 1])
    with head:
        st.subheader(f"{sym} · {profile['name']}")
        site = f" | [공식 홈페이지]({profile['website']})" if profile.get("website") else ""
        st.caption(f"{profile['sector_ko']} · {profile['industry']} · {profile['country']}{site}")
    with refresh:
        if st.button("🔄 갱신", key=f"dlg_ref_{sym}"):
            fetch_company_profile(sym, force_refresh=True)
            fetch_earnings_status(sym, force_refresh=True)
            st.session_state["_open_brief"] = sym
            st.rerun()

    period = st.radio("차트 기간", ["3mo", "6mo", "1y"], index=1, horizontal=True, key=f"dlg_per_{sym}")
    is_mega = (profile.get("market_cap_raw") or 0) >= 50e9
    fig, last_price, change = build_candle_chart(sym, period=period, vol_thresh=1.55 if is_mega else 2.0)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("현재가", f"${last_price:,.2f}", f"{change:+.2f}%")
    k2.metric("시가총액", profile["market_cap_str"], profile["market_cap_tier"])
    if profile["trailing_pe"] or profile["forward_pe"]:
        pe_text = f"{profile['trailing_pe']} / {profile['forward_pe']}"
    else:
        pe_text = "N/A"
    k3.metric("PER (Trail/Fwd)", pe_text)
    week_high = profile.get("week52_high")
    if week_high and last_price:
        off_high = f"{((last_price / float(week_high)) - 1.0) * 100.0:+.1f}%"
        high_label = f"고점 ${week_high}"
    else:
        off_high = "-"
        high_label = None
    k4.metric("52주 고점 대비", off_high, high_label)
    k5.metric("어닝 상태", earnings["tag"], f"4Q 비트 {earnings['beat_4q']}")

    st.info(f"**뭐하는 기업인가요?**\n\n{profile['summary_ko']}")
    if profile.get("summary_en"):
        with st.expander("영문 원문 보기"):
            st.write(profile["summary_en"])
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    f1, f2, f3, f4 = st.columns(4)
    f1.metric("매출 성장률(YoY)", f"{profile['rev_growth_pct']}%" if profile["rev_growth_pct"] is not None else "-")
    f2.metric("영업이익률", f"{profile['op_margin_pct']}%" if profile["op_margin_pct"] is not None else "-")
    f3.metric("ROE", f"{profile['roe_pct']}%" if profile["roe_pct"] is not None else "-")
    f4.metric("공매도 비중", f"{profile['short_float_pct']}%" if profile["short_float_pct"] is not None else "-")


# =============================================================================
# 7. Streamlit 메인 UI (단일 앱 · 2개 핵심 뷰)
# =============================================================================
def _column_config() -> dict[str, Any]:
    num = st.column_config.NumberColumn
    txt = st.column_config.TextColumn
    return {
        "총점(100)": num("총점(100)", help="4축 직교 합계: 수급(30)+압축(25)+구조(25)+촉매(20)", format="%.1f"),
        "수급(30)": num("수급(30)", help="유동성 적응형 SAI(대형주 1.55배, 중소형주 2.0배)와 20일 UDVR.", format="%.1f"),
        "압축(25)": num("압축(25)", help="VCR=ATR5/ATR20. 0.78 이하 15점, 0.90 이하 9점, 1.00 이하 4점. BBW 백분위가 낮을수록 가점.", format="%.1f"),
        "구조(25)": num("구조(25)", help="현재가/52주 고점 85~98.5%는 15점. MA50 위 6점, MA20 이격 -2%~+5% 4점.", format="%.1f"),
        "촉매(20)": num("촉매(20)", help="소속 섹터의 20일 SPY 초과수익이 1%p 초과면 10점, 0 초과면 6점. 30일 PEAD면 10점.", format="%.1f"),
        "Price": num("Price", format="$%.2f"),
        "Chg_1D%": num("Chg_1D%", format="%.2f"),
        "SAI_상태": txt("SAI_상태", help="가격이 크게 오르지 않은 날의 거래량 점화입니다."),
        "UDVR": num("UDVR", help="20일 상승일 거래량 합 / 하락일 거래량 합. 1.3 이상이면 기관 누적 쪽입니다.", format="%.2f"),
        "VCR": num("VCR", help="ATR(5)/ATR(20). 1보다 작으면 최근 변동성이 줄었습니다.", format="%.2f"),
        "BBW%": num("BBW%", help="20일 볼린저밴드 폭의 60일 백분위. 낮을수록 응축입니다.", format="%.1f"),
        "52W고점비%": num("52W고점비%", help="현재가/52주 고점(%). 85~98.5가 매물대가 얇은 구간입니다.", format="%.1f"),
        "어닝상태": txt("어닝상태", help="다음 실적 D-Day와 최근 30일 PEAD·쇼크입니다. D-5 이내는 초임박입니다."),
    }


def main() -> None:
    st.set_page_config(page_title="Pre-Breakout Radar (시총 무제한)", page_icon="🎯", layout="wide")
    init_db()
    st.title("🎯 Pre-Breakout Radar — 4축 직교 급등 전조 스크리너")
    st.caption("KIS 미연동 · 초대형주(NVDA·MU)부터 중소형주까지 시총 제한 없음 · 수급(30) + 압축(25) + 구조(25) + 촉매(20)")

    with st.sidebar:
        st.header("스캔 설정")
        include_mega = st.checkbox("초대형·주도주 50선 상시 포함 (NVDA·MU 등)", value=True)
        min_score = st.slider("최소 총점 컷 (100점 만점)", 30, 85, 55, 5)
        exclude_imm5 = st.checkbox("🚨 실적 발표 D-5 이내 종목 자동 제외", value=False)
        custom_tickers = st.text_area("추가 검사 티커 (쉼표·공백 구분)", placeholder="예: NVDA, MU, AVGO, PLTR")
        run_btn = st.button("🚀 급등 전조 스캔 실행", type="primary", width="stretch")
        st.divider()
        quick_sym = st.text_input("단일 티커 즉시 브리핑", placeholder="예: MU").strip().upper()
        if st.button("🔍 즉시 차트·기업정보 보기", width="stretch") and quick_sym:
            _queue_brief(quick_sym)

    watchlist = load_watchlist()
    tab_scan, tab_wl = st.tabs(["🔎 급등 전조 스캐너", f"⭐ 내 관심종목 ({len(watchlist)})"])

    with tab_scan:
        if run_btn:
            with st.spinner("전 시총 후보 수집 및 4축 직교 지표(수급·압축·구조·촉매) 계산 중..."):
                universe = build_scan_universe(include_mega_core=include_mega, custom_text=custom_tickers)
                st.session_state["scan_df"] = run_full_scan(universe, top_n_enrich=35)
                st.session_state["scan_note"] = f"수집 {len(universe)}종"
        scan_df = st.session_state.get("scan_df")
        if not isinstance(scan_df, pd.DataFrame) or scan_df.empty:
            st.info("좌측 사이드바의 **🚀 급등 전조 스캔 실행** 버튼을 누르면 시총 제한 없이 급등 전조 상위 종목을 추출합니다.")
        else:
            note = st.session_state.get("scan_note")
            if note:
                st.caption(str(note))
            view = scan_df.loc[scan_df["총점(100)"] >= min_score].copy()
            if exclude_imm5 and "_imminent_5d" in view.columns:
                view = view.loc[~view["_imminent_5d"].fillna(False).astype(bool)]
            present = [col for col in SHOW_COLS if col in view.columns]
            st.markdown(f"**최소 {min_score}점 통과 {len(view)}종** / 채점 상위 {len(scan_df)}종")
            st.dataframe(
                view[present],
                width="stretch",
                hide_index=True,
                column_config=_column_config(),
            )
            picks = view["Ticker"].astype(str).tolist() if "Ticker" in view.columns else []
            if picks:
                select_col, brief_col, save_col, csv_col = st.columns([2, 1.5, 1.5, 1.5])
                picked = select_col.selectbox("종목 선택", picks, label_visibility="collapsed")
                if brief_col.button("🔍 차트·기업정보", width="stretch"):
                    _queue_brief(str(picked))
                if save_col.button("⭐ 관심종목 저장", width="stretch"):
                    watchlist[str(picked)] = {
                        "added_at": datetime.now().strftime("%Y-%m-%d"),
                        "memo": watchlist.get(str(picked), {}).get("memo", ""),
                    }
                    save_watchlist(watchlist)
                    st.toast(f"{picked} 관심종목 저장 완료")
                    st.rerun()
                csv_col.download_button(
                    "📥 CSV 저장",
                    data=view[present].to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"pre_breakout_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            elif not view.empty:
                st.caption("표시할 티커 컬럼이 없습니다.")
            else:
                st.info("총점 컷을 통과한 종목이 없습니다. 최소 총점을 낮춰 보세요.")

    with tab_wl:
        if not watchlist:
            st.info("아직 저장된 관심종목이 없습니다. 스캐너에서 종목을 저장하거나 아래에서 직접 추가하세요.")
        add_left, add_right = st.columns([3, 1])
        new_text = add_left.text_input("관심종목 직접 추가", placeholder="예: NVDA, MU, GLD", label_visibility="collapsed")
        if add_right.button("➕ 추가", width="stretch") and new_text.strip():
            for token in re.split(r"[\s,;]+", new_text.strip()):
                sym = re.sub(r"[^A-Z0-9.\-]", "", token.upper())
                if sym and sym not in watchlist:
                    watchlist[sym] = {"added_at": datetime.now().strftime("%Y-%m-%d"), "memo": ""}
            save_watchlist(watchlist)
            st.rerun()
        if watchlist:
            alerts: list[str] = []
            cards: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
            for sym in list(watchlist.keys()):
                profile = fetch_company_profile(sym)
                earnings = fetch_earnings_status(sym)
                cards.append((sym, profile, earnings))
                if earnings.get("imminent_5d"):
                    alerts.append(f"{sym} ({earnings['tag']})")
            if alerts:
                st.warning("🔔 **실적 발표 초임박 관심종목 (D-5 이내):** " + ", ".join(alerts))
            for sym, profile, earnings in cards:
                with st.container(border=True):
                    c1, c2, c3, c4, c5 = st.columns([1.4, 2.2, 1.3, 1.6, 1.6])
                    c1.markdown(f"**{sym}**\n\n`{profile['market_cap_str']}`")
                    c2.markdown(f"{profile['name']}\n\n*{profile['sector_ko']}*")
                    c3.markdown(f"{earnings['tag']}\n\n4Q 비트 `{earnings['beat_4q']}`")
                    if c4.button("🔍 차트·기업정보", key=f"wl_btn_{sym}", width="stretch"):
                        _queue_brief(sym)
                    if c5.button("🗑️ 삭제", key=f"wl_del_{sym}", width="stretch"):
                        watchlist.pop(sym, None)
                        save_watchlist(watchlist)
                        st.rerun()

    pending = str(st.session_state.pop("_open_brief", "") or "")
    if pending:
        show_briefing_dialog(pending)


if __name__ == "__main__":
    main()

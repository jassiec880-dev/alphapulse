import io
import json
import time
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# 1. 個人自選股池（隨時喺呢度加減你想額外追蹤嘅股票 / ETF，格式：("代號", "名稱", "板塊")）
# ==============================================================================
CUSTOM_TICKERS = [
    ("IONQ", "IonQ", "量子計算"),
    ("RGTI", "Rigetti", "量子計算"),
    ("RKLB", "Rocket Lab", "航太軍工"),
    ("ASTS", "AST SpaceMobile", "通訊娛樂"),
    ("OKLO", "Oklo", "核能電力"),
    ("SMR", "NuScale Power", "核能電力"),
    ("SOFI", "SoFi", "金融"),
    ("HOOD", "Robinhood", "金融"),
    ("HIMS", "Hims & Hers", "醫療生技"),
    ("OKTA", "Okta", "資安"),
    ("ZS", "Zscaler", "資安"),
    ("NET", "Cloudflare", "資安"),
    ("S", "SentinelOne", "資安"),
    ("GLD", "黃金 ETF", "貴金屬"),
    ("SLV", "白銀 ETF", "貴金屬"),
    ("IBIT", "比特幣現貨 ETF", "加密資產"),
]

# 11 大板塊 ETF
SECTOR_ETFS = {
    "XLK": "科技",
    "XLV": "醫療生技",
    "XLF": "金融",
    "XLI": "工業",
    "XLE": "能源",
    "XLY": "非必需消費",
    "XLP": "必需消費",
    "XLU": "公用事業",
    "XLB": "原材料",
    "XLC": "通訊娛樂",
    "XLRE": "房地產",
}

GICS_TO_ZH = {
    "Information Technology": "科技",
    "Health Care": "醫療生技",
    "Financials": "金融",
    "Industrials": "工業",
    "Energy": "能源",
    "Consumer Discretionary": "非必需消費",
    "Consumer Staples": "必需消費",
    "Utilities": "公用事業",
    "Materials": "原材料",
    "Communication Services": "通訊娛樂",
    "Real Estate": "房地產",
}

# 若網路無法讀取成分股列表時嘅備援核心股池
FALLBACK_UNIVERSE = [
    ("NVDA", "輝達", "科技"), ("MSFT", "微軟", "科技"), ("AAPL", "蘋果", "科技"),
    ("AVGO", "博通", "科技"), ("FTNT", "飛塔", "科技"), ("PANW", "Palo Alto", "科技"),
    ("CRWD", "CrowdStrike", "科技"), ("PLTR", "Palantir", "科技"), ("APP", "AppLovin", "科技"),
    ("AMD", "超微", "科技"), ("ANET", "Arista", "科技"), ("MU", "美光", "科技"),
    ("LLY", "禮來", "醫療生技"), ("BIIB", "百健", "醫療生技"), ("UNH", "聯合健康", "醫療生技"),
    ("ISRG", "直覺外科", "醫療生技"), ("META", "Meta", "通訊娛樂"), ("GOOGL", "Alphabet", "通訊娛樂"),
    ("NFLX", "Netflix", "通訊娛樂"), ("AMZN", "亞馬遜", "非必需消費"), ("TSLA", "特斯拉", "非必需消費"),
    ("JPM", "摩根大通", "金融"), ("GS", "高盛", "金融"), ("GE", "奇異航太", "工業"),
    ("CAT", "卡特彼勒", "工業"), ("CEG", "Constellation", "公用事業"), ("VST", "Vistra", "公用事業"),
    ("XOM", "埃克森美孚", "能源"), ("COST", "好市多", "必需消費"), ("LIN", "林德", "原材料"),
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


def normalize_ticker(sym):
    return str(sym).strip().upper().replace(".", "-")


def fetch_index_constituents():
    """自動合併 個人自選股 + 標普500 + 納指100 成分股"""
    universe_map = {}

    # 1. 先放入個人自選股（優先保留自訂中文名與主題分類）
    for sym, name, sec in CUSTOM_TICKERS:
        t = normalize_ticker(sym)
        if t:
            universe_map[t] = (t, name, sec)

    sp500_count = 0
    ndx_count = 0

    # 2. 抓取標普 500 成分股
    try:
        resp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=HEADERS, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            if "Symbol" in cols and "Security" in cols and len(tbl) >= 400:
                for _, row in tbl.iterrows():
                    t = normalize_ticker(row["Symbol"])
                    if not t or t == "NAN":
                        continue
                    sp500_count += 1
                    if t not in universe_map:
                        name = str(row["Security"]).strip()
                        gics = str(row.get("GICS Sector", "")).strip()
                        sec = GICS_TO_ZH.get(gics, "標普500")
                        universe_map[t] = (t, name, sec)
                break
    except Exception as e:
        print(f"[Warning] Failed to fetch S&P 500 list: {e}")

    # 3. 抓取納指 100 成分股
    try:
        resp = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=HEADERS, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            ticker_col = "Ticker" if "Ticker" in cols else ("Symbol" if "Symbol" in cols else None)
            name_col = "Company" if "Company" in cols else ("Security" if "Security" in cols else None)
            if ticker_col and name_col and len(tbl) >= 85:
                for _, row in tbl.iterrows():
                    t = normalize_ticker(row[ticker_col])
                    if not t or t == "NAN":
                        continue
                    ndx_count += 1
                    if t not in universe_map:
                        name = str(row[name_col]).strip()
                        gics = str(row.get("GICS Sector", "")).strip()
                        sec = GICS_TO_ZH.get(gics, "納指100")
                        universe_map[t] = (t, name, sec)
                break
    except Exception as e:
        print(f"[Warning] Failed to fetch Nasdaq-100 list: {e}")

    # 若兩大指數均抓取失敗，啟用備援清單
    if sp500_count == 0 and ndx_count == 0:
        print("[Warning] Using fallback universe list.")
        for sym, name, sec in FALLBACK_UNIVERSE:
            t = normalize_ticker(sym)
            if t not in universe_map:
                universe_map[t] = (t, name, sec)

    print(f"Universe loaded -> Custom: {len(CUSTOM_TICKERS)}, S&P500: {sp500_count}, NDX100: {ndx_count}, Total unique: {len(universe_map)}")
    return list(universe_map.values())


def safe_float(val, digits=2):
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def calc_atr(df, period=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def is_ha_bullish(df):
    ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
    ha_open = np.zeros(len(df))
    ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha_close.iloc[i - 1]) / 2
    return bool(ha_close.iloc[-1] > ha_open[-1] and ha_close.iloc[-2] > ha_open[-2])


def download_in_batches(symbols, batch_size=120):
    """分批下載歷史行情，避免一次請求過大觸發 Yahoo Finance 限速"""
    data_dict = {}
    unique_syms = list(dict.fromkeys(symbols))
    total = len(unique_syms)

    for start in range(0, total, batch_size):
        batch = unique_syms[start:start + batch_size]
        print(f"Downloading batch {start + 1}-{min(start + batch_size, total)} of {total}...")
        try:
            raw = yf.download(
                tickers=batch,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                for sym in batch:
                    if sym in lvl0:
                        df = raw[sym].dropna(subset=["Open", "High", "Low", "Close"]).copy()
                        if len(df) >= 65:
                            data_dict[sym] = df
            elif len(batch) == 1:
                df = raw.dropna(subset=["Open", "High", "Low", "Close"]).copy()
                if len(df) >= 65:
                    data_dict[batch[0]] = df
        except Exception as e:
            print(f"[Warning] Batch download error ({batch[0]}...): {e}")

        if start + batch_size < total:
            time.sleep(1.2)

    return data_dict


def detect_session(market_date):
    """判斷目前是否為美股常規盤中時段，若是則按時間比例推算全日成交量倍數"""
    try:
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now_et = datetime.now(timezone(timedelta(hours=-5)))

    today_et = now_et.strftime("%Y-%m-%d")
    now_mins = now_et.hour * 60 + now_et.minute
    open_mins = 9 * 60 + 30   # 09:30 ET
    close_mins = 16 * 60      # 16:00 ET（全日共 390 分鐘）

    if market_date == today_et and open_mins < now_mins < close_mins:
        elapsed_mins = max(15, now_mins - open_mins)
        vol_multiplier = 390.0 / elapsed_mins
        return "intraday", f"尾盤預覽（預估量比 ×{vol_multiplier:.2f}）", vol_multiplier

    return "closed", "盤後定案", 1.0


def main():
    universe = fetch_index_constituents()
    custom_set = {normalize_ticker(u[0]) for u in CUSTOM_TICKERS}

    all_symbols = ["SPY"] + list(SECTOR_ETFS.keys()) + [u[0] for u in universe]
    data_map = download_in_batches(all_symbols, batch_size=120)

    spy_df = data_map.get("SPY")
    if spy_df is None:
        raise RuntimeError("Failed to download SPY benchmark data.")

    spy_close = spy_df["Close"]
    market_date = spy_df.index[-1].strftime("%Y-%m-%d")
    session_mode, session_label, vol_multiplier = detect_session(market_date)
    print(f"Market date: {market_date} | Mode: {session_mode} | Vol multiplier: {vol_multiplier:.3f}")

    spy_r20 = (spy_close.iloc[-1] / spy_close.iloc[-21] - 1) * 100
    spy_r60 = (spy_close.iloc[-1] / spy_close.iloc[-61] - 1) * 100
    spy_r120 = (spy_close.iloc[-1] / spy_close.iloc[-min(121, len(spy_close))] - 1) * 100

    benchmark = {
        "symbol": "SPY",
        "price": safe_float(spy_close.iloc[-1]),
        "chg1d": safe_float((spy_close.iloc[-1] / spy_close.iloc[-2] - 1) * 100),
        "chg5d": safe_float((spy_close.iloc[-1] / spy_close.iloc[-6] - 1) * 100),
        "chg20d": safe_float(spy_r20),
    }

    # 計算 11 大板塊輪動
    sector_rows = []
    for etf, sec_name in SECTOR_ETFS.items():
        df = data_map.get(etf)
        if df is None:
            continue
        c = df["Close"]
        r5 = (c.iloc[-1] / c.iloc[-6] - 1) * 100
        r20 = (c.iloc[-1] / c.iloc[-21] - 1) * 100
        r60 = (c.iloc[-1] / c.iloc[-61] - 1) * 100
        rel_score = (r20 - spy_r20) * 0.5 + (r60 - spy_r60) * 0.5
        sector_rows.append({
            "etf": etf, "name": sec_name, "price": safe_float(c.iloc[-1]),
            "chg5d": safe_float(r5), "chg20d": safe_float(r20), "_raw_rs": rel_score
        })

    if sector_rows:
        scores = pd.Series([r["_raw_rs"] for r in sector_rows])
        ranks = (scores.rank(pct=True) * 99).round().astype(int)
        for idx, r in enumerate(sector_rows):
            r["rs"] = int(ranks.iloc[idx])
            del r["_raw_rs"]
        sector_rows.sort(key=lambda x: x["rs"], reverse=True)

    # 計算全股池個股指標
    temp_stocks = []
    for symbol, name, sector in universe:
        df = data_map.get(symbol)
        if df is None:
            continue
        c = df["Close"]
        v = df["Volume"]
        price = float(c.iloc[-1])
        if price <= 0:
            continue

        avg_vol = float(v.iloc[-21:-1].mean()) if len(v) > 21 else float(v.mean())
        # 非自選股剔除日均成交額低於 500 萬美元嘅異常冷門標的
        if symbol not in custom_set and (avg_vol * price) < 5_000_000:
            continue

        ema20 = c.ewm(span=20, adjust=False).mean()
        ema60 = c.ewm(span=60, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        atr14 = calc_atr(df, 14)

        chg1d = (price / float(c.iloc[-2]) - 1) * 100
        chg5d = (price / float(c.iloc[-6]) - 1) * 100
        r20 = (price / float(c.iloc[-21]) - 1) * 100
        r60 = (price / float(c.iloc[-61]) - 1) * 100
        r120 = (price / float(c.iloc[-min(121, len(c))]) - 1) * 100
        raw_rs = (r20 - spy_r20) * 0.4 + (r60 - spy_r60) * 0.4 + (r120 - spy_r120) * 0.2

        projected_vol = float(v.iloc[-1]) * vol_multiplier
        vol_ratio = projected_vol / avg_vol if avg_vol > 0 else 1.0

        e20, e60, e200 = float(ema20.iloc[-1]), float(ema60.iloc[-1]), float(ema200.iloc[-1])
        atr_val = float(atr14.iloc[-1]) if np.isfinite(atr14.iloc[-1]) else price * 0.03
        ha_bull = is_ha_bullish(df.tail(30))

        # 結構止損（取 2xATR 與近 10 日低點較高者，限制在 3%~12% 內）
        recent_low = float(df["Low"].iloc[-10:].min()) * 0.99
        stop_loss = max(price - 2.0 * atr_val, recent_low)
        stop_loss = min(stop_loss, price * 0.97)
        stop_loss = max(stop_loss, price * 0.88)
        risk = max(price - stop_loss, price * 0.01)
        target1 = price + 2.0 * risk

        entry_low = max(e20, price - 0.5 * atr_val)
        entry_high = price + 0.35 * atr_val

        # 最近 65 根 K 線供互動圖表繪製
        tail = df.tail(65)
        candles = []
        for dt, row in tail.iterrows():
            candles.append({
                "time": dt.strftime("%Y-%m-%d"),
                "open": safe_float(row["Open"]),
                "high": safe_float(row["High"]),
                "low": safe_float(row["Low"]),
                "close": safe_float(row["Close"]),
                "ema20": safe_float(ema20.loc[dt]),
                "ema60": safe_float(ema60.loc[dt]),
                "ema200": safe_float(ema200.loc[dt]),
            })

        temp_stocks.append({
            "symbol": symbol,
            "name": f"★ {name}" if symbol in custom_set else name,
            "sector": sector,
            "price": safe_float(price), "chg1d": safe_float(chg1d), "chg5d": safe_float(chg5d),
            "volRatio": safe_float(vol_ratio), "haBullish": ha_bull,
            "ema20": safe_float(e20), "ema60": safe_float(e60), "ema200": safe_float(e200),
            "entryLow": safe_float(entry_low), "entryHigh": safe_float(entry_high),
            "stopLoss": safe_float(stop_loss), "target1": safe_float(target1),
            "candles": candles, "_raw_rs": raw_rs,
        })

    # 計算全股池 RS 百分位並判定四種燈號
    rs_series = pd.Series([s["_raw_rs"] for s in temp_stocks])
    rs_ranks = (rs_series.rank(pct=True) * 99).round().astype(int)
    vol_word = "預估量比" if session_mode == "intraday" else "量比"

    final_stocks = []
    for idx, s in enumerate(temp_stocks):
        rs = int(rs_ranks.iloc[idx])
        s["rs"] = rs
        p, e20, e60, e200 = s["price"], s["ema20"], s["ema60"], s["ema200"]
        dist_e20 = (p - e20) / e20 * 100

        # 520 隻大股池下，買進門檻設為 RS >= 75（前 25% 強勢領頭羊）
        if p > e20 > e60 and p > e200 and rs >= 75 and dist_e20 <= 18:
            s["signal"] = "buy"
            s["reason"] = f"均線多頭排列＋RS {rs} 領跑大盤" + ("＋平均K線轉強" if s["haBullish"] else "")
        elif p > e20 and (e20 <= e60 or p > e200 * 0.98) and (s["chg5d"] > 2 or s["volRatio"] >= 1.2):
            s["signal"] = "bottom"
            s["reason"] = f"站回 EMA20 轉強（5日 {s['chg5d']:+.1f}%，{vol_word} {s['volRatio']}x），留意底部反轉突破"
        elif p >= e60 or rs >= 55:
            s["signal"] = "watch"
            s["reason"] = "中期結構仍穩或動能消化中，等待放量突破訊號"
        else:
            s["signal"] = "avoid"
            s["reason"] = "跌破主要均線且相對強度偏弱，暫時避開"

        del s["_raw_rs"]
        del s["chg5d"]
        final_stocks.append(s)

    order = {"buy": 0, "bottom": 1, "watch": 2, "avoid": 3}
    final_stocks.sort(key=lambda x: (order[x["signal"]], -x["rs"]))

    hkt = timezone(timedelta(hours=8))
    payload = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "market_date": market_date,
        "session_mode": session_mode,
        "session_label": session_label,
        "vol_multiplier": round(vol_multiplier, 3),
        "benchmark": benchmark,
        "sectors": sector_rows,
        "stocks": final_stocks,
    }

    with open("signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    print(f"Successfully generated signals.json ({len(final_stocks)} stocks) for {market_date}.")


if __name__ == "__main__":
    main()

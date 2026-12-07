import json
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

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

# 追蹤股池（可隨時自行增減）
UNIVERSE = [
    ("FTNT", "飛塔", "科技"), ("PANW", "Palo Alto", "科技"), ("CRWD", "CrowdStrike", "科技"),
    ("OKTA", "Okta", "科技"), ("NVDA", "輝達", "科技"), ("AVGO", "博通", "科技"),
    ("AMD", "超微", "科技"), ("ANET", "Arista", "科技"), ("MSFT", "微軟", "科技"),
    ("AAPL", "蘋果", "科技"), ("PLTR", "Palantir", "科技"), ("APP", "AppLovin", "科技"),
    ("MU", "美光", "科技"), ("IONQ", "IonQ", "科技"), ("BOX", "Box", "科技"),
    ("BIIB", "百健", "醫療生技"), ("LLY", "禮來", "醫療生技"), ("UNH", "聯合健康", "醫療生技"),
    ("WAT", "沃特世", "醫療生技"), ("CRL", "Charles River", "醫療生技"), ("GMAB", "Genmab", "醫療生技"),
    ("ISRG", "直覺外科", "醫療生技"), ("VRTX", "福泰製藥", "醫療生技"),
    ("LYV", "Live Nation", "通訊娛樂"), ("META", "Meta", "通訊娛樂"), ("GOOGL", "Alphabet", "通訊娛樂"),
    ("NFLX", "Netflix", "通訊娛樂"), ("SPOT", "Spotify", "通訊娛樂"),
    ("IR", "英格索蘭", "工業"), ("EXPD", "康捷國際", "工業"), ("CAT", "卡特彼勒", "工業"),
    ("GE", "奇異航太", "工業"), ("UBER", "Uber", "工業"), ("AXON", "Axon", "工業"),
    ("TSLA", "特斯拉", "非必需消費"), ("AMZN", "亞馬遜", "非必需消費"), ("HD", "家得寶", "非必需消費"),
    ("COST", "好市多", "必需消費"), ("WMT", "沃爾瑪", "必需消費"),
    ("AEP", "美國電力", "公用事業"), ("CEG", "Constellation", "公用事業"), ("VST", "Vistra", "公用事業"),
    ("LIN", "林德", "原材料"), ("FCX", "自由港", "原材料"),
    ("AJG", "Arthur J. Gallagher", "金融"), ("JPM", "摩根大通", "金融"), ("GS", "高盛", "金融"),
    ("COIN", "Coinbase", "金融"), ("XOM", "埃克森美孚", "能源"), ("SLB", "斯倫貝謝", "能源"),
]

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

def get_ticker_df(raw_data, symbol):
    if isinstance(raw_data.columns, pd.MultiIndex):
        if symbol not in raw_data.columns.get_level_values(0):
            return None
        df = raw_data[symbol].dropna(subset=["Open", "High", "Low", "Close"]).copy()
    else:
        df = raw_data.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    return df if len(df) >= 65 else None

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
    all_symbols = ["SPY"] + list(SECTOR_ETFS.keys()) + [u[0] for u in UNIVERSE]
    print(f"Downloading data for {len(all_symbols)} tickers...")
    raw = yf.download(
        tickers=all_symbols,
        period="15mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )

    spy_df = get_ticker_df(raw, "SPY")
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

    # 計算板塊輪動
    sector_rows = []
    for etf, sec_name in SECTOR_ETFS.items():
        df = get_ticker_df(raw, etf)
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

    # 計算個股指標
    temp_stocks = []
    for symbol, name, sector in UNIVERSE:
        df = get_ticker_df(raw, symbol)
        if df is None:
            continue
        c = df["Close"]
        v = df["Volume"]
        ema20 = c.ewm(span=20, adjust=False).mean()
        ema60 = c.ewm(span=60, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        atr14 = calc_atr(df, 14)

        price = float(c.iloc[-1])
        chg1d = (price / float(c.iloc[-2]) - 1) * 100
        chg5d = (price / float(c.iloc[-6]) - 1) * 100
        r20 = (price / float(c.iloc[-21]) - 1) * 100
        r60 = (price / float(c.iloc[-61]) - 1) * 100
        r120 = (price / float(c.iloc[-min(121, len(c))]) - 1) * 100
        raw_rs = (r20 - spy_r20) * 0.4 + (r60 - spy_r60) * 0.4 + (r120 - spy_r120) * 0.2

        avg_vol = float(v.iloc[-21:-1].mean()) if len(v) > 21 else float(v.mean())
        projected_vol = float(v.iloc[-1]) * vol_multiplier
        vol_ratio = projected_vol / avg_vol if avg_vol > 0 else 1.0

        e20, e60, e200 = float(ema20.iloc[-1]), float(ema60.iloc[-1]), float(ema200.iloc[-1])
        atr_val = float(atr14.iloc[-1]) if np.isfinite(atr14.iloc[-1]) else price * 0.03
        ha_bull = is_ha_bullish(df.tail(30))

        # 結構止損（取 2xATR 與近 10 日低點較高者，並限制在 3%~12% 內）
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
            "symbol": symbol, "name": name, "sector": sector,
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

        if p > e20 > e60 and p > e200 and rs >= 65 and dist_e20 <= 18:
            s["signal"] = "buy"
            s["reason"] = f"均線多頭排列＋RS {rs} 領跑大盤" + ("＋平均K線轉強" if s["haBullish"] else "")
        elif p > e20 and (e20 <= e60 or p > e200 * 0.98) and (s["chg5d"] > 2 or s["volRatio"] >= 1.2):
            s["signal"] = "bottom"
            s["reason"] = f"站回 EMA20 轉強（5日 {s['chg5d']:+.1f}%，{vol_word} {s['volRatio']}x），留意底部反轉突破"
        elif p >= e60 or rs >= 50:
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
        json.dump(payload, f, ensure_ascii=False, allow_nan=False)
    print(f"Successfully generated signals.json ({len(final_stocks)} stocks) for {market_date}.")

if __name__ == "__main__":
    main()

import os
import re
import time
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
import yfinance as yf
import lightgbm as lgb
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import accuracy_score, mean_absolute_error

st.set_page_config(page_title="رادار السعر العادل للذهب - مصر", page_icon="🪙", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 3.2rem !important; padding-bottom: 2rem !important; }
    h1 { line-height: 1.45 !important; padding-top: 0.4rem !important; font-size: 1.85rem !important; }
    .main { direction: rtl; text-align: right; }
    div[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }
    .hero-verdict { padding: 18px 20px; border-radius: 12px; font-size: 1.2rem; font-weight: 700; margin: 12px 0 18px 0; text-align: center; line-height: 1.6; }
    .disclaimer-box { padding: 10px 14px; border-radius: 8px; background-color: #f8f9fa; color: #495057; font-size: 0.86rem; border-right: 4px solid #6c757d; margin-bottom: 12px; }
</style>
""", unsafe_allow_html=True)

MODEL_CACHE_PATH = "gold_v6_bundle.joblib"
LOCAL_HISTORY_CSV = "egypt_gold_log.csv"
FORWARD_TEST_CSV = "forward_test_log.csv"


# ==============================================================================
# 1. سحب أسعار مصر اللحظية + تسجيل نظيف (مرة واحدة يومياً للسعر الحقيقي فقط)
# ==============================================================================
@st.cache_data(ttl=900)
def fetch_live_egypt_rates():
    usd_egp = 53.92
    gold_21k = None
    status = []

    try:
        r = requests.get("https://open.er-api.com/v6/latest/USD", timeout=6)
        if r.status_code == 200:
            usd_egp = round(float(r.json()["rates"]["EGP"]), 2)
            status.append("الدولار: أونلاين ✅")
    except Exception:
        status.append("الدولار: يدوي ⚠️")

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get("https://market.isagha.com/prices", headers=headers, timeout=8)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            match = re.search(r"عيار\s*21\s*[^\d]{0,15}(\d{4,5}(?:\.\d+)?)", soup.get_text(" ", strip=True))
            if match:
                gold_21k = float(match.group(1))
                status.append("الصاغة: iSagha لحظي ✅")
    except Exception:
        pass

    if gold_21k is None:
        status.append("الصاغة: إدخال يدوي ⌨️")

    return usd_egp, gold_21k, " | ".join(status)


def log_daily_market_snapshot(ounce_usd, usd_egp, market_21k, fair_21k, gap_pct, implied_usd):
    today_str = datetime.now().strftime("%Y-%m-%d")
    new_row = pd.DataFrame([{
        "Date": today_str,
        "Ounce_USD": round(ounce_usd, 2),
        "Bank_USD_EGP": round(usd_egp, 2),
        "Market_21k_EGP": round(market_21k, 0),
        "Fair_21k_EGP": round(fair_21k, 0),
        "Gap_Pct": round(gap_pct, 2),
        "Implied_USD_EGP": round(implied_usd, 2)
    }])

    if os.path.exists(LOCAL_HISTORY_CSV):
        old_df = pd.read_csv(LOCAL_HISTORY_CSV)
        if "Date" not in old_df.columns and "Timestamp" in old_df.columns:
            old_df["Date"] = old_df["Timestamp"].astype(str).str[:10]
        if today_str in old_df["Date"].astype(str).values:
            old_df.loc[old_df["Date"].astype(str) == today_str, new_row.columns] = new_row.values[0]
            old_df.to_csv(LOCAL_HISTORY_CSV, index=False)
        else:
            pd.concat([old_df[new_row.columns], new_row], ignore_index=True).to_csv(LOCAL_HISTORY_CSV, index=False)
    else:
        new_row.to_csv(LOCAL_HISTORY_CSV, index=False)


# ==============================================================================
# 2. سجل التقييم الحي (Live Forward-Test Scoreboard)
# ==============================================================================
def update_forward_test_log(bundle, df_prices=None):
    issue_date = bundle["last_updated"]
    target_dt = (pd.to_datetime(issue_date) + pd.Timedelta(days=14)).strftime("%Y-%m-%d")

    new_entry = pd.DataFrame([{
        "Issue_Date": issue_date,
        "Target_Date": target_dt,
        "Start_Ounce": round(bundle["current_ounce"], 2),
        "Band_Low": round(bundle["band_low"], 2),
        "Band_High": round(bundle["band_high"], 2),
        "Prob_Up": round(bundle["prob_up"], 1),
        "Actual_Ounce": np.nan,
        "Hit_Band": "قيد الانتظار ⏳"
    }])

    if os.path.exists(FORWARD_TEST_CSV):
        ft_df = pd.read_csv(FORWARD_TEST_CSV)
        if issue_date not in ft_df["Issue_Date"].astype(str).values:
            ft_df = pd.concat([ft_df, new_entry], ignore_index=True)
    else:
        ft_df = new_entry

    # تقييم التوقعات التي انتهت مدتها تلقائياً إذا توفرت بيانات الأسعار
    if df_prices is not None and not df_prices.empty:
        for idx, row in ft_df.iterrows():
            if pd.isna(row["Actual_Ounce"]):
                t_date = pd.to_datetime(row["Target_Date"])
                future_slice = df_prices[df_prices.index >= t_date]
                if not future_slice.empty:
                    actual_val = float(future_slice["Gold"].iloc[0])
                    ft_df.at[idx, "Actual_Ounce"] = round(actual_val, 2)
                    is_inside = (actual_val >= row["Band_Low"]) and (actual_val <= row["Band_High"])
                    ft_df.at[idx, "Hit_Band"] = "داخل النطاق ✅" if is_inside else "خارج النطاق ❌"

    ft_df.to_csv(FORWARD_TEST_CSV, index=False)
    return ft_df


# ==============================================================================
# 3. تدريب النموذج (مع إضافة الفضة SI=F كمؤشر اقتصادي إضافي)
# ==============================================================================
def train_and_save_bundle(horizon=10):
    tickers = {
        "Gold": "GC=F", "Silver": "SI=F", "DXY": "DX-Y.NYB",
        "US10Y": "^TNX", "TIP": "TIP", "GDX": "GDX",
        "SP500": "^GSPC", "VIX": "^VIX"
    }
    series_dict = {}
    for name, symbol in tickers.items():
        for _ in range(3):
            try:
                df_t = yf.download(symbol, start="2010-01-01", progress=False, timeout=20)
                if not df_t.empty:
                    col = df_t["Close"].iloc[:, 0] if isinstance(df_t["Close"], pd.DataFrame) else df_t["Close"]
                    series_dict[name] = col
                    break
            except Exception:
                time.sleep(1.5)

    df = pd.DataFrame(series_dict).ffill().dropna()

    feat = pd.DataFrame(index=df.index)
    feat["Gold_ret_5d"] = np.log(df["Gold"] / df["Gold"].shift(5))
    feat["Gold_ret_21d"] = np.log(df["Gold"] / df["Gold"].shift(21))
    feat["Gold_vs_MA50"] = (df["Gold"] / df["Gold"].rolling(50).mean()) - 1.0
    feat["Gold_vs_MA200"] = (df["Gold"] / df["Gold"].rolling(200).mean()) - 1.0

    # نسبة الذهب إلى الفضة (Gold/Silver Ratio) وزخم الفضة
    gs_ratio = df["Gold"] / df["Silver"]
    feat["Gold_Silver_Ratio_chg"] = np.log(gs_ratio / gs_ratio.shift(10))
    feat["Silver_ret_10d"] = np.log(df["Silver"] / df["Silver"].shift(10))

    feat["DXY_ret_5d"] = np.log(df["DXY"] / df["DXY"].shift(5))
    feat["DXY_ret_21d"] = np.log(df["DXY"] / df["DXY"].shift(21))
    feat["US10Y_diff_10d"] = df["US10Y"].diff(10)
    feat["TIP_ret_10d"] = np.log(df["TIP"] / df["TIP"].shift(10))

    feat["GDX_vs_Gold_10d"] = np.log(df["GDX"] / df["GDX"].shift(10)) - np.log(df["Gold"] / df["Gold"].shift(10))
    feat["SP500_ret_10d"] = np.log(df["SP500"] / df["SP500"].shift(10))
    feat["VIX_level"] = df["VIX"]

    ret_1d = np.log(df["Gold"] / df["Gold"].shift(1))
    rolling_vol = ret_1d.rolling(21).std().replace(0, np.nan).ffill()
    feat["Gold_vol_21d"] = rolling_vol * np.sqrt(252)

    future_ret = np.log(df["Gold"].shift(-horizon) / df["Gold"])
    feat["Target_Up"] = (future_ret > 0).astype(int)
    feat["Target_Ret"] = future_ret
    feat["Current_Gold"] = df["Gold"]
    feat["Target_Date"] = df.index.to_series().shift(-horizon)

    meta = ["Target_Up", "Target_Ret", "Current_Gold", "Target_Date"]
    f_cols = [c for c in feat.columns if c not in meta]
    valid_feat = feat.dropna(subset=f_cols).copy()

    train_df = valid_feat.dropna(subset=["Target_Ret"]).copy()
    live_row = valid_feat.iloc[[-1]][f_cols]

    X, y_cls, y_reg = train_df[f_cols], train_df["Target_Up"], train_df["Target_Ret"]
    idx = np.arange(len(train_df))
    weights = np.exp(0.0004 * (idx - len(train_df)))

    params = {
        "n_estimators": 600, "learning_rate": 0.02, "max_depth": 4,
        "num_leaves": 12, "min_child_samples": 45, "subsample": 0.75,
        "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 1.0,
        "reg_lambda": 2.0, "random_state": 42, "verbose": -1
    }

    n_splits = 5
    start_tr = int(len(X) * 0.55)
    step = (len(X) - start_tr) // n_splits
    oof_list = []

    for i in range(n_splits):
        tr_end = start_tr + i * step
        va_start = tr_end + horizon
        va_end = va_start + step if i < n_splits - 1 else len(X)
        if va_start >= len(X):
            break

        X_tr, w_tr = X.iloc[:tr_end], weights[:tr_end]
        X_va = X.iloc[va_start:va_end]

        clf = lgb.LGBMClassifier(**params).fit(
            X_tr, y_cls.iloc[:tr_end], sample_weight=w_tr,
            eval_set=[(X_va, y_cls.iloc[va_start:va_end])],
            callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        ql = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **params).fit(
            X_tr, y_reg.iloc[:tr_end], sample_weight=w_tr,
            eval_set=[(X_va, y_reg.iloc[va_start:va_end])],
            callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        q50 = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **params).fit(
            X_tr, y_reg.iloc[:tr_end], sample_weight=w_tr,
            eval_set=[(X_va, y_reg.iloc[va_start:va_end])],
            callbacks=[lgb.early_stopping(35, verbose=False)]
        )
        qh = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **params).fit(
            X_tr, y_reg.iloc[:tr_end], sample_weight=w_tr,
            eval_set=[(X_va, y_reg.iloc[va_start:va_end])],
            callbacks=[lgb.early_stopping(35, verbose=False)]
        )

        curr_va = train_df["Current_Gold"].iloc[va_start:va_end]
        actual_fut = curr_va * np.exp(y_reg.iloc[va_start:va_end])
        pred_med_gold = curr_va * np.exp(q50.predict(X_va))

        oof_list.append(pd.DataFrame({
            "Target_Date": train_df["Target_Date"].iloc[va_start:va_end],
            "Current_Gold": curr_va,
            "Actual_Future_Gold": actual_fut,
            "Pred_Median_Gold": pred_med_gold,
            "Actual_Up": y_cls.iloc[va_start:va_end],
            "Prob_Up": clf.predict_proba(X_va)[:, 1],
            "Pred_Low_Ret": ql.predict(X_va),
            "Pred_High_Ret": qh.predict(X_va),
            "Actual_Ret": y_reg.iloc[va_start:va_end]
        }, index=X_va.index))

    oof = pd.concat(oof_list)
    nonconf = np.maximum(oof["Pred_Low_Ret"] - oof["Actual_Ret"], oof["Actual_Ret"] - oof["Pred_High_Ret"])
    margin = float(np.quantile(nonconf, 0.80))

    oof["Band_Low"] = oof["Current_Gold"] * np.exp(oof["Pred_Low_Ret"] - margin)
    oof["Band_High"] = oof["Current_Gold"] * np.exp(oof["Pred_High_Ret"] + margin)

    baseline_up_rate = float(oof["Actual_Up"].mean() * 100)
    overall_acc = float(accuracy_score(oof["Actual_Up"], (oof["Prob_Up"] >= 0.5).astype(int)) * 100)
    band_hit = float(np.mean((oof["Actual_Future_Gold"] >= oof["Band_Low"]) & (oof["Actual_Future_Gold"] <= oof["Band_High"])) * 100)

    mae_model = float(mean_absolute_error(oof["Actual_Future_Gold"], oof["Pred_Median_Gold"]))
    mae_naive = float(mean_absolute_error(oof["Actual_Future_Gold"], oof["Current_Gold"]))
    mape_model = float(np.mean(np.abs((oof["Actual_Future_Gold"] - oof["Pred_Median_Gold"]) / oof["Actual_Future_Gold"])) * 100)
    mape_naive = float(np.mean(np.abs((oof["Actual_Future_Gold"] - oof["Current_Gold"]) / oof["Actual_Future_Gold"])) * 100)

    split_es = int(len(X) * 0.9)
    final_clf = lgb.LGBMClassifier(**params).fit(
        X.iloc[:split_es], y_cls.iloc[:split_es], sample_weight=weights[:split_es],
        eval_set=[(X.iloc[split_es:], y_cls.iloc[split_es:])],
        callbacks=[lgb.early_stopping(35, verbose=False)]
    )
    final_ql = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **params).fit(
        X.iloc[:split_es], y_reg.iloc[:split_es], sample_weight=weights[:split_es],
        eval_set=[(X.iloc[split_es:], y_reg.iloc[split_es:])],
        callbacks=[lgb.early_stopping(35, verbose=False)]
    )
    final_qh = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **params).fit(
        X.iloc[:split_es], y_reg.iloc[:split_es], sample_weight=weights[:split_es],
        eval_set=[(X.iloc[split_es:], y_reg.iloc[split_es:])],
        callbacks=[lgb.early_stopping(35, verbose=False)]
    )

    curr_gold = float(valid_feat["Current_Gold"].iloc[-1])
    bundle = {
        "last_updated": str(df.index[-1].date()),
        "total_days": len(df),
        "current_ounce": curr_gold,
        "prob_up": float(final_clf.predict_proba(live_row)[0, 1] * 100),
        "band_low": float(curr_gold * np.exp(final_ql.predict(live_row)[0] - margin)),
        "band_high": float(curr_gold * np.exp(final_qh.predict(live_row)[0] + margin)),
        "metrics": {
            "n_samples": len(oof),
            "baseline_up": baseline_up_rate,
            "overall_acc": overall_acc,
            "band_hit": band_hit,
            "mae_model": mae_model,
            "mae_naive": mae_naive,
            "mape_model": mape_model,
            "mape_naive": mape_naive
        },
        "oof_recent": oof.dropna(subset=["Target_Date"]).tail(90)
    }
    joblib.dump(bundle, MODEL_CACHE_PATH)
    update_forward_test_log(bundle, df_prices=df)
    return bundle


# ==============================================================================
# واجهة التطبيق الرئيسية
# ==============================================================================
st.title("🪙 الصايغ بيبيعني بسعر عادل ولا لأ؟ — رادار الذهب في مصر")

with st.sidebar:
    st.header("⚙️ أسعار السوق الآن")
    auto_usd, auto_21k, status_msg = fetch_live_egypt_rates()
    st.info(status_msg)

    usd_input = st.number_input("سعر الدولار في البنك (جنيه)", value=float(auto_usd), step=0.05, format="%.2f")
    default_gold = float(auto_21k) if auto_21k else 5865.0
    gold_21k_input = st.number_input("سعر جرام 21 في الصاغة (بدون مصنعية)", value=default_gold, step=5.0, format="%.0f")

    st.divider()
    if st.button("🔄 تحديث البيانات العالمية", use_container_width=True):
        with st.spinner("جاري سحب أحدث بيانات البورصة والفضة والدولار..."):
            bundle = train_and_save_bundle(horizon=10)
            st.success("تم التحديث بنجاح!")

if os.path.exists(MODEL_CACHE_PATH):
    bundle = joblib.load(MODEL_CACHE_PATH)
else:
    with st.spinner("جاري تجهيز البيانات لأول مرة..."):
        bundle = train_and_save_bundle(horizon=10)

# الحسابات الأساسية
fair_21k = (bundle["current_ounce"] / 31.1035) * usd_input * (21 / 24)
gap_egp = gold_21k_input - fair_21k
gap_pct = (gap_egp / fair_21k) * 100
implied_usd = (gold_21k_input * 24 / 21) * 31.1035 / bundle["current_ounce"]

pred_21k_low = (bundle["band_low"] / 31.1035) * usd_input * (21 / 24)
pred_21k_high = (bundle["band_high"] / 31.1035) * usd_input * (21 / 24)
prob_up = bundle["prob_up"]

# تسجيل القراءة اليومية فقط إذا كانت مسحوبة من iSagha أونلاين
if auto_21k is not None and abs(gold_21k_input - auto_21k) < 1:
    log_daily_market_snapshot(bundle["current_ounce"], usd_input, auto_21k, fair_21k, gap_pct, implied_usd)

# ==============================================================================
# 1. أول حاجة بيشوفها المستخدم: إجابة بسيطة وواضحة بدون أي مصطلحات معقدة
# ==============================================================================
if gap_egp > 150:
    st.markdown(f"""
    <div class="hero-verdict" style="background-color:#ffe6e6; color:#990000; border:1px solid #ff9999;">
        🔴 السعر في الصاغة عالي عن العادل بـ {gap_egp:,.0f} جنيه ({gap_pct:+.1f}%). لو هتشتري، استنى أو قارن.
    </div>
    """, unsafe_allow_html=True)
elif gap_egp > 40:
    st.markdown(f"""
    <div class="hero-verdict" style="background-color:#fff8e6; color:#7a4f01; border:1px solid #ffe099;">
        🟡 السعر أعلى من العادل بـ {gap_egp:,.0f} جنيه ({gap_pct:+.1f}%) — ده هامش تحوط متوسط، لو مضطر تشتري قارن بين أكتر من تاجر.
    </div>
    """, unsafe_allow_html=True)
elif gap_egp >= -30:
    st.markdown(f"""
    <div class="hero-verdict" style="background-color:#e6ffed; color:#006622; border:1px solid #99ffbb;">
        🟢 السعر في الصاغة عادل ومطابق للسعر العالمي (فرق {gap_egp:+.0f} جنيه فقط). مناسب للشراء إذا كنت ناوي تدخر.
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="hero-verdict" style="background-color:#e6ffed; color:#006622; border:1px solid #99ffbb;">
        🟢 لقطة: السعر في الصاغة أقل من السعر العادل بـ {abs(gap_egp):,.0f} جنيه!
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-box">
    ⚠️ <strong>تنويه:</strong> الأداة تحسب القيمة العادلة للذهب وتكاليف المصنعية بدقة رياضية لمساعدتك في المقارنة، وليست توصية استثمارية.
</div>
""", unsafe_allow_html=True)

# التبويبات الأربعة
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. الرادار والتقييم الحي",
    "💍 2. حاسبة هكسب ولا هخسر؟",
    "🏦 3. دهب vs دولار vs شهادات",
    "🗂️ 4. سجل السوق المصري"
])

# ==============================================================================
# TAB 1: الرادار + الشارت الإنجليزي النظيف + Forward Test
# ==============================================================================
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🌍 الأوقية العالمية", f"{bundle['current_ounce']:,.2f} $", f"إغلاق: {bundle['last_updated']}")
    c2.metric("⚖️ السعر العادل (عيار 21)", f"{fair_21k:,.0f} ج.م", f"دولار البنك: {usd_input:.2f}")
    c3.metric("🏪 سعر الصاغة المعلن", f"{gold_21k_input:,.0f} ج.م", f"{gap_egp:+,.0f} ج.م ({gap_pct:+.2f}%)", delta_color="inverse")
    c4.metric("💱 دولار الصاغة الضمني", f"{implied_usd:.2f} ج.م", f"فرق {implied_usd - usd_input:+.2f} ج.م", delta_color="inverse")
    c5.metric("📉 نطاق التذبذب المتوقع (10 أيام)", f"{pred_21k_low:,.0f} - {pred_21k_high:,.0f}", "نطاق تقلب إحصائي")

    col_chart, col_stats = st.columns([2.2, 1.1])

    with col_chart:
        st.subheader("📈 الاختبار التاريخي لنطاق التذبذب (90-Day Backtest)")
        recent = bundle["oof_recent"]
        fig, ax = plt.subplots(figsize=(10, 4.3))
        ax.plot(recent["Target_Date"], recent["Actual_Future_Gold"], label="Actual Gold Price ($)", color="#d62728", linewidth=2)
        ax.fill_between(recent["Target_Date"], recent["Band_Low"], recent["Band_High"], color="#1f77b4", alpha=0.22, label="80% Volatility Risk Band")
        ax.axvline(recent["Target_Date"].iloc[-1], color="gray", linestyle="--", linewidth=1.2, label=f"Last Close ({bundle['last_updated']})")

        y_min = min(recent["Actual_Future_Gold"].min(), recent["Band_Low"].min()) * 0.96
        y_max = max(recent["Actual_Future_Gold"].max(), recent["Band_High"].max()) * 1.04
        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("USD / Oz")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

    with col_stats:
        st.subheader("🔬 الصراحة الإحصائية للنموذج")
        m = bundle["metrics"]
        st.metric("تغطية نطاق التذبذب (80% Target)", f"{m['band_hit']:.2f}%", f"على {m['n_samples']:,} فترة اختبار")

        comp_df = pd.DataFrame({
            "المقياس": ["متوسط الخطأ (MAE)", "نسبة الخطأ (MAPE)", "دقة الاتجاه"],
            "نموذج ML": [f"{m['mae_model']:.1f} $", f"{m['mape_model']:.2f}%", f"{m['overall_acc']:.2f}%"],
            "الأساس (بكرة=النهارده)": [f"{m['mae_naive']:.1f} $", f"{m['mape_naive']:.2f}%", f"{m['baseline_up']:.2f}%"]
        })
        st.dataframe(comp_df, hide_index=True, use_container_width=True)
        st.caption("النموذج لا يتفوق على خط الأساس في التنبؤ بالاتجاه؛ لذا نستخدمه فقط لتقدير **نطاق التذبذب** وليس للتوصية بالشراء أو البيع.")

    st.divider()
    st.subheader("⏱️ سجل التقييم الحي (Live Forward-Test Scoreboard)")
    st.write("يسجل التطبيق نطاق التذبذب كل يوم ويقارنه بالسعر الفعلي بعد مرور 14 يوماً لإثبات الدقة على بيانات مستقبلية حية:")
    if os.path.exists(FORWARD_TEST_CSV):
        st.dataframe(pd.read_csv(FORWARD_TEST_CSV).sort_values("Issue_Date", ascending=False), hide_index=True, use_container_width=True)


# ==============================================================================
# TAB 2: حاسبة "هكسب ولا هخسر؟"
# ==============================================================================
with tab2:
    st.subheader("💍 حاسبة هكسب ولا هخسر؟ (بعد المصنعية والدمغة وفرق البيع)")
    st.write("احسب بالمللي لو اشتريت خاتم أو جنيه ذهب النهاردة وبعته بعد فترة، هتكسب أو تخسر كام صافي:")

    col_in, col_out = st.columns([1, 1.3])
    with col_in:
        item_type = st.selectbox("نوع القطعة", [
            "خاتم / مشغولات عيار 21",
            "جنيه ذهب عيار 21 (8 جرام)",
            "سبيكة ذهب عيار 24"
        ])
        weight_g = st.number_input("الوزن بالجرام", min_value=0.5, value=8.0 if "جنيه" in item_type else 5.0, step=0.5)
        default_wm = 180.0 if "مشغولات" in item_type else (65.0 if "جنيه" in item_type else 75.0)
        workmanship_per_g = st.number_input("المصنعية + الدمغة والضريبة للجرام (جنيه)", min_value=0.0, value=default_wm, step=5.0)
        spread_per_g = st.number_input("فرق سعر البيع عن الشراء عند الصائغ (جنيه/جرام)", min_value=0.0, value=30.0, step=5.0)
        expected_change = st.slider("تغير سعر الذهب في السوق خلال 6 شهور (%)", -20.0, 50.0, 10.0, 1.0)

    base_gram = gold_21k_input * (24 / 21) if "24" in item_type else gold_21k_input
    total_paid = weight_g * (base_gram + workmanship_per_g)
    immediate_sell = weight_g * (base_gram - spread_per_g)
    immediate_loss = immediate_sell - total_paid

    breakeven_gram = base_gram + workmanship_per_g + spread_per_g
    breakeven_pct = ((breakeven_gram - base_gram) / base_gram) * 100

    future_sell = weight_g * ((base_gram * (1 + expected_change / 100)) - spread_per_g)
    net_pl = future_sell - total_paid
    net_roi = (net_pl / total_paid) * 100

    with col_out:
        m1, m2 = st.columns(2)
        m1.metric("💳 إجمالي المدفوع للتاجر اليوم", f"{total_paid:,.0f} ج.م", f"منهم {weight_g * workmanship_per_g:,.0f} ج.م مصنعية")
        m2.metric("📉 لو بعت في نفس اللحظة هتخسر", f"{immediate_loss:,.0f} ج.م", f"{(immediate_loss/total_paid)*100:.2f}%", delta_color="inverse")

        m3, m4 = st.columns(2)
        m3.metric("🎯 سعر الجرام عشان تجيب راس مالك", f"{breakeven_gram:,.0f} ج.م", f"لازم الذهب يزيد +{breakeven_pct:.2f}%")
        m4.metric(f"💰 صافي الربح/الخسارة بعد 6 شهور", f"{net_pl:+,.0f} ج.م", f"العائد الصافي: {net_roi:+.2f}%")

        if net_pl < 0:
            st.error(f"حتى مع زيادة الذهب {expected_change:+.0f}%، ستخرج بخسارة صافية **{abs(net_pl):,.0f} جنيه** لأن المصنعية وفرق البيع التهموا الزيادة!")
        else:
            st.success(f"بعد خصم كامل المصنعية والدمغة وفرق البيع، مكسبك الصافي في جيبك هو **{net_pl:,.0f} جنيه** ({net_roi:+.2f}%).")


# ==============================================================================
# TAB 3: مقارنة بدائل الادخار (الذهب مرتبط بالأوقية والدولار)
# ==============================================================================
with tab3:
    st.subheader("🏦 مقارنة بدائل الادخار: دهب vs دولار vs شهادات البنك")
    st.write("سعر الذهب في مصر بيتحرك بحاصل ضرب **(الأوقية العالمية × سعر الدولار)**، قارن القوة الشرائية لفلوسك بعد التضخم:")

    c_inv1, c_inv2, c_inv3, c_inv4 = st.columns(4)
    capital = c_inv1.number_input("المبلغ المستثمر (جنيه)", min_value=1000.0, value=100000.0, step=5000.0)
    months = c_inv2.selectbox("مدة الادخار (شهور)", [6, 12], index=1)
    cd_rate = c_inv3.number_input("عائد شهادة البنك السنوي (%)", 5.0, 40.0, 23.5, 0.5)
    inflation = c_inv4.number_input("التضخم السنوي المتوقع (%)", 5.0, 50.0, 20.0, 1.0)

    c_sc1, c_sc2 = st.columns(2)
    oz_pct = c_sc1.slider("سيناريو تغير الأوقية العالمية (%)", -20.0, 40.0, 8.0, 1.0)
    usd_pct = c_sc2.slider("سيناريو تغير سعر الدولار في مصر (%)", -10.0, 40.0, 10.0, 1.0)

    period_factor = months / 12.0
    inf_factor = 1 + (inflation / 100) * period_factor

    # الذهب المحلي يتأثر بالأوقية × الدولار، مع خصم 1.8% مصنعية وسبريد
    gold_nom = capital * 0.982 * (1 + oz_pct / 100) * (1 + usd_pct / 100)
    usd_nom = capital * 0.995 * (1 + usd_pct / 100)
    cd_nom = capital * (1 + (cd_rate / 100) * period_factor)

    sav_df = pd.DataFrame({
        "وعاء الادخار": ["🪙 الذهب (جنيه/سبيكة بعد المصنعية)", "💵 الدولار الأمريكي", f"🏦 شهادة بنكية ({cd_rate}%)"],
        "المبلغ في نهاية المدة": [f"{gold_nom:,.0f} ج.م", f"{usd_nom:,.0f} ج.م", f"{cd_nom:,.0f} ج.م"],
        "الربح الاسمي": [f"{gold_nom - capital:+,.0f} ج.م", f"{usd_nom - capital:+,.0f} ج.م", f"{cd_nom - capital:+,.0f} ج.م"],
        "القوة الشرائية الحقيقية": [f"{gold_nom/inf_factor:,.0f} ج.م", f"{usd_nom/inf_factor:,.0f} ج.م", f"{cd_nom/inf_factor:,.0f} ج.م"],
        "صافي العائد الحقيقي": [
            f"{(((gold_nom/inf_factor) - capital)/capital)*100:+.2f}%",
            f"{(((usd_nom/inf_factor) - capital)/capital)*100:+.2f}%",
            f"{(((cd_nom/inf_factor) - capital)/capital)*100:+.2f}%"
        ]
    })
    st.dataframe(sav_df, hide_index=True, use_container_width=True)


# ==============================================================================
# TAB 4: سجل أسعار الصاغة المحلية (يُسجّل مرة واحدة يومياً من iSagha فقط)
# ==============================================================================
with tab4:
    st.subheader("🗂️ سجل أسعار الصاغة المحلية الفعلية (Daily Empirical Log)")
    st.write("يسجل التطبيق قراءة واحدة نظيفة يومياً من موقع iSagha لبناء قاعدة بيانات حقيقية للسوق المصري:")

    if os.path.exists(LOCAL_HISTORY_CSV):
        hist_df = pd.read_csv(LOCAL_HISTORY_CSV)
        st.dataframe(hist_df.sort_values(hist_df.columns[0], ascending=False), hide_index=True, use_container_width=True)
        st.download_button("⬇️ تحميل السجل التاريخي (CSV)", data=hist_df.to_csv(index=False).encode("utf-8-sig"), file_name="egypt_gold_history.csv", mime="text/csv")
import os
import re
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import yfinance as yf
import pandas as pd

LOCAL_HISTORY_CSV = "egypt_gold_log.csv"
FORWARD_TEST_CSV = "forward_test_log.csv"
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")


def get_market_snapshot():
    gold_df = yf.download("GC=F", period="5d", progress=False)
    col = gold_df["Close"].iloc[:, 0] if isinstance(gold_df["Close"], pd.DataFrame) else gold_df["Close"]
    ounce_usd = float(col.dropna().iloc[-1])

    r = requests.get("https://open.er-api.com/v6/latest/USD", timeout=10)
    usd_egp = float(r.json()["rates"]["EGP"])

    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get("https://market.isagha.com/prices", headers=headers, timeout=10)
    soup = BeautifulSoup(resp.text, "html.parser")
    match = re.search(r"عيار\s*21\s*[^\d]{0,15}(\d{4,5}(?:\.\d+)?)", soup.get_text(" ", strip=True))
    if not match:
        raise ValueError("تعذر سحب سعر عيار 21 من iSagha")
    market_21k = float(match.group(1))

    fair_21k = (ounce_usd / 31.1035) * usd_egp * (21 / 24)
    gap_egp = market_21k - fair_21k
    gap_pct = (gap_egp / fair_21k) * 100
    implied_usd = (market_21k * 24 / 21) * 31.1035 / ounce_usd

    return {
        "Date": datetime.now().strftime("%Y-%m-%d"),
        "Ounce_USD": round(ounce_usd, 2),
        "Bank_USD_EGP": round(usd_egp, 2),
        "Market_21k_EGP": round(market_21k, 0),
        "Fair_21k_EGP": round(fair_21k, 0),
        "Gap_EGP": round(gap_egp, 0),
        "Gap_Pct": round(gap_pct, 2),
        "Implied_USD_EGP": round(implied_usd, 2)
    }


def build_history_comparison(snap):
    if not os.path.exists(LOCAL_HISTORY_CSV):
        return "• *مقارنة بالسابق:* ده أول يوم تسجيل في السجل الجديد."

    hist = pd.read_csv(LOCAL_HISTORY_CSV)
    past = hist[hist["Date"].astype(str) != snap["Date"]].copy()
    if past.empty:
        return "• *مقارنة بالسابق:* لا توجد أيام سابقة مسجلة بعد."

    last_row = past.iloc[-1]
    diff_market = snap["Market_21k_EGP"] - float(last_row["Market_21k_EGP"])
    diff_fair = snap["Fair_21k_EGP"] - float(last_row["Fair_21k_EGP"])
    avg_gap_7d = past.tail(7)["Gap_Pct"].mean()

    return "\n".join([
        f"• *مقارنة بآخر يوم ({last_row['Date']}):*",
        f"   - سعر الصاغة اتغير: {diff_market:+,.0f} جنيه",
        f"   - السعر العادل اتغير: {diff_fair:+,.0f} جنيه",
        f"   - متوسط فجوة آخر {min(len(past), 7)} أيام: {avg_gap_7d:+.2f}% (النهاردة {snap['Gap_Pct']:+.2f}%)"
    ])


def build_forward_test_summary():
    if not os.path.exists(FORWARD_TEST_CSV):
        return ""
    ft = pd.read_csv(FORWARD_TEST_CSV)
    closed = ft[ft["Actual_Ounce"].notna()]
    pending = ft[ft["Actual_Ounce"].isna()]
    if len(closed) == 0:
        return f"\n🤖 *التقييم الحي للنموذج:* {len(pending)} توقع قيد المتابعة (في انتظار مرور 14 يوم)."

    hits = (closed["Hit_Band"].astype(str).str.contains("✅")).sum()
    hit_rate = (hits / len(closed)) * 100
    return f"\n🤖 *التقييم الحي للنموذج:* أصاب النطاق في {hits} من {len(closed)} توقع ({hit_rate:.0f}%) | قيد الانتظار: {len(pending)}."


def send_telegram_alert(snap, history_text, ai_summary):
    token = os.getenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not chat_id:
        upd = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=10).json()
        if upd.get("result"):
            chat_id = str(upd["result"][-1]["message"]["chat"]["id"])
            print(f"🔑 رقم حسابك (Chat ID) هو: {chat_id}")
        else:
            print("⚠️ ابعت كلمة (اهلا) للبوت على تليجرام الأول وبعدين شغل الكود تاني!")
            return

    if snap["Gap_Pct"] <= 1.0:
        verdict = "🟢 السعر عادل أو أقل — وقت مناسب للشراء."
    elif snap["Gap_Pct"] > 2.5:
        verdict = "🔴 السعر منفوخ عن العادل — يفضل الانتظار."
    else:
        verdict = "🟡 هامش تحوط متوسط — قارن بين أكتر من تاجر."

    msg = (
        f"🪙 *تقرير رادار الذهب اليومي - مصر*\n"
        f"📅 التاريخ: `{snap['Date']}`\n\n"
        f"📌 *الخلاصة:* {verdict}\n\n"
        f"📊 *أرقام النهاردة (الجديد):*\n"
        f"• *سعر الصاغة (عيار 21):* {snap['Market_21k_EGP']:,.0f} جنيه\n"
        f"• *السعر العادل:* {snap['Fair_21k_EGP']:,.0f} جنيه\n"
        f"• *الفجوة (الزيادة):* {snap['Gap_EGP']:+,.0f} جنيه ({snap['Gap_Pct']:+.2f}%)\n"
        f"• *دولار الصاغة الضمني:* {snap['Implied_USD_EGP']:.2f} ج.م (البنك: {snap['Bank_USD_EGP']:.2f})\n"
        f"• *الأوقية العالمية:* {snap['Ounce_USD']:,.2f} $\n\n"
        f"🕰️ *مقارنة بالقديم:*\n"
        f"{history_text}"
        f"{ai_summary}"
    )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    res = requests.post(url, json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"}, timeout=15)
    if res.status_code == 200:
        print("✅ تم إرسال التقرير إلى تليجرام بنجاح!")
    else:
        print("❌ فشل الإرسال:", res.text)


if __name__ == "__main__":
    snap = get_market_snapshot()
    history_text = build_history_comparison(snap)
    ai_summary = build_forward_test_summary()

    row_df = pd.DataFrame([{k: v for k, v in snap.items() if k != "Gap_EGP"}])
    if os.path.exists(LOCAL_HISTORY_CSV):
        old_df = pd.read_csv(LOCAL_HISTORY_CSV)
        old_df = old_df[old_df["Date"].astype(str) != snap["Date"]]
        pd.concat([old_df, row_df], ignore_index=True).to_csv(LOCAL_HISTORY_CSV, index=False)
    else:
        row_df.to_csv(LOCAL_HISTORY_CSV, index=False)

    print("✅ تم تسجيل بيانات اليوم بنجاح:", snap)
    send_telegram_alert(snap, history_text, ai_summary)
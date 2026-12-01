"""Optional alerts for the football betting bot.

main.py calls send_shortlist_alert() at the end of each run. Nothing is sent
unless you set up at least one channel with environment variables
(GitHub Actions: add them as repository secrets and pass them in the workflow's env block).

Telegram:  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
Email:     SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD,
           ALERT_EMAIL_TO (and optionally ALERT_EMAIL_FROM, defaults to SMTP_USER)
"""
from __future__ import annotations

import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any

import pandas as pd
import requests


def _fmt_kickoff(value: Any) -> str:
    try:
        dt = pd.to_datetime(value, utc=True)
        try:
            from zoneinfo import ZoneInfo
            dt = dt.tz_convert(ZoneInfo("Europe/London"))
        except Exception:
            pass
        return dt.strftime("%a %d %b %H:%M")
    except Exception:
        return str(value)[:16]


def _num(value: Any, digits: int = 2) -> str:
    try:
        f = float(value)
        if f != f:
            return ""
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return ""


def format_shortlist(df: pd.DataFrame, bankroll: float) -> str:
    lines = [f"Football bot shortlist ({datetime.now(timezone.utc).strftime('%d %b %Y %H:%M')} UTC)",
             f"Bankroll: {bankroll:.0f}", ""]
    for _, r in df.iterrows():
        parts = [f"{r.get('league', '')}: {r.get('home', '')} v {r.get('away', '')}",
                 f"  {r.get('bet', '')}"]
        odds = _num(r.get("odds"))
        if odds:
            frac = str(r.get("fractional", "") or "")
            parts[-1] += f" @ {odds}" + (f" ({frac})" if frac else "")
        try:
            parts[-1] += f" | prob {float(r.get('prob')) * 100:.0f}%"
        except (TypeError, ValueError):
            pass
        stake = _num(r.get("stake"))
        if stake:
            parts[-1] += f" | stake {stake}"
        corners = _num(r.get("exp_total_corners"))
        if corners:
            parts[-1] += f" | exp corners {corners}"
        lines.append(f"{_fmt_kickoff(r.get('utcDate'))}  " + parts[0])
        lines.append(parts[1])
        warn = str(r.get("warning", "") or "").strip()
        if warn:
            lines.append(f"  WARNING: {warn}")
        lines.append("")
    return "\n".join(lines).strip()


def send_telegram(text: str) -> bool:
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat_id, "text": text[:4000]}, timeout=30)
    r.raise_for_status()
    return True


def send_email(subject: str, text: str) -> bool:
    host, to = os.getenv("SMTP_HOST"), os.getenv("ALERT_EMAIL_TO")
    user, password = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    if not (host and to and user and password):
        return False
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, os.getenv("ALERT_EMAIL_FROM") or user, to
    msg.set_content(text)
    with smtplib.SMTP(host, int(os.getenv("SMTP_PORT", "587")), timeout=30) as s:
        s.starttls()
        s.login(user, password)
        s.send_message(msg)
    return True


def send_shortlist_alert(shortlist: pd.DataFrame, bankroll: float) -> bool:
    """Send the shortlist on every configured channel. True if at least one succeeded."""
    if shortlist is None or shortlist.empty:
        return False
    text = format_shortlist(shortlist, bankroll)
    sent = False
    for name, fn in (("telegram", lambda: send_telegram(text)),
                     ("email", lambda: send_email("Football bot shortlist", text))):
        try:
            sent = bool(fn()) or sent
        except Exception as e:
            print(f"  alert via {name} failed: {e}", flush=True)
    return sent

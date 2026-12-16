"""CCE Assistant - Streamlit demo of the mobile flow (Phase 4).

Screens: 1 fridge -> 2 situation -> 3 details -> 4 steps -> 5 close the case.
Run (in WSL):  streamlit run app.py      then open http://localhost:8501 in the Windows browser.
UI is English (as in the mockup); questions and answers stay Indonesian (CLAUDE.md).
"""
import json
from datetime import datetime

import streamlit as st

from answer import answer
from docs_config import ROOT
from page_images import page_png
from step3_index import get_client

st.set_page_config(page_title="CCE Assistant", page_icon="🧊", layout="centered")

MODELS = {"tcw2000": "TCW 2000 AC", "tcw3000": "TCW 3000 AC"}
SAFE_MIN, SAFE_MAX = 2.0, 8.0
HISTORY = ROOT / "history.jsonl"   # stands in for "saved to this fridge's history in SMILE"

# situation key -> (icon, label, Indonesian question template)
SITUATIONS = {
    "alarm":  ("🔔", "Alarm is beeping", "Alarm kulkas {m} berbunyi. Apa yang harus saya lakukan?"),
    "warm":   ("🌡️", "Too warm", "Suhu kulkas {m} {t} °C, di atas +8 °C, selama {d} menit. Apa yang harus saya lakukan?"),
    "cold":   ("❄️", "Too cold / frozen", "Suhu kulkas {m} terlalu dingin ({t} °C), vaksin bisa beku. Apa yang harus saya lakukan?"),
    "power":  ("⚡", "Power cut", "Listrik mati dan kulkas {m} tidak menyala. Apa yang harus saya lakukan?"),
    "ice":    ("💧", "Ice build-up / defrost", "Ada bunga es tebal di kulkas {m}. Kapan dan bagaimana cara mencairkannya?"),
    "other":  ("❓", "Something else", "Saya punya masalah dengan kulkas {m}: "),
}
# detail chip -> Indonesian sentence appended to the question
DETAILS = {
    "Alarm is beeping": "Alarm berbunyi.",
    "Door was opened": "Pintu/tutup sempat dibuka.",
    "Power is on": "Listrik menyala.",
    "Display shows a code": "Layar menampilkan kode: ",
    "Vaccines are inside": "Ada vaksin di dalam.",
}

# ---------------------------------------------------------------- style (phone-like)
st.markdown("""
<style>
.block-container {max-width: 460px; padding-top: 1.2rem;}
.hdr {background:#0B4F6C; color:white; border-radius:14px; padding:14px 18px; margin-bottom:14px;}
.hdr .t {font-size:1.35rem; font-weight:700;} .hdr .s {opacity:.85; font-size:.9rem;}
.badge {background:white; color:#0B4F6C; border-radius:6px; padding:1px 7px; font-size:.75rem;
        font-weight:700; margin-right:8px; vertical-align:middle;}
.card {background:#F5F8FA; border-radius:12px; padding:12px 14px; margin-bottom:10px;}
.alert {background:#FDECEA; border:1px solid #F3B8B2; border-radius:12px; padding:12px 14px; margin-bottom:10px;}
.alert h4 {color:#B3261E; margin:0 0 6px 0;}
.temp {color:#B3261E; font-size:1.8rem; font-weight:700;}
.chip {display:inline-block; background:#E8EEF2; border-radius:8px; padding:3px 10px; margin:2px 4px 2px 0;
       font-size:.85rem;}
.muted {color:#5F6B73; font-size:.85rem;}
div.stButton > button {min-height:3rem; border-radius:12px; font-weight:600;}
</style>""", unsafe_allow_html=True)


def header(title, sub=""):
    st.markdown(f'<div class="hdr"><div class="t">{title}</div><div class="s">{sub}</div></div>',
                unsafe_allow_html=True)


@st.cache_resource
def qdrant():
    return get_client()   # local Qdrant allows ONE client: share it across reruns


S = st.session_state
S.setdefault("screen", "fridge")
S.setdefault("model", "tcw2000")
S.setdefault("temp", 9.2)
S.setdefault("minutes", 35)


def go(screen):
    S.screen = screen
    st.rerun()


def back(to):
    if st.button("← Back", key=f"back_{S.screen}"):
        go(to)


def out_of_range():
    return not (SAFE_MIN <= S.temp <= SAFE_MAX)


# ---------------------------------------------------------------- 1. fridge + simulated SMILE alert
def screen_fridge():
    header('<span class="badge">SMILE</span>CCE Assistant', "Puskesmas · Vaccine room")
    st.markdown("**My fridge**")
    S.model = st.radio("Fridge model", list(MODELS), format_func=MODELS.get, horizontal=True,
                       index=list(MODELS).index(S.model), label_visibility="collapsed")
    with st.expander("Simulated SMILE logger", expanded=False):
        S.temp = st.number_input("Temperature (°C)", value=float(S.temp), step=0.1, format="%.1f")
        S.minutes = st.number_input("For how many minutes", value=int(S.minutes), step=5)

    if out_of_range():
        side = "above 8 °C" if S.temp > SAFE_MAX else "below 2 °C"
        st.markdown(f'<div class="alert"><h4>🔔 Temperature out of safe range</h4>'
                    f'Vaccine fridge {MODELS[S.model]} · <span class="temp">{S.temp:.1f}°</span> {side} · '
                    f'for {S.minutes} minutes</div>', unsafe_allow_html=True)
        S.suggested = "warm" if S.temp > SAFE_MAX else "cold"
    else:
        st.markdown(f'<div class="card">{MODELS[S.model]} · {S.temp:.1f} °C · in safe range</div>',
                    unsafe_allow_html=True)
        S.suggested = None
    if st.button("What should I do?", type="primary", use_container_width=True):
        go("situation")
    st.markdown('<p class="muted">Model, temperature and duration are passed on automatically.</p>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- 2. situation
def screen_situation():
    back("fridge")
    header("What is happening?", f"{MODELS[S.model]} · {S.temp:.1f} °C · {S.minutes} min")
    keys = list(SITUATIONS)
    for row in range(0, len(keys), 2):
        cols = st.columns(2)
        for col, key in zip(cols, keys[row:row + 2]):
            icon, label, _ = SITUATIONS[key]
            kind = "primary" if key == S.get("suggested") else "secondary"
            if col.button(f"{icon}\n\n{label}", key=f"sit_{key}", type=kind, use_container_width=True):
                S.situation = key
                S.pop("result", None)
                go("details")
    st.markdown('<p class="muted">Pick the closest one. You can add details on the next screen.</p>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- 3. details
def draft_question(details, code=""):
    q = SITUATIONS[S.situation][2].format(m=MODELS[S.model], t=f"{S.temp:.1f}", d=S.minutes)
    extra = " ".join(DETAILS[d] + (code if d == "Display shows a code" else "") for d in details)
    return (q + " " + extra).strip()


def screen_details():
    back("situation")
    icon, label, _ = SITUATIONS[S.situation]
    header(f"{icon} {label}", MODELS[S.model])
    st.markdown(f'<div class="card"><b>Filled in from SMILE</b><br>'
                f'<span class="chip">{S.temp:.1f} °C</span><span class="chip">{S.minutes} min</span>'
                f'<span class="chip">{MODELS[S.model]}</span></div>', unsafe_allow_html=True)

    st.markdown("**Tell us more (optional)**")
    details = st.pills("details", list(DETAILS), selection_mode="multi", label_visibility="collapsed") or []
    code = ""
    if "Display shows a code" in details:
        code = st.text_input("Code on the display", placeholder="e.g. F1").strip()

    st.markdown("**Your question**")
    draft = draft_question(details, code)
    question = st.text_area("question", value=draft, key=f"q_{hash(draft)}", height=110,
                            label_visibility="collapsed")
    st.markdown('<p class="muted">ⓘ Type any code exactly as shown on the fridge display.</p>',
                unsafe_allow_html=True)
    if st.button("Get the steps", type="primary", use_container_width=True):
        S.question = question
        go("steps")
    if st.button("Skip, show steps now", use_container_width=True):
        S.question = draft_question([])
        go("steps")


# ---------------------------------------------------------------- 4. steps
def page_chip(page, key):
    with st.popover(f"📄 {page['label']}", type="tertiary", key=key):
        st.image(str(page_png(page["doc_id"], page["pdf_page"])),
                 caption=f"{page['label']} (PDF page {page['pdf_page']})")


def screen_steps():
    back("details")
    if "result" not in S:
        with st.spinner("Searching the manuals..."):
            S.result = answer(S.question, S.model, client=qdrant())
            S.checked = {}
            S.started = datetime.now()
    res = S.result
    icon, label, _ = SITUATIONS[S.situation]
    todo = [s for s in res["steps"] if not s["urgent"]]
    done = sum(S.checked.get(i, False) for i in range(len(todo)))
    header(f"Steps for: {label}", f"{MODELS[S.model]} · {S.temp:.1f} °C · {S.minutes} min"
           + (f" &nbsp;·&nbsp; <b>{done} / {len(todo)} done</b>" if todo else ""))

    if res["refused"]:
        st.markdown(f'<div class="alert"><h4>⚠ {res["answer"]}</h4>'
                    'The manuals do not cover this case. Keep the lid closed and call a refrigerator technician.'
                    '</div>', unsafe_allow_html=True)
    else:
        urgent = [s for s in res["steps"] if s["urgent"]]
        if urgent:
            items = "".join(f"<li>{s['text']}</li>" for s in urgent)
            st.markdown(f'<div class="alert"><h4>⚠ Do this now</h4><ol>{items}</ol></div>',
                        unsafe_allow_html=True)
            pages = {p["label"]: p for s in urgent for p in s["pages"]}     # unique pages
            for j, p in enumerate(pages.values()):
                page_chip(p, f"u_{j}")

        for i, s in enumerate(todo):
            with st.container(border=True):
                S.checked[i] = st.checkbox(f"**Step {i + 1}.** {s['text']}", value=S.checked.get(i, False),
                                           key=f"chk_{i}")
                for j, p in enumerate(s["pages"]):
                    page_chip(p, f"s_{i}_{j}")

    with st.expander("Question sent to the assistant"):
        st.write(S.question)
        st.caption(f"EN: {res['question_en']} · reason: {res['reason']}")
    if st.button("Finish", type="primary", use_container_width=True):
        go("close")


# ---------------------------------------------------------------- 5. close the case
def save_case(solved):
    res = S.result
    todo = [s for s in res["steps"] if not s["urgent"]]
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "model": S.model,
           "situation": S.situation, "temp": S.temp, "minutes": S.minutes, "question": S.question,
           "refused": res["refused"], "steps_done": sum(S.checked.values()), "steps_total": len(todo),
           "solved": solved, "logger_after": S.get("logger_after")}
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def screen_close():
    back("steps")
    header("Close the case", MODELS[S.model])
    todo = [s for s in S.result["steps"] if not s["urgent"]]
    done = sum(S.checked.values())
    S.logger_after = st.number_input("Latest logger reading (°C)", value=float(S.get("logger_after", 3.0)),
                                     step=0.1, format="%.1f")
    st.markdown(f'<div class="card"><b>Summary</b><br>✓ {done} of {len(todo)} steps done · '
                f'{datetime.now():%H:%M}<br>🌡️ Latest logger reading: <b>{S.logger_after:.1f} °C</b></div>',
                unsafe_allow_html=True)
    st.markdown("### Is the problem solved?")
    if st.button("Yes", type="primary", use_container_width=True):
        save_case(True)
        S.closed = "yes"
    if st.button("Not yet", use_container_width=True):
        save_case(False)
        S.closed = "no"
    if S.get("closed") == "yes":
        st.success("Saved to this fridge's history.")
    elif S.get("closed") == "no":
        st.warning("Saved. Please call a refrigerator technician and keep the vaccines in a safe place.")
    if S.get("closed") and st.button("Start a new case", use_container_width=True):
        for k in ["result", "checked", "closed", "situation", "question", "logger_after"]:
            S.pop(k, None)
        go("fridge")
    st.markdown('<p class="muted">Your answer is saved to this fridge\'s history. '
                '"Not yet" suggests calling a technician.</p>', unsafe_allow_html=True)


{"fridge": screen_fridge, "situation": screen_situation, "details": screen_details,
 "steps": screen_steps, "close": screen_close}[S.screen]()

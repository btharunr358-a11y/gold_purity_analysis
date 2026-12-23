import html

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from utils.calculations import (
    calculate_resistance,
    karat_to_purity,
    classify_alloy,
    estimate_composition
)
from utils.color import rgb_to_hex


# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Gold Purity Analyzer",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================
# CUSTOM DESIGN  (navy + gold theme)
# =========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy-900: #071d32;
    --navy-800: #0b2a47;
    --navy-700: #12385c;
    --navy-600: #194a70;
    --gold-500: #c99a2e;
    --gold-400: #e0b64d;
    --gold-300: #f2cd76;
    --bg:       #f4f6fa;
    --card:     #ffffff;
    --text:     #1b2b3c;
    --muted:    #6b7c8f;
    --border:   #e3e8ef;
    --green:    #1e8e5a;
    --red:      #c0392b;
    --copper:   #b87333;
}

/* ---------- base ---------- */
.stApp {
    background: var(--bg);
}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp button, .stApp input, .stApp li {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { visibility: hidden; }
footer { visibility: hidden; }

h1 {
    color: var(--navy-800);
    font-weight: 800;
    letter-spacing: -0.5px;
}
.stApp p, .stApp li { color: var(--text); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--navy-800), var(--navy-900));
    border-right: 1px solid rgba(242, 205, 118, 0.15);
}
[data-testid="stSidebar"] *,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #e8eef5 !important;
}
/* section headings in the sidebar (INPUT MODE / NAVIGATION) */
[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p {
    color: var(--gold-300) !important;
    font-weight: 700;
    font-size: 12.5px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
}
[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, 0.14) !important; }
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 6px 0 4px 0;
}
.brand-logo {
    width: 42px; height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--gold-300), var(--gold-500));
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
    box-shadow: 0 4px 14px rgba(201, 154, 46, 0.35);
}
.brand-name { font-size: 20px; font-weight: 800; color: #ffffff; line-height: 1.1; }
.brand-sub  { font-size: 10.5px; letter-spacing: 1.6px; color: var(--gold-300) !important; font-weight: 600; }
.status-pill {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 9px 14px;
    border-radius: 999px;
    background: rgba(30, 142, 90, 0.16);
    border: 1px solid rgba(30, 142, 90, 0.45);
    font-size: 13px; font-weight: 600;
}
.status-dot {
    width: 9px; height: 9px; border-radius: 50%;
    background: #3ddc97;
    box-shadow: 0 0 8px #3ddc97;
}

/* ---------- breadcrumb ---------- */
.crumb {
    font-size: 12px; letter-spacing: 1.4px;
    color: var(--muted); font-weight: 600;
    margin-bottom: 2px;
}

/* ---------- hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, var(--navy-800) 0%, var(--navy-600) 100%);
    padding: 34px 36px;
    border-radius: 20px;
    color: #ffffff;
    margin: 14px 0 26px 0;
    box-shadow: 0 10px 30px rgba(11, 42, 71, 0.22);
}
.hero::after {
    content: "";
    position: absolute;
    right: -70px; top: -90px;
    width: 300px; height: 300px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(242, 205, 118, 0.30), rgba(242, 205, 118, 0) 70%);
}
.hero-tag {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid rgba(242, 205, 118, 0.55);
    color: var(--gold-300);
    font-size: 11.5px; font-weight: 700; letter-spacing: 1.2px;
    margin-bottom: 14px;
}
.hero h2 {
    color: #ffffff;
    font-size: 32px; font-weight: 800;
    line-height: 1.2; margin: 0 0 12px 0;
}
.hero .gold { color: var(--gold-300); }
.hero p { color: #d3deea !important; font-size: 15px; margin: 0; max-width: 620px; }

/* ---------- section header ---------- */
.sec { display: flex; align-items: center; gap: 14px; margin: 6px 0 4px 0; }
.sec-num {
    min-width: 38px; height: 38px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--navy-700), var(--navy-800));
    color: var(--gold-300);
    font-weight: 800; font-size: 17px;
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 12px rgba(11, 42, 71, 0.25);
}
.sec-title { font-size: 22px; font-weight: 700; color: var(--navy-800); line-height: 1.2; }
.sec-desc  { font-size: 14px; color: var(--muted); margin: 2px 0 12px 52px; }

/* ---------- stepper ---------- */
.stepper {
    display: flex; align-items: center;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 22px;
    margin-bottom: 26px;
    box-shadow: 0 2px 10px rgba(11, 42, 71, 0.05);
}
.step { display: flex; align-items: center; gap: 10px; }
.step-dot {
    width: 30px; height: 30px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 13px;
    background: #e9eef4; color: var(--muted);
}
.step-label { font-size: 13px; font-weight: 600; color: var(--muted); white-space: nowrap; }
.step.done .step-dot   { background: var(--green); color: #fff; }
.step.done .step-label { color: var(--text); }
.step.active .step-dot {
    background: linear-gradient(135deg, var(--gold-400), var(--gold-500));
    color: #fff;
    box-shadow: 0 0 0 4px rgba(201, 154, 46, 0.22);
}
.step.active .step-label { color: var(--navy-800); }
.step-line { flex: 1; height: 2px; background: #e3e8ef; margin: 0 14px; min-width: 18px; }
.step-line.done { background: var(--green); }

/* ---------- cards ---------- */
.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 14px;
    box-shadow: 0 2px 10px rgba(11, 42, 71, 0.05);
}
.card.accent { border-left: 5px solid var(--gold-500); }
.card.good   { border-left: 5px solid var(--green); }
.card-label {
    font-size: 11.5px; font-weight: 700;
    letter-spacing: 1px; text-transform: uppercase;
    color: var(--muted);
}
.card-value {
    font-size: 29px; font-weight: 800;
    color: var(--navy-800);
    margin-top: 4px; line-height: 1.15;
    word-break: break-word;
}
.card-sub { font-size: 12.5px; color: var(--muted); margin-top: 4px; }

.variant {
    display: flex; align-items: center; gap: 16px;
    background: linear-gradient(110deg, #fff8e6, #ffffff);
    border: 1px solid #f0dca8;
    border-radius: 14px;
    padding: 16px 22px;
    margin: 6px 0 4px 0;
}
.variant-badge {
    background: linear-gradient(135deg, var(--gold-300), var(--gold-500));
    color: #3a2a05; font-weight: 800; font-size: 18px;
    padding: 8px 18px; border-radius: 999px;
}
.variant-text { font-size: 15px; color: var(--muted); font-weight: 500; }

.swatch {
    height: 44px; border-radius: 12px;
    border: 1px solid #d5dce4;
    margin: 2px 0 14px 0;
    box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.10);
}

/* ---------- bars ---------- */
.bar-wrap {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 2px 10px rgba(11, 42, 71, 0.05);
}
.bar-head { display: flex; justify-content: space-between; margin-bottom: 10px; }
.bar-title { font-size: 12px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; color: var(--muted); }
.bar-track {
    height: 18px; border-radius: 999px;
    background: #e9eef4; overflow: hidden; display: flex;
}
.bar-gold   { background: linear-gradient(90deg, var(--gold-300), var(--gold-500)); }
.bar-copper { background: linear-gradient(90deg, #d08a4e, var(--copper)); }
.bar-legend { display: flex; gap: 22px; margin-top: 10px; font-size: 13px; color: var(--text); }
.legend-dot {
    display: inline-block; width: 11px; height: 11px;
    border-radius: 50%; margin-right: 7px;
}

/* ---------- workflow timeline ---------- */
.flow {
    display: flex; gap: 16px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 10px rgba(11, 42, 71, 0.05);
}
.flow-num {
    min-width: 36px; height: 36px; border-radius: 50%;
    background: linear-gradient(135deg, var(--navy-700), var(--navy-800));
    color: var(--gold-300); font-weight: 800;
    display: flex; align-items: center; justify-content: center;
}
.flow-title { font-weight: 700; color: var(--navy-800); font-size: 16px; }
.flow-text  { color: var(--muted); font-size: 14px; margin-top: 2px; }

/* ---------- streamlit widgets ---------- */
div[data-testid="stMetric"] {
    background: #ffffff;
    padding: 16px 18px;
    border-radius: 14px;
    border: 1px solid var(--border);
    border-left: 5px solid var(--gold-500);
    box-shadow: 0 2px 10px rgba(11, 42, 71, 0.05);
}
div[data-testid="stMetricLabel"] p { color: var(--muted); font-weight: 600; }
div[data-testid="stMetricValue"] { color: var(--navy-800); font-weight: 800; }

[data-testid="stForm"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 2px 10px rgba(11, 42, 71, 0.05);
}
[data-testid="stNumberInput"] label p { font-weight: 600; color: var(--navy-800); }
[data-testid="stNumberInput"] div[data-baseweb="input"] {
    border-radius: 10px;
}
[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {
    border-color: var(--gold-500) !important;
    box-shadow: 0 0 0 2px rgba(201, 154, 46, 0.25);
}

/* all primary action buttons (form submit, normal, download) */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button,
button[data-testid="stBaseButton-secondaryFormSubmit"],
button[data-testid="stBaseButton-secondary"] {
    background: linear-gradient(135deg, var(--gold-400), var(--gold-500)) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 46px;
    font-weight: 700 !important;
    letter-spacing: 0.3px;
    box-shadow: 0 4px 14px rgba(201, 154, 46, 0.35);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton button:hover,
.stDownloadButton button:hover,
[data-testid="stFormSubmitButton"] button:hover,
button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background: linear-gradient(135deg, var(--gold-500), #a97416) !important;
    color: #ffffff !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(201, 154, 46, 0.45);
}
.stButton button p, .stDownloadButton button p,
[data-testid="stFormSubmitButton"] button p { color: #ffffff !important; }

[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}
hr { border-color: var(--border) !important; }
.footer-note { text-align: center; color: var(--muted); font-size: 12.5px; padding-top: 4px; }
</style>
""", unsafe_allow_html=True)


# =========================================
# SMALL UI HELPERS  (display only - no analysis logic)
# =========================================

def esc(value):
    """Escape any value so it is safe inside HTML."""
    return html.escape(str(value))


def section(number, title, description=""):
    st.markdown(
        f"""
        <div class="sec">
            <div class="sec-num">{esc(number)}</div>
            <div class="sec-title">{esc(title)}</div>
        </div>
        <div class="sec-desc">{esc(description)}</div>
        """,
        unsafe_allow_html=True
    )


def card(label, value, sub="", style=""):
    sub_html = f'<div class="card-sub">{esc(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="card {style}">
            <div class="card-label">{esc(label)}</div>
            <div class="card-value">{esc(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def purity_bar(purity):
    width = max(0.0, min(100.0, float(purity)))
    st.markdown(
        f"""
        <div class="bar-wrap">
            <div class="bar-head">
                <span class="bar-title">Purity level</span>
                <span class="bar-title">{width:.1f}% of 100%</span>
            </div>
            <div class="bar-track">
                <div class="bar-gold" style="width:{width}%"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def composition_bar(gold, copper):
    g = max(0.0, float(gold))
    c = max(0.0, float(copper))
    total = g + c if (g + c) > 0 else 1.0
    gw = g / total * 100
    cw = c / total * 100
    st.markdown(
        f"""
        <div class="bar-wrap">
            <div class="bar-head">
                <span class="bar-title">Composition estimate</span>
            </div>
            <div class="bar-track">
                <div class="bar-gold" style="width:{gw}%"></div>
                <div class="bar-copper" style="width:{cw}%"></div>
            </div>
            <div class="bar-legend">
                <span><span class="legend-dot" style="background:#e0b64d"></span>Gold {g:.1f}%</span>
                <span><span class="legend-dot" style="background:#b87333"></span>Copper {c:.1f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_stepper(slot):
    """Progress tracker for the four analysis steps."""
    metal_done = "metal_result" in st.session_state
    is_gold = (
        metal_done
        and st.session_state["metal_result"]["metal"].strip().lower() == "gold"
    )
    done = [
        metal_done,                     # 1 RGB input
        metal_done,                     # 2 metal result
        "purity_result" in st.session_state,   # 3 electrical
        "purity_result" in st.session_state,   # 4 final
    ]
    if not metal_done:
        active = 0
    elif not is_gold:
        active = 1
    elif "purity_result" not in st.session_state:
        active = 2
    else:
        active = 3

    names = ["RGB Input", "Metal Result", "Electrical Data", "Final Analysis"]
    parts = []
    for i, name in enumerate(names):
        if done[i] and i != active:
            cls, mark = "done", "✓"
        elif i == active:
            cls, mark = "active", str(i + 1)
        else:
            cls, mark = "", str(i + 1)
        parts.append(
            f'<div class="step {cls}"><div class="step-dot">{mark}</div>'
            f'<div class="step-label">{name}</div></div>'
        )
        if i < len(names) - 1:
            line_cls = "done" if done[i] and i < active else ""
            parts.append(f'<div class="step-line {line_cls}"></div>')

    slot.markdown(
        f'<div class="stepper">{"".join(parts)}</div>',
        unsafe_allow_html=True
    )


# =========================================
# LOAD TRAINED MODELS
# =========================================

@st.cache_resource
def load_models():

    base_dir = Path(__file__).resolve().parent

    metal_model = joblib.load(
        base_dir / "models" / "metal_classifier.pkl"
    )

    variant_model = joblib.load(
        base_dir / "models" / "variant_classifier.pkl"
    )

    purity_model = joblib.load(
        base_dir / "models" / "purity_model.pkl"
    )

    return metal_model, variant_model, purity_model


try:
    metal_model, variant_model, purity_model = load_models()
    models_loaded = True

except Exception as error:
    models_loaded = False
    model_error = str(error)


# =========================================
# SIDEBAR
# =========================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">💎</div>
            <div>
                <div class="brand-name">GoldSense</div>
                <div class="brand-sub">GOLD PURITY ANALYZER</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.divider()

    mode = st.radio(
        "INPUT MODE",
        ["Manual Input", "Sensor Input"]
    )

    page = st.radio(
        "NAVIGATION",
        ["Analysis Dashboard", "System Workflow"]
    )

    st.divider()

    if models_loaded:
        st.markdown(
            '<div class="status-pill"><span class="status-dot"></span>'
            'ML models loaded</div>',
            unsafe_allow_html=True
        )
    else:
        st.error("Model loading failed")


# =========================================
# HEADER
# =========================================

st.markdown(
    '<div class="crumb">MATERIAL TESTING / ANALYSIS DASHBOARD</div>',
    unsafe_allow_html=True
)
st.title("Gold Purity Analyzer")

st.markdown("""
<div class="hero">
    <div class="hero-tag">IoT &nbsp;•&nbsp; MACHINE LEARNING &nbsp;•&nbsp; TCS3200</div>
    <h2>Intelligent Gold Analysis<br>
    <span class="gold">Measure. Analyze. Identify.</span></h2>
    <p>Analyze metal type, gold variant and electrical karat
    using your trained machine learning models.</p>
</div>
""", unsafe_allow_html=True)


if not models_loaded:

    st.error("Unable to load the trained models.")

    st.code(model_error)

    st.info(
        "Check that all three model files exist inside the "
        "models folder and that their filenames are correct."
    )

    st.stop()


# =========================================
# SYSTEM WORKFLOW PAGE
# =========================================

if page == "System Workflow":

    section("⚙", "System Processing Workflow",
            "How a sample moves through the three models.")

    workflow = [
        ("RGB acquisition",
         "Enter RGB values manually now. Sensor readings can be connected later."),
        ("Model 1 — Metal Detection",
         "Classify the metal using the trained RGB model."),
        ("Model 2 — Gold Variant Classification",
         "If the metal is classified as gold, predict its variant from the same RGB values."),
        ("Electrical measurements",
         "Enter length, area, current and voltage."),
        ("Resistance calculation",
         "Calculate resistance using R = V / I."),
        ("Model 3 — Karat Prediction",
         "Predict karat using the five features and their exact column names used in your existing code."),
        ("Final results",
         "Calculate the estimated purity, composition, alloy classification and RGB hexadecimal colour."),
    ]

    for i, (title, text) in enumerate(workflow, start=1):
        st.markdown(
            f"""
            <div class="flow">
                <div class="flow-num">{i}</div>
                <div>
                    <div class="flow-title">{esc(title)}</div>
                    <div class="flow-text">{esc(text)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "The interface uses your existing utility functions "
        "for resistance, purity, composition, alloy and colour."
    )


# =========================================
# ANALYSIS DASHBOARD
# =========================================

elif mode == "Manual Input":

    # progress tracker is drawn at the end of this block,
    # after the session state has been updated for this run
    stepper_slot = st.empty()

    section("1", "RGB Metal Detection",
            "Enter the colour readings from your TCS3200 sensor "
            "or use RGB values from your dataset.")

    with st.form("rgb_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            R = st.number_input(
                "Red (R)",
                min_value=0,
                max_value=255,
                value=180
            )

        with col2:
            G = st.number_input(
                "Green (G)",
                min_value=0,
                max_value=255,
                value=140
            )

        with col3:
            B = st.number_input(
                "Blue (B)",
                min_value=0,
                max_value=255,
                value=50
            )

        rgb_submitted = st.form_submit_button(
            "Detect Metal",
            use_container_width=True
        )

    # -------------------------------------
    # MODEL 1 AND MODEL 2
    # -------------------------------------

    if rgb_submitted:

        rgb_input = pd.DataFrame(
            [[R, G, B]],
            columns=["R", "G", "B"]
        )

        try:

            metal_prediction = metal_model.predict(
                rgb_input
            )[0]

            metal = str(metal_prediction)

            st.session_state["metal_result"] = {
                "metal": metal,
                "R": R,
                "G": G,
                "B": B
            }

            # Clear results from the previous sample.
            st.session_state.pop("variant_result", None)
            st.session_state.pop("purity_result", None)

            if metal.strip().lower() == "gold":

                variant_prediction = variant_model.predict(
                    rgb_input
                )[0]

                st.session_state["variant_result"] = str(
                    variant_prediction
                )

            else:

                st.session_state.pop(
                    "variant_result", None
                )

        except Exception as error:

            st.error(f"Metal prediction failed: {error}")

    # -------------------------------------
    # DISPLAY METAL RESULT
    # -------------------------------------

    if "metal_result" in st.session_state:

        result = st.session_state["metal_result"]

        metal = result["metal"]
        R = result["R"]
        G = result["G"]
        B = result["B"]

        st.divider()
        section("2", "Metal Detection Result",
                "Output of Model 1 for the colour values entered above.")

        hex_color = rgb_to_hex(R, G, B)

        col1, col2, col3 = st.columns(3)

        with col1:
            card("Detected Metal", metal, style="accent")

        with col2:
            card("RGB Values", f"{R}, {G}, {B}", style="accent")

        with col3:
            card("HEX Colour", str(hex_color), style="accent")

        st.markdown(
            f"""
            <div class="swatch" style="background: {esc(hex_color)};"></div>
            """,
            unsafe_allow_html=True
        )

        if metal.strip().lower() != "gold":

            st.error(
                f"The model classified this sample as "
                f"**{metal}**. Gold-specific analysis has stopped."
            )

            st.info(
                "Enter a new sample's RGB values to analyse it."
            )

        else:

            st.success("The model classified this sample as Gold.")

            variant = st.session_state.get(
                "variant_result", "Unavailable"
            )

            st.markdown(
                f"""
                <div class="variant">
                    <div class="variant-badge">{esc(variant)}</div>
                    <div class="variant-text">Predicted gold variant (Model 2)</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.divider()
            section("3", "Electrical Measurements",
                    "Enter the electrical and physical measurements "
                    "to estimate the karat.")

            with st.form("electrical_form"):

                c1, c2 = st.columns(2)

                with c1:

                    length = st.number_input(
                        "Length (m)",
                        min_value=0.0,
                        value=0.0762,
                        format="%.6f"
                    )

                    current = st.number_input(
                        "Current (A)",
                        min_value=0.0,
                        value=0.1,
                        format="%.6f"
                    )

                with c2:

                    area = st.number_input(
                        "Area (m²)",
                        min_value=0.0,
                        value=0.00000476,
                        format="%.8f"
                    )

                    voltage = st.number_input(
                        "Voltage (V)",
                        min_value=0.0,
                        value=1.0,
                        format="%.6f"
                    )

                electrical_submitted = st.form_submit_button(
                    "Calculate Resistance & Predict Purity",
                    use_container_width=True
                )

            # ---------------------------------
            # MODEL 3 — ELECTRICAL KARAT
            # ---------------------------------

            if electrical_submitted:

                if length <= 0:
                    st.error(
                        "Length must be greater than zero."
                    )

                elif area <= 0:
                    st.error(
                        "Area must be greater than zero."
                    )

                elif current <= 0:
                    st.error(
                        "Current must be greater than zero."
                    )

                else:

                    try:

                        resistance = calculate_resistance(
                            voltage,
                            current
                        )

                        electrical_input = pd.DataFrame(
                            [[
                                length,
                                area,
                                current,
                                voltage,
                                resistance
                            ]],
                            columns=[
                                "Length_m",
                                "Area_m2",
                                "Current_A",
                                "Voltage_V",
                                "Resistance_Ohm"
                            ]
                        )

                        predicted_karat = (
                            purity_model.predict(
                                electrical_input
                            )[0]
                        )

                        karat = int(predicted_karat)

                        purity = karat_to_purity(karat)

                        if purity is None:
                            purity = (karat / 24) * 100

                        gold_percentage, copper_percentage = (
                            estimate_composition(karat)
                        )

                        if gold_percentage is None:
                            gold_percentage = purity

                        if copper_percentage is None:
                            copper_percentage = round(
                                100 - purity, 1
                            )

                        alloy = classify_alloy(karat)

                        st.session_state["purity_result"] = {
                            "length": length,
                            "area": area,
                            "current": current,
                            "voltage": voltage,
                            "resistance": resistance,
                            "karat": karat,
                            "purity": purity,
                            "gold_percentage": gold_percentage,
                            "copper_percentage": copper_percentage,
                            "alloy": alloy
                        }

                    except Exception as error:

                        st.error(
                            f"Purity prediction failed: {error}"
                        )

            # ---------------------------------
            # FINAL RESULT DASHBOARD
            # ---------------------------------

            if "purity_result" in st.session_state:

                result = st.session_state["purity_result"]

                st.divider()
                section("4", "Final Gold Purity Analysis",
                        "Combined output of the three models.")

                m1, m2, m3 = st.columns(3)

                with m1:
                    card(
                        "Estimated Purity",
                        f'{result["purity"]:.1f}%',
                        style="good"
                    )

                with m2:
                    card(
                        "Predicted Karat",
                        f'{result["karat"]}K',
                        style="good"
                    )

                with m3:
                    card(
                        "Resistance",
                        f'{result["resistance"]:.4f} Ω',
                        style="good"
                    )

                purity_bar(result["purity"])

                st.markdown("#### Composition Estimate")

                c1, c2, c3 = st.columns(3)

                with c1:
                    card(
                        "Gold Composition",
                        f'{result["gold_percentage"]:.1f}%',
                        style="accent"
                    )

                with c2:
                    card(
                        "Copper Composition",
                        f'{result["copper_percentage"]:.1f}%',
                        style="accent"
                    )

                with c3:
                    card(
                        "Alloy Classification",
                        str(result["alloy"]),
                        style="accent"
                    )

                composition_bar(
                    result["gold_percentage"],
                    result["copper_percentage"]
                )

                st.markdown("#### Sample Details")

                details = pd.DataFrame({
                    "Measurement": [
                        "Detected Metal",
                        "Detected Colour",
                        "RGB Values",
                        "HEX Colour",
                        "Gold Variant",
                        "Length (m)",
                        "Area (m²)",
                        "Current (A)",
                        "Voltage (V)",
                        "Resistance (Ω)",
                        "Estimated Purity (%)",
                        "Predicted Karat",
                        "Gold Composition (%)",
                        "Copper Composition (%)",
                        "Alloy Classification"
                    ],
                    "Result": [
                        metal,
                        "Gold / Yellow",
                        f"({R}, {G}, {B})",
                        str(rgb_to_hex(R, G, B)),
                        str(variant),
                        result["length"],
                        result["area"],
                        result["current"],
                        result["voltage"],
                        result["resistance"],
                        result["purity"],
                        f'{result["karat"]}K',
                        result["gold_percentage"],
                        result["copper_percentage"],
                        str(result["alloy"])
                    ]
                })

                st.dataframe(
                    details,
                    use_container_width=True,
                    hide_index=True
                )

                st.success(
                    "Analysis completed using the connected models."
                )

                st.download_button(
                    "Download Analysis CSV",
                    data=details.to_csv(index=False),
                    file_name="gold_purity_analysis.csv",
                    mime="text/csv",
                    use_container_width=True
                )

    # draw the progress tracker now that this run's state is final
    render_stepper(stepper_slot)


# =========================================
# FUTURE HARDWARE INPUT MODE
# =========================================

else:

    section("📡", "Sensor Input Mode",
            "Reserved for future hardware integration.")

    st.info(
        "This mode is reserved for future hardware integration. "
        "Live sensor readings are not connected yet."
    )

    st.markdown("#### Planned Sensor Readings")

    c1, c2, c3 = st.columns(3)

    with c1:
        card("Red (R)", "Waiting")
        card("Green (G)", "Waiting")

    with c2:
        card("Blue (B)", "Waiting")
        card("Voltage (V)", "Waiting")

    with c3:
        card("Current (A)", "Waiting")
        card("Resistance (Ω)", "Waiting")

    st.markdown("#### Planned Hardware Integration")

    plan = [
        "Read RGB measurements from the TCS3200 colour sensor.",
        "Acquire voltage and current from suitable sensing circuits.",
        "Receive readings from the microcontroller through a supported communication interface.",
        "Send RGB readings to Models 1 and 2 as appropriate.",
        "Calculate resistance and send the correct electrical features to Model 3.",
        "Display the analysis results.",
    ]

    for i, text in enumerate(plan, start=1):
        st.markdown(
            f"""
            <div class="flow">
                <div class="flow-num">{i}</div>
                <div class="flow-text" style="margin-top:7px;">{esc(text)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================
# FOOTER
# =========================================

st.divider()

st.markdown(
    '<div class="footer-note">GoldSense &nbsp;|&nbsp; IoT-Enabled Gold Purity '
    'Analysis and Impurity Detection Using Machine Learning</div>',
    unsafe_allow_html=True
)
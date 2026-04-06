import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="House Price Predictor", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

*, html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    box-sizing: border-box;
}

/* ── Dark background everywhere ── */
.stApp, section[data-testid="stSidebar"], .main, div[data-testid="stAppViewContainer"] {
    background-color: #111214 !important;
    color: #e2e2e2 !important;
}
div[data-testid="stVerticalBlock"], div[data-testid="column"] {
    background-color: transparent !important;
}

#MainMenu, footer, header { visibility: hidden; }

/* ── All input widgets — dark style ── */
div[data-baseweb="select"] > div {
    background-color: #1e2025 !important;
    border: 1px solid #2e3138 !important;
    border-radius: 5px !important;
    color: #e2e2e2 !important;
}
div[data-baseweb="select"] * { color: #e2e2e2 !important; background-color: transparent !important; }
div[data-baseweb="popover"] > div,
ul[data-baseweb="menu"] {
    background-color: #1e2025 !important;
    border: 1px solid #2e3138 !important;
}
li[role="option"]:hover { background-color: #2a2d35 !important; }

div[data-baseweb="input"] > div {
    background-color: #1e2025 !important;
    border: 1px solid #2e3138 !important;
    border-radius: 5px !important;
}
input {
    color: #e2e2e2 !important;
    background-color: #1e2025 !important;
}

/* number input buttons */
button[data-baseweb="button"] {
    background-color: #2a2d35 !important;
    color: #e2e2e2 !important;
    border: none !important;
}

label {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #888 !important;
    letter-spacing: 0.3px !important;
}

/* ── Checkbox ── */
div[data-testid="stCheckbox"] label {
    font-size: 13px !important;
    color: #aaa !important;
    font-weight: 400 !important;
}
div[data-testid="stCheckbox"] span[data-testid="stWidgetLabel"] p {
    color: #aaa !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #111214; }
::-webkit-scrollbar-thumb { background: #2e3138; border-radius: 3px; }

/* ── Button ── */
.stButton > button {
    background-color: #4f7eff !important;
    color: #fff !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 10px 28px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    letter-spacing: 0.6px !important;
    width: auto !important;
    min-width: 160px !important;
    margin-top: 12px !important;
    display: inline-block !important;
}
.stButton > button:hover { background-color: #3a6aee !important; }
div[data-testid="stButton"] { text-align: left !important; }

/* ── Typography ── */
.pg-title {
    font-family: 'DM Serif Display', serif !important;
    font-size: 40px;
    color: #f0f0f0;
    letter-spacing: -0.5px;
    line-height: 1.1;
    margin-bottom: 4px;
}
.pg-sub {
    font-size: 13px;
    color: #555;
    font-weight: 300;
    margin-bottom: 36px;
}
.sec-head {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: #444;
    padding-bottom: 10px;
    border-bottom: 1px solid #1e2025;
    margin-bottom: 18px;
}

/* ── Panel card (form wrapper) ── */
.panel-card {
    background: #16181d;
    border: 1px solid #1e2228;
    border-radius: 10px;
    padding: 26px 22px 22px;
}

/* ── Prediction card ── */
.pred-card {
    background: #16181d;
    border: 1px solid #1e2228;
    border-radius: 10px;
    padding: 36px 32px 28px;
    margin-bottom: 14px;
}
.pred-eyebrow {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    color: #444;
    margin-bottom: 12px;
}
.pred-price {
    font-family: 'DM Serif Display', serif;
    font-size: 52px;
    color: #f0f0f0;
    line-height: 1;
    margin-bottom: 6px;
}
.pred-psf { font-size: 13px; color: #555; font-weight: 300; margin-bottom: 22px; }
.tag-wrap { display: flex; flex-wrap: wrap; gap: 6px; }
.tag {
    background: #1e2025;
    color: #666;
    font-size: 11px;
    padding: 4px 11px;
    border-radius: 3px;
    border: 1px solid #2a2d35;
}

/* ── Summary row ── */
.sum-row {
    display: flex;
    gap: 0;
    border: 1px solid #1e2228;
    border-radius: 8px;
    overflow: hidden;
    background: #16181d;
}
.sum-cell {
    flex: 1;
    padding: 16px 18px;
    border-right: 1px solid #1e2228;
}
.sum-cell:last-child { border-right: none; }
.sum-label { font-size: 10px; color: #444; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 5px; }
.sum-value { font-size: 22px; font-family: 'DM Serif Display', serif; color: #e2e2e2; }

/* ── Empty placeholder ── */
.empty-box {
    border: 1px dashed #222;
    border-radius: 10px;
    padding: 60px 32px;
    text-align: center;
    color: #333;
    font-size: 14px;
    background: #16181d;
    line-height: 2;
}

/* ── Comparison cards ── */
.cmp-card {
    background: #16181d;
    border: 1px solid #1e2228;
    border-radius: 10px;
    padding: 30px 22px;
    text-align: center;
    height: 100%;
}
.cmp-eyebrow { font-size: 10px; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; color: #444; margin-bottom: 10px; }
.cmp-price { font-family: 'DM Serif Display', serif; font-size: 36px; color: #f0f0f0; }
.cmp-sub { font-size: 12px; color: #555; margin-top: 8px; line-height: 1.9; }

.win-card {
    background: #4f7eff18;
    border: 1px solid #4f7eff44;
    border-radius: 10px;
    padding: 30px 22px;
    text-align: center;
    height: 100%;
}
.win-eyebrow { font-size: 10px; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; color: #4f7eff88; margin-bottom: 10px; }
.win-name { font-family: 'DM Serif Display', serif; font-size: 30px; color: #a0bcff; }
.win-diff { font-size: 12px; color: #555; margin-top: 8px; }

.divider { border: none; border-top: 1px solid #1a1c21; margin: 48px 0 36px; }

/* ── Dataframe dark ── */
div[data-testid="stDataFrame"] { border: 1px solid #1e2228 !important; border-radius: 8px !important; overflow: hidden; }
div[data-testid="stDataFrame"] * { background-color: #16181d !important; color: #aaa !important; }
</style>
""", unsafe_allow_html=True)


# ── Model ────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv('train.csv')
    dm = pd.get_dummies(df, columns=['Location','BHK','Floor','Facing','Parking','Property_Type','Lift'])
    X  = dm.drop('Price', axis=1)
    y  = dm['Price']
    Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=42)
    m  = LinearRegression().fit(Xt, yt)
    return m, X.columns.tolist()

model, fcols = load_model()

def predict(area, location, bhk, bathrooms, floor, facing,
            parking, lift, prop, school, hospital, mall, metro):
    r = {c: 0 for c in fcols}
    r['Area_sqft']     = area
    r['Bedrooms']      = {'1BHK':1,'2BHK':2,'3BHK':3,'4BHK+':4}[bhk]
    r['Bathrooms']     = bathrooms
    r['Near_School']   = int(school)
    r['Near_Hospital'] = int(hospital)
    r['Near_Mall']     = int(mall)
    r['Near_Metro']    = int(metro)
    for c in fcols:
        if c == f'Location_{location}':  r[c] = 1
        if c == f'BHK_{bhk}':           r[c] = 1
        if c == f'Floor_{floor}':        r[c] = 1
        if c == f'Facing_{facing}':      r[c] = 1
        if c == f'Parking_{parking}':    r[c] = 1
        if c == f'Property_Type_{prop}': r[c] = 1
        if c == f'Lift_{lift}':          r[c] = 1
    return model.predict(pd.DataFrame([r]))[0]


def form(pfx, heading):
    st.markdown(f'<div class="sec-head">{heading}</div>', unsafe_allow_html=True)
    area     = st.number_input("Area (sq ft)", 200, 10000, 1000, 50, key=f"{pfx}_area")
    location = st.selectbox("Location", ['Andheri','Bandra','Powai','Thane','Borivali',
                             'Dadar','Kurla','Malad','Goregaon','Kandivali'], key=f"{pfx}_loc")
    c1, c2 = st.columns(2)
    with c1: bhk       = st.selectbox("BHK",       ['1BHK','2BHK','3BHK','4BHK+'], key=f"{pfx}_bhk")
    with c2: bathrooms = st.selectbox("Bathrooms", [1,2,3,4], key=f"{pfx}_bath")
    c3, c4 = st.columns(2)
    with c3: floor  = st.selectbox("Floor",  ['Ground','1st','2nd','3rd','4th','5th','6th+'], key=f"{pfx}_floor")
    with c4: facing = st.selectbox("Facing", ['North','South','East','West'], key=f"{pfx}_face")
    c5, c6 = st.columns(2)
    with c5: parking = st.selectbox("Parking", ['None','Bike','Car','Both'], key=f"{pfx}_park")
    with c6: lift    = st.selectbox("Lift",    ['Yes','No'], key=f"{pfx}_lift")
    prop = st.selectbox("Property Type", ['Apartment','Independent House','Villa','Studio'], key=f"{pfx}_prop")
    st.markdown('<div class="sec-head" style="margin-top:20px">Nearby Facilities</div>', unsafe_allow_html=True)
    cb1, cb2 = st.columns(2)
    with cb1:
        school   = st.checkbox("School",   key=f"{pfx}_sch")
        hospital = st.checkbox("Hospital", key=f"{pfx}_hosp")
    with cb2:
        mall  = st.checkbox("Mall",  key=f"{pfx}_mall")
        metro = st.checkbox("Metro", key=f"{pfx}_metro")
    return area, location, bhk, bathrooms, floor, facing, parking, lift, prop, school, hospital, mall, metro


# ════════════════════════════════════════════
#  HEADER
# ════════════════════════════════════════════
st.markdown('<div class="pg-title">House Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="pg-sub">Enter property details to estimate current market value</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════
col_l, col_r = st.columns([1, 2], gap="large")

with col_l:
    inp = form("m", "Property Details")
    if st.button("Estimate Price", key="btn_m"):
        st.session_state.mp = predict(*inp)
        st.session_state.mi = inp

with col_r:
    st.markdown('<div class="sec-head">Valuation</div>', unsafe_allow_html=True)
    if 'mp' in st.session_state:
        p, i = st.session_state.mp, st.session_state.mi
        psf  = p / i[0] if i[0] else 0
        nb   = [n for n, f in zip(['School','Hospital','Mall','Metro'], i[9:13]) if f]
        st.markdown(f"""
        <div class="pred-card">
            <div class="pred-eyebrow">Predicted Market Value</div>
            <div class="pred-price">&#8377;&nbsp;{p:,.0f}</div>
            <div class="pred-psf">&#8377; {psf:,.0f} &nbsp;/&nbsp; sq ft</div>
            <div class="tag-wrap">
                <span class="tag">{i[1]}</span><span class="tag">{i[2]}</span>
                <span class="tag">{i[8]}</span><span class="tag">Floor {i[4]}</span>
                <span class="tag">{i[5]} Facing</span><span class="tag">Parking {i[6]}</span>
                <span class="tag">Lift {i[7]}</span>
                {''.join(f'<span class="tag">{n}</span>' for n in nb)}
            </div>
        </div>
        <div class="sum-row">
            <div class="sum-cell">
                <div class="sum-label">Area</div>
                <div class="sum-value">{i[0]:,}<span style="font-size:12px;color:#444;font-family:'DM Sans',sans-serif"> sqft</span></div>
            </div>
            <div class="sum-cell">
                <div class="sum-label">Bathrooms</div>
                <div class="sum-value">{i[3]}</div>
            </div>
            <div class="sum-cell">
                <div class="sum-label">BHK</div>
                <div class="sum-value">{i[2]}</div>
            </div>
            <div class="sum-cell">
                <div class="sum-label">Location</div>
                <div class="sum-value" style="font-size:16px;padding-top:3px">{i[1]}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="empty-box">
            Fill in the property details<br>and click <strong style="color:#555">Estimate Price</strong>
        </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
#  COMPARISON
# ════════════════════════════════════════════
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown('<div class="pg-title" style="font-size:32px">Compare Properties</div>', unsafe_allow_html=True)
st.markdown('<div class="pg-sub">Side-by-side valuation of two different properties</div>', unsafe_allow_html=True)

ca, cb = st.columns(2, gap="large")
with ca: ia = form("a", "Property A")
with cb: ib = form("b", "Property B")

if st.button("Run Comparison", key="btn_cmp"):
    st.session_state.cpa = predict(*ia)
    st.session_state.cpb = predict(*ib)
    st.session_state.cia = ia
    st.session_state.cib = ib

if 'cpa' in st.session_state:
    pa, pb = st.session_state.cpa, st.session_state.cpb
    a,  b  = st.session_state.cia, st.session_state.cib
    diff   = abs(pa - pb)
    winner = "Property A" if pa < pb else "Property B"
    pct    = diff / max(pa, pb) * 100

    st.markdown('<div class="sec-head" style="margin-top:32px">Result</div>', unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3, gap="medium")
    with r1:
        st.markdown(f"""
        <div class="cmp-card">
            <div class="cmp-eyebrow">Property A</div>
            <div class="cmp-price">&#8377;&nbsp;{pa:,.0f}</div>
            <div class="cmp-sub">{a[1]} &middot; {a[2]} &middot; {a[8]}<br>&#8377; {pa/a[0]:,.0f} / sq ft</div>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""
        <div class="win-card">
            <div class="win-eyebrow">Lower Price</div>
            <div class="win-name">{winner}</div>
            <div class="win-diff">cheaper by &#8377; {diff:,.0f} &nbsp;({pct:.1f}%)</div>
        </div>""", unsafe_allow_html=True)
    with r3:
        st.markdown(f"""
        <div class="cmp-card">
            <div class="cmp-eyebrow">Property B</div>
            <div class="cmp-price">&#8377;&nbsp;{pb:,.0f}</div>
            <div class="cmp-sub">{b[1]} &middot; {b[2]} &middot; {b[8]}<br>&#8377; {pb/b[0]:,.0f} / sq ft</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-head" style="margin-top:30px">Detailed Breakdown</div>', unsafe_allow_html=True)
    tbl = pd.DataFrame({
        'Feature':    ['Area (sq ft)','Location','BHK','Bathrooms','Floor',
                       'Facing','Parking','Lift','Property Type','Predicted Price'],
        'Property A': [f"{a[0]:,}", a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], f'Rs. {pa:,.0f}'],
        'Property B': [f"{b[0]:,}", b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], f'Rs. {pb:,.0f}'],
    })
    st.dataframe(tbl, use_container_width=True, hide_index=True)
"""Look and feel: burgundy background, burnt-orange highlights, white text, gentle animation."""
import streamlit as st

CSS = """<style>
.stApp{background:linear-gradient(160deg,#641E32 0%,#54182a 100%);}
[data-testid="stSidebar"]{background:#4E1727;border-right:1px solid rgba(184,74,36,.55);}
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes sweep{from{width:0}to{width:70px}}
.block-container{animation:fadeUp .6s ease both;padding-top:2.2rem;max-width:1250px;}
h1,h2,h3,h4,p,label,li{color:#fff;}
.hero h1{margin:0;font-size:2rem;font-weight:700;letter-spacing:-.01em;}
.hero p{margin:.2rem 0 0;color:rgba(255,255,255,.72);}
.hero:after{content:"";display:block;height:3px;width:70px;background:#B84A24;border-radius:2px;margin:.7rem 0 1.2rem;animation:sweep .9s ease both;}
.kpi{display:flex;flex-wrap:wrap;border-top:1px solid rgba(255,255,255,.2);border-bottom:1px solid rgba(255,255,255,.2);margin:.2rem 0 1.4rem;}
.kpi div{flex:1;min-width:150px;padding:14px 18px;border-left:1px solid rgba(255,255,255,.12);animation:fadeUp .7s ease both;transition:background .25s;}
.kpi div:first-child{border-left:0;}
.kpi div:nth-child(2){animation-delay:.07s}.kpi div:nth-child(3){animation-delay:.14s}
.kpi div:nth-child(4){animation-delay:.21s}.kpi div:nth-child(5){animation-delay:.28s}.kpi div:nth-child(6){animation-delay:.35s}
.kpi div:hover{background:rgba(184,74,36,.22);}
.kpi b{display:block;font-size:1.8rem;font-weight:700;color:#fff;line-height:1.2;}
.kpi span{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;color:rgba(255,255,255,.66);}
.badge{display:inline-block;padding:.35rem 1rem;border-radius:999px;font-weight:700;color:#2b0d17;animation:fadeUp .5s ease both;}
.note{border-left:3px solid #B84A24;padding:.4rem .9rem;background:rgba(0,0,0,.18);border-radius:0 8px 8px 0;margin:.5rem 0 1rem;color:rgba(255,255,255,.88);}
.stButton>button,[data-testid="stFormSubmitButton"] button,[data-testid="stDownloadButton"] button{background:#B84A24;color:#fff;border:0;border-radius:8px;transition:transform .15s,box-shadow .2s;}
.stButton>button:hover,[data-testid="stFormSubmitButton"] button:hover,[data-testid="stDownloadButton"] button:hover{transform:translateY(-1px);box-shadow:0 6px 18px rgba(184,74,36,.5);color:#fff;}
</style>"""

RISK_COLORS = {"Low": "#F3E3D0", "Medium": "#E8A25F", "High": "#FF6B35"}


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle=""):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi_strip(items):
    html = "".join(f"<div><span>{label}</span><b>{value}</b></div>" for label, value in items)
    st.markdown(f'<div class="kpi">{html}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def badge(level):
    st.markdown(f'<span class="badge" style="background:{RISK_COLORS[level]}">{level} risk</span>',
                unsafe_allow_html=True)


def style(fig, height=340):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#FFFFFF"), margin=dict(l=10, r=10, t=45, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)"), transition=dict(duration=500),
                      colorway=["#FF6B35", "#F3E3D0", "#E8A25F", "#B84A24"])
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.10)", zeroline=False)
    return fig


def show(fig, height=340):
    fig = style(fig, height)
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:                      # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)

import io
import os
from collections import Counter
from xml.sax.saxutils import escape

import gdown
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pypdf import PdfReader
from scapy.all import PcapReader, IP, IPv6, TCP, UDP, DNS, DNSQR
from llm import explain_answer

st.set_page_config(page_title="AI-SOC Threat Analyzer", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
:root { --navy:#07172b; --panel:#102744; --panel2:#163554; --blue:#9cc9ff; --blue2:#5da8f5; --line:#315578; --text:#eaf4ff; }
.stApp { background:var(--navy); color:var(--text); font-size:20px; }
[data-testid="stHeader"] { background:rgba(7,23,43,.96); }
[data-testid="stSidebar"] { background:#0b2039; border-right:1px solid var(--line); min-width:290px; width:290px; }
[data-testid="stSidebar"] > div:first-child { padding:1.4rem 1rem; }
[data-testid="stSidebar"] * { color:var(--text); }
h1 { color:var(--blue) !important; font-size:2.7rem !important; line-height:1.15; }
h2 { color:var(--blue) !important; font-size:2.15rem !important; }
h3 { color:var(--blue) !important; font-size:1.65rem !important; }
p, label, [data-testid="stMarkdownContainer"] { color:var(--text); font-size:20px; }
small, [data-testid="stCaptionContainer"] { color:#b9d7f6 !important; font-size:17px !important; }
[data-testid="stSidebar"] .stButton > button {
 width:100%; min-height:62px; text-align:left; font-size:22px; font-weight:700;
 border-radius:12px; padding:13px 16px; background:var(--panel); color:var(--blue);
 border:1px solid var(--line); transition:all .18s ease;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stButton > button:focus,
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
 background:var(--blue2); color:var(--navy); border-color:var(--blue);
}
.stButton > button, .stDownloadButton > button {
 min-height:54px; font-size:20px; font-weight:700; background:var(--panel2);
 color:var(--blue); border:1px solid var(--blue2); border-radius:11px; transition:all .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { background:var(--blue); color:var(--navy); border-color:var(--blue); }
[data-testid="stMetric"] { background:linear-gradient(145deg,#102744,#163554); border:1px solid var(--line); padding:22px; border-radius:14px; min-height:132px; }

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

st.set_page_config(page_title="AI SOC Threat Analyzer", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {
  --bg:#07111f; --surface:#0d1d30; --surface2:#122943; --surface3:#183653;
  --accent:#56d6c2; --accent2:#72a7ff; --text:#edf5ff; --muted:#9db2ca;
  --border:rgba(139,180,220,.18); --danger:#ff7185;
}
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 12% 0%, #142e49 0%, var(--bg) 42%); color:var(--text); }
[data-testid="stHeader"] { background:rgba(7,17,31,.82); }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b1b2d,#081523); border-right:1px solid var(--border); min-width:270px; }
[data-testid="stSidebar"] > div:first-child { padding:1.5rem 1rem; }
[data-testid="stSidebar"] * { color:var(--text); }
[data-testid="stSidebar"] .stButton > button {
  width:100%; min-height:58px; text-align:left; padding:14px 17px;
  border-radius:13px; border:1px solid var(--border); background:#10243a;
  color:#c8ddf4; font-size:17px; font-weight:700; transition:all .2s ease;
}
[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background:linear-gradient(110deg,#1d5360,#1b4164); border-color:var(--accent);
  color:#ffffff; transform:translateX(3px);
}
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:var(--text) !important; letter-spacing:-.5px; }
h1 { font-size:2.45rem !important; font-weight:700 !important; }
h2 { font-size:1.75rem !important; }
h3 { font-size:1.2rem !important; }
p, label, [data-testid="stMarkdownContainer"] { color:var(--text); }
[data-testid="stCaptionContainer"] { color:var(--muted) !important; }
.stButton > button, .stDownloadButton > button {
  min-height:48px; border-radius:11px; border:1px solid rgba(86,214,194,.45);
  background:linear-gradient(110deg,#164d59,#1b4164); color:white; font-weight:700;
  transition:all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:var(--accent); color:white; filter:brightness(1.15); transform:translateY(-1px);
}
[data-testid="stMetric"] {
  background:linear-gradient(145deg,rgba(19,48,73,.95),rgba(13,29,48,.95));
  border:1px solid var(--border); padding:19px 21px; border-radius:16px; min-height:125px;
  box-shadow:0 12px 30px rgba(0,0,0,.14);
}
[data-testid="stMetricLabel"] { color:var(--muted) !important; font-size:14px !important; }
[data-testid="stMetricValue"] { color:var(--accent) !important; font-family:'Space Grotesk',sans-serif; font-size:32px !important; }
[data-testid="stFileUploader"] section, [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
  background:rgba(16,39,62,.78) !important; color:var(--text) !important;
  border:1px dashed rgba(86,214,194,.55) !important; border-radius:16px;
}
[data-testid="stFileUploader"] section * { color:var(--text) !important; }
.stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] {
  background:#10243a !important; color:var(--text) !important;
  border:1px solid var(--border) !important; border-radius:10px;
}
.stTextInput label, .stTextArea label { color:#b9d0e8 !important; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
  border:1px solid var(--border); border-radius:14px; overflow:hidden;
}
[data-testid="stExpander"] { background:rgba(13,29,48,.8); border:1px solid var(--border); border-radius:13px; }
[data-testid="stExpander"] summary { color:var(--accent); font-weight:700; }
[data-testid="stAlert"] { border-radius:12px; }
hr { border-color:var(--border); }
.hero {
  padding:28px 30px; border-radius:22px; margin:4px 0 24px;
  background:linear-gradient(115deg,rgba(20,72,83,.92),rgba(18,42,69,.96) 60%,rgba(21,38,62,.96));
  border:1px solid rgba(86,214,194,.28); box-shadow:0 18px 45px rgba(0,0,0,.2);
}
.eyebrow { color:#7fe7d7; font-size:12px; font-weight:800; letter-spacing:2px; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:34px; line-height:1.15; font-weight:700; margin:8px 0; color:#fff; }
.hero-copy { color:#c4d8e9; font-size:15px; max-width:760px; }
.section-kicker { color:var(--accent); font-size:12px; font-weight:800; letter-spacing:1.6px; text-transform:uppercase; }
.panel {
  background:linear-gradient(145deg,rgba(18,41,65,.92),rgba(11,27,45,.96));
  border:1px solid var(--border); border-radius:17px; padding:20px 22px; margin:8px 0 18px;
}
.pill { display:inline-block; padding:6px 11px; border-radius:30px; background:rgba(86,214,194,.12); color:#8ce9dc; border:1px solid rgba(86,214,194,.25); font-size:12px; font-weight:700; }

[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: none !important;
}

/* Permanent top navigation */
.top-nav-wrap {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 10px 0 18px;
    margin-bottom: 22px;
    border-bottom: 1px solid var(--border);
}
.top-nav-brand {
    color: #edf5ff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 800;
    white-space: nowrap;
}

/* Dark blue upload area and readable uploaded-file details */
div[data-testid="stFileUploader"] {
    background: rgba(16,39,62,.78) !important;
    border: 1px dashed rgba(86,214,194,.55) !important;
    border-radius: 16px !important;
    padding: 12px !important;
}
div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    background: #102a46 !important;
    color: #edf5ff !important;
    border: 1px dashed #56d6c2 !important;
    border-radius: 12px !important;
}
div[data-testid="stFileUploader"] *,
div[data-testid="stFileUploaderDropzone"] * {
    color: #dcecff !important;
}
div[data-testid="stFileUploader"] button {
    background: #1b4164 !important;
    color: #ffffff !important;
    border: 1px solid #56d6c2 !important;
}
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFileName"],
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
    background: #102a46 !important;
    color: #dcecff !important;
}
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] span {
    color: #c8ddf4 !important;
}

/* Force every upload surface to use the dark-blue theme */
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] > section,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
    background-color: #102a46 !important;
    color: #eaf4ff !important;
    border-color: #56d6c2 !important;
}
[data-testid="stFileUploader"] button {
    background-color: #1b4164 !important;
    color: #ffffff !important;
}
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] {
    color: #dcecff !important;
}

</style>
""", unsafe_allow_html=True)

MAX_PACKETS = 10000
MODEL_PATH = "/tmp/model_bundle.joblib"
DRIVE_ID = "1QSBGKdxnXwX1gzG1n_EO6rMAznARfDpy"
PAGES = ["Dashboard", "ML Findings", "AI Analyst"]

defaults = {
    "page": "Dashboard", "pcap_context": "", "ml_context": "",
    "flow_rows": [], "packet_lines": [], "protocol_counts": {},
    "packet_count": 0, "pcap_filename": "", "predictions": None,
    "model_input": None, "pcap_analyzed": False, "ai_answer": ""
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
# Reset any page name saved by an older version of the app.
if st.session_state.page not in PAGES:
    st.session_state.page = "Dashboard"


# ----------------------------- TOP NAVIGATION -----------------------------
st.markdown(
    """
    <div class="top-nav-wrap">
        <div class="top-nav-brand">🛡️ AI SOC <span style="color:#56d6c2;">THREAT ANALYZER</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav1, nav2, nav3 = st.columns(3, gap="medium")
for col, page, label in [
    (nav1, "Dashboard", "⌂   DASHBOARD"),
    (nav2, "ML Findings", "◈   ML FINDINGS"),
    (nav3, "AI Analyst", "✳   AI ANALYST"),
]:
    with col:
        if st.button(
            label,
            key=f"top_nav_{page.replace(' ', '_')}",
            type="primary" if st.session_state.page == page else "secondary",
            use_container_width=True,
        ):
            st.session_state.page = page
            st.rerun()

st.markdown("---")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={DRIVE_ID}"
        path = gdown.download(url, output=MODEL_PATH, quiet=False)
        if not path or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model download failed. Check Drive link sharing.")
    loaded = joblib.load(MODEL_PATH)
    if isinstance(loaded, dict):
        model = loaded.get("pipeline") or loaded.get("model")
        columns = loaded.get("feature_columns")
        label_map = loaded.get("label_map", {})
    else:
        model = loaded
        columns = getattr(model, "feature_names_in_", None)
        label_map = {}
    if model is None:
        raise ValueError("Model bundle must contain 'pipeline' or 'model'.")
    if columns is None:
        columns = getattr(model, "feature_names_in_", None)
    if columns is None:
        raise ValueError("Model feature columns were not found in the bundle.")
    return model, list(columns), label_map


def packet_ip_pair(packet):
    if IP in packet:
        return packet[IP].src, packet[IP].dst, packet[IP].ttl, packet[IP].ttl
    if IPv6 in packet:
        return packet[IPv6].src, packet[IPv6].dst, 0, 0
    return None


def extract_pcap_context(uploaded_file, max_packets=MAX_PACKETS):
    flows, packet_lines = {}, []
    protocols = Counter()
    with PcapReader(io.BytesIO(uploaded_file.getvalue())) as reader:
        try:
            for index, packet in enumerate(reader, start=1):
                if index > max_packets:
                    break
                pair = packet_ip_pair(packet)
                if not pair:
                    continue
                src, dst, src_ttl, dst_ttl = pair
                proto, sport, dport, flags, seq, window = "OTHER", 0, 0, "", 0, 0
                if TCP in packet:
                    proto = "TCP"
                    sport, dport = int(packet[TCP].sport), int(packet[TCP].dport)
                    flags, seq, window = str(packet[TCP].flags), int(packet[TCP].seq), int(packet[TCP].window)
                elif UDP in packet:
                    proto = "UDP"
                    sport, dport = int(packet[UDP].sport), int(packet[UDP].dport)
                protocols[proto] += 1
                a, b = (src, sport), (dst, dport)
                key = (a, b, proto) if a <= b else (b, a, proto)
                if key not in flows:
                    flows[key] = dict(src_ip=src, dst_ip=dst, src_port=sport, dst_port=dport,
                        proto=proto, start=float(packet.time), end=float(packet.time),
                        forward_packets=0, backward_packets=0, forward_bytes=0, backward_bytes=0,
                        forward_times=[], backward_times=[], forward_ttl=src_ttl, backward_ttl=dst_ttl,
                        syn=0, fin=0, rst=0, forward_window=window, backward_window=0,
                        forward_seq=seq, backward_seq=0)
                f = flows[key]
                forward = src == f["src_ip"] and sport == f["src_port"]
                f["end"] = float(packet.time)
                direction = "forward" if forward else "backward"
                f[f"{direction}_packets"] += 1
                f[f"{direction}_bytes"] += len(packet)
                f[f"{direction}_times"].append(float(packet.time))
                if not forward and TCP in packet:
                    f["backward_window"], f["backward_seq"] = window, seq
                f["syn"] += int("S" in flags)
                f["fin"] += int("F" in flags)
                f["rst"] += int("R" in flags)
                line = f"Packet {index}: {src}:{sport} -> {dst}:{dport}, protocol={proto}, length={len(packet)}, TCP_flags={flags or '-'}"
                if DNS in packet and packet[DNS].qd and DNSQR in packet:
                    qname = packet[DNSQR].qname
                    if isinstance(qname, bytes):
                        qname = qname.decode("utf-8", errors="replace")
                    line += f", DNS_query={qname}"
                packet_lines.append(line)
        except Exception as exc:
            raise ValueError(f"Could not read this PCAP file: {exc}") from exc

    rows = []
    for f in flows.values():
        duration = max(f["end"] - f["start"], 0)
        fc, bc = f["forward_packets"], f["backward_packets"]
        fb, bb = f["forward_bytes"], f["backward_bytes"]
        fi = [y-x for x, y in zip(f["forward_times"], f["forward_times"][1:])]
        bi = [y-x for x, y in zip(f["backward_times"], f["backward_times"][1:])]
        rows.append({
            "src_ip": f["src_ip"], "dst_ip": f["dst_ip"], "src_port": f["src_port"],
            "dst_port": f["dst_port"], "proto": f["proto"], "dur": duration,
            "spkts": fc, "dpkts": bc, "sbytes": fb, "dbytes": bb,
            "rate": (fc+bc)/duration if duration else 0,
            "sinpkt": sum(fi)/len(fi) if fi else 0, "dinpkt": sum(bi)/len(bi) if bi else 0,
            "sttl": f["forward_ttl"], "dttl": f["backward_ttl"],
            "sload": fb/duration if duration else 0, "dload": bb/duration if duration else 0,
            "sloss": 0, "dloss": 0, "swin": f["forward_window"], "dwin": f["backward_window"],
            "stcpb": f["forward_seq"], "dtcpb": f["backward_seq"], "tcprtt": 0,
            "synack": 0, "ackdat": 0, "smean": fb/fc if fc else 0, "dmean": bb/bc if bc else 0,
            "state": "CON" if f["proto"] == "TCP" else "INT",
            "service": "dns" if 53 in (f["src_port"], f["dst_port"]) else "-",
            "tcp_syn_count": f["syn"], "tcp_fin_count": f["fin"], "tcp_rst_count": f["rst"]
        })
    context = "\n".join([
        f"Packets analyzed: {len(packet_lines)}", f"Flows extracted: {len(rows)}",
        "Protocol counts: " + ", ".join(f"{p}={n}" for p, n in protocols.most_common()),
        "", "Sample packet details:", *packet_lines[:30]
    ])[:5000]
    return dict(packet_count=len(packet_lines), protocol_counts=protocols,
                packet_lines=packet_lines, flow_rows=rows, llm_context=context)


def predict_flows(rows, model, columns, label_map):
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    raw = pd.DataFrame(rows)
    features = raw.reindex(columns=columns, fill_value=0).replace([float("inf"), float("-inf")], 0).fillna(0)
    preds = model.predict(features)
    # Keep all extracted flow fields visible for reviewer inspection.
    # The model still receives only the feature columns used during training.
    result = raw.copy()
    result["ML prediction"] = [label_map.get(str(p), label_map.get(p, str(p))) for p in preds]
    return result, features


def severity(label):
    text = str(label).lower()
    if any(x in text for x in ("malicious", "attack", "intrusion", "botnet", "critical")):
        return "High"
    if any(x in text for x in ("suspicious", "anomaly", "scan")):
        return "Medium"
    if any(x in text for x in ("normal", "benign")):
        return "Low"
    return "Review"


def make_findings_pdf(summary, findings):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), rightMargin=28, leftMargin=28, topMargin=28, bottomMargin=28)
    styles = getSampleStyleSheet()
    story = [Paragraph("AI SOC Threat Analyzer — ML Findings", styles["Title"]),
             Spacer(1, 10), Paragraph("PCAP Summary", styles["Heading2"]),
             Paragraph(escape(summary).replace("\n", "<br/>"), styles["BodyText"]),
             Spacer(1, 12), Paragraph("ML Predictions", styles["Heading2"])]
    if findings is None or findings.empty:
        story.append(Paragraph("No ML predictions available.", styles["BodyText"]))
    else:
        data = [list(findings.columns)] + findings.fillna("").astype(str).values.tolist()
        table = Table(data, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR", (0,0), (-1,0), colors.white),
            ("GRID", (0,0), (-1,-1), 0.35, colors.grey),
            ("FONTSIZE", (0,0), (-1,-1), 7), ("VALIGN", (0,0), (-1,-1), "TOP")
        ]))
        story.append(table)
    doc.build(story)
    return buffer.getvalue()


# ----------------------------- MAIN WORKSPACE -----------------------------
if st.session_state.page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">NETWORK DEFENSE CENTER &nbsp; / &nbsp; 01</div>
          <div class="hero-title">See threats before they become incidents.</div>
          <div class="hero-copy">Upload a packet capture to extract network flows, run the machine-learning detector,
          and review the results in one focused security workspace.</div>
          <div style="margin-top:17px;"><span class="pill">● PCAP ANALYSIS</span>
          &nbsp; <span class="pill">● FLOW-LEVEL ML</span> &nbsp; <span class="pill">● AI INVESTIGATION</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">01 / Start an analysis</div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 0.85], gap="large")
    with left:
        st.markdown('<div class="panel"><h3>Upload network capture</h3><p style="color:#9db2ca;font-size:14px;">Choose a .pcap or .pcapng file captured using Wireshark or another packet capture tool.</p></div>', unsafe_allow_html=True)
        capture = st.file_uploader(
            "Drop your PCAP file here",
            type=["pcap", "pcapng"],
            key="dashboard_pcap",
            label_visibility="collapsed",
        )
        if capture:
            st.success(f"Ready to analyze: {capture.name}")
        if st.button("⚡  ANALYZE NETWORK TRAFFIC", type="primary", key="analyze", use_container_width=True):
            if capture is None:
                st.warning("Upload a PCAP/PCAPNG file before starting the analysis.")
            else:
                try:
                    with st.spinner("Reading packets, building flows and running the ML model..."):
                        result = extract_pcap_context(capture)
                        model, cols, labels = load_model()
                        findings, model_input = predict_flows(result["flow_rows"], model, cols, labels)
                    st.session_state.pcap_context = result["llm_context"]
                    st.session_state.ml_context = "ML flow predictions:\n" + findings.to_string(index=False)
                    st.session_state.flow_rows = result["flow_rows"]
                    st.session_state.packet_lines = result["packet_lines"]
                    st.session_state.protocol_counts = dict(result["protocol_counts"])
                    st.session_state.packet_count = result["packet_count"]
                    st.session_state.pcap_filename = capture.name
                    st.session_state.predictions = findings
                    st.session_state.model_input = model_input
                    st.session_state.pcap_analyzed = True
                    st.session_state.ai_answer = ""
                    st.success("Analysis completed successfully.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"PCAP analysis failed: {exc}")
    with right:
        st.markdown(
            """
            <div class="panel" style="min-height:245px;">
              <div class="section-kicker">Analysis pipeline</div>
              <h3 style="margin-top:15px;">From packets to findings</h3>
              <p style="color:#b4c8dc;font-size:14px;">① &nbsp; Read packet capture</p>
              <p style="color:#b4c8dc;font-size:14px;">② &nbsp; Group packets into flows</p>
              <p style="color:#b4c8dc;font-size:14px;">③ &nbsp; Extract model features</p>
              <p style="color:#b4c8dc;font-size:14px;">④ &nbsp; Predict and investigate</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="panel"><div class="section-kicker">Input supported</div><h3>PCAP / PCAPNG</h3><p style="color:#9db2ca;font-size:14px;">Maximum processing limit: 10,000 packets per upload.</p></div>',
            unsafe_allow_html=True,
        )

    if st.session_state.pcap_analyzed:
        st.markdown("---")
        st.markdown('<div class="section-kicker">02 / Capture overview</div>', unsafe_allow_html=True)
        findings = st.session_state.predictions
        flow_count = len(st.session_state.flow_rows)
        prediction_count = len(findings) if findings is not None else 0
        suspicious_count = 0
        if findings is not None and not findings.empty:
            labels = findings["ML prediction"].astype(str).str.lower()
            suspicious_count = int(labels.str.contains(
                "attack|malicious|intrusion|botnet|suspicious|anomaly|scan", regex=True
            ).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Capture file", st.session_state.pcap_filename)
        m2.metric("Packets analyzed", f"{st.session_state.packet_count:,}")
        m3.metric("Flows extracted", f"{flow_count:,}")
        m4.metric("Flagged flows", f"{suspicious_count:,}")
        protocol_counts = st.session_state.protocol_counts
        if protocol_counts:
            chart_col, detail_col = st.columns([1, 1], gap="large")
            with chart_col:
                st.markdown('<div class="panel"><div class="section-kicker">Traffic composition</div><h3>Protocol mix</h3></div>', unsafe_allow_html=True)
                fig = go.Figure(go.Pie(
                    labels=list(protocol_counts.keys()),
                    values=list(protocol_counts.values()),
                    hole=0.66,
                    marker=dict(colors=["#56d6c2", "#72a7ff", "#f5bd68", "#a78bfa"]),
                    textinfo="label+percent",
                    hovertemplate="%{label}: %{value} packets<extra></extra>",
                ))
                fig.update_layout(
                    height=330, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#dcecff", size=13),
                    legend=dict(orientation="h", y=-0.08),
                    margin=dict(l=8, r=8, t=10, b=30),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            with detail_col:
                st.markdown('<div class="panel"><div class="section-kicker">Next actions</div><h3>Continue investigation</h3><p style="color:#a9bfd4;font-size:14px;">Open ML Findings to inspect each extracted flow and its model prediction. Generate a PDF report, then use AI Analyst to ask investigation questions.</p></div>', unsafe_allow_html=True)
                if st.button("Open ML Findings  →", use_container_width=True):
                    st.session_state.page = "ML Findings"
                    st.rerun()
                if st.button("Open AI Analyst  →", use_container_width=True):
                    st.session_state.page = "AI Analyst"
                    st.rerun()
        with st.expander("Inspect captured packets", expanded=False):
            packet_search = st.text_input("Search packet records", key="dashboard_packet_search")
            packet_rows = st.session_state.packet_lines
            if packet_search:
                packet_rows = [p for p in packet_rows if packet_search.lower() in p.lower()]
            st.caption(f"{len(packet_rows):,} packet records shown")
            st.dataframe(pd.DataFrame({"Packet details": packet_rows}), use_container_width=True, hide_index=True)
        with st.expander("Inspect extracted network flows", expanded=False):
            flow_frame = pd.DataFrame(st.session_state.flow_rows)
            flow_search = st.text_input("Search extracted flows", key="dashboard_flow_search")
            if flow_search and not flow_frame.empty:
                matches = flow_frame.astype(str).apply(
                    lambda col: col.str.contains(flow_search, case=False, na=False)
                ).any(axis=1)
                flow_frame = flow_frame[matches]
            st.caption(f"{len(flow_frame):,} flows shown")
            st.dataframe(flow_frame, use_container_width=True, hide_index=True)


elif st.session_state.page == "ML Findings":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">MODEL OUTPUT &nbsp; / &nbsp; 02</div>
          <div class="hero-title">Machine learning findings</div>
          <div class="hero-copy">Review extracted network-flow attributes alongside the model's predicted class.
          Confidence scores are intentionally not displayed.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not st.session_state.pcap_analyzed:
        st.info("Start by uploading and analyzing a PCAP file from the Dashboard.")
        if st.button("Go to Dashboard  →"):
            st.session_state.page = "Dashboard"
            st.rerun()
    else:
        findings = st.session_state.predictions
        st.caption(f"CAPTURE: {st.session_state.pcap_filename}")
        if findings is not None and not findings.empty:
            shown = findings.copy()
            shown = shown.drop(columns=["Confidence", "confidence"], errors="ignore")
            shown["Severity"] = shown["ML prediction"].apply(severity)
            total = len(shown)
            high = int((shown["Severity"] == "High").sum())
            medium = int((shown["Severity"] == "Medium").sum())
            low = int((shown["Severity"] == "Low").sum())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total flows", f"{total:,}")
            c2.metric("High severity", f"{high:,}")
            c3.metric("Medium severity", f"{medium:,}")
            c4.metric("Low severity", f"{low:,}")
            st.markdown('<div class="section-kicker">Flow-by-flow results</div>', unsafe_allow_html=True)
            search = st.text_input("⌕  Search by IP, port, protocol, prediction or feature")
            filtered = shown
            if search:
                mask = shown.astype(str).apply(
                    lambda col: col.str.contains(search, case=False, na=False)
                ).any(axis=1)
                filtered = shown[mask]
            st.caption(f"Showing {len(filtered):,} of {len(shown):,} flow records · all extracted flow fields are included")
            st.dataframe(filtered, use_container_width=True, hide_index=True, height=470)
            st.download_button(
                "⬇  Download findings report (PDF)",
                data=make_findings_pdf(st.session_state.pcap_context, shown),
                file_name="ai_soc_ml_findings.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
            with st.expander("How to read these results"):
                st.markdown(
                    "- **ML prediction:** class returned by the trained model.\n"
                    "- **Severity:** display category derived from the predicted label.\n"
                    "- **Flow fields:** packet-derived attributes such as addresses, ports, protocol, duration, packet counts and byte counts.\n\n"
                    "The displayed flow fields include extracted context. The model prediction is generated using the feature columns stored with the trained model."
                )
        else:
            st.warning("No flow predictions were generated for this capture.")


elif st.session_state.page == "AI Analyst":
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">ASSISTED INVESTIGATION &nbsp; / &nbsp; 03</div>
          <div class="hero-title">AI security analyst</div>
          <div class="hero-copy">Give the analyst an ML findings PDF and ask a focused question about the network activity.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown('<div class="panel"><div class="section-kicker">Investigation input</div><h3>Load findings report</h3><p style="color:#9db2ca;font-size:14px;">Download the PDF from ML Findings and upload it here to provide the analyst with the report context.</p></div>', unsafe_allow_html=True)
        report = st.file_uploader("Upload ML findings PDF", type=["pdf"], key="findings_pdf")
        question = st.text_area(
            "What would you like to investigate?",
            value="Summarize the findings and identify anything that needs investigation.",
            height=130,
        )
        if st.button("✳  RUN AI INVESTIGATION", type="primary", use_container_width=True):
            if report is None:
                st.warning("Upload the ML findings PDF first.")
            else:
                try:
                    reader = PdfReader(io.BytesIO(report.getvalue()))
                    report_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
                    if not report_text:
                        st.warning("No selectable text was found. Please upload a text-based PDF.")
                    else:
                        context = "Uploaded ML findings PDF:\n" + report_text[:12000]
                        if st.session_state.pcap_context:
                            context += "\n\nPCAP context:\n" + st.session_state.pcap_context
                        if st.session_state.ml_context:
                            context += "\n\nML findings:\n" + st.session_state.ml_context
                        with st.spinner("The AI analyst is reviewing the report..."):
                            st.session_state.ai_answer = explain_answer(
                                query=question.strip() or "Summarize the findings.",
                                base_answer=context,
                            )
                except Exception as exc:
                    st.error(f"Could not process PDF: {exc}")
    with right:
        st.markdown(
            """
            <div class="panel">
              <div class="section-kicker">Suggested investigation prompts</div>
              <h3>Questions to ask</h3>
              <p style="color:#b7cadd;font-size:14px;">• Which flows should be investigated first?</p>
              <p style="color:#b7cadd;font-size:14px;">• What traffic patterns appear unusual?</p>
              <p style="color:#b7cadd;font-size:14px;">• Explain the ML findings in simple terms.</p>
              <p style="color:#b7cadd;font-size:14px;">• What additional evidence should an analyst collect?</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if st.session_state.ai_answer:
        st.markdown("---")
        st.markdown('<div class="section-kicker">Analyst response</div>', unsafe_allow_html=True)
        if st.session_state.ai_answer.startswith("LLM_ERROR:"):
            st.error(st.session_state.ai_answer)
        else:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(st.session_state.ai_answer)
            st.markdown('</div>', unsafe_allow_html=True)

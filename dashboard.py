"""
dashboard.py – SENTINEL Mission Dashboard
Run: streamlit run dashboard.py
"""

import os, sys, json, re, time
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SENTINEL",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Reset / base */
html, body, [data-testid="stAppViewContainer"] {
    background: #0d0f14 !important;
    color: #c9d1d9;
    font-family: 'JetBrains Mono', 'Fira Code', 'Courier New', monospace;
}
[data-testid="stHeader"], [data-testid="stToolbar"] { display: none !important; }
[data-testid="stSidebar"] { background: #0d0f14 !important; }
section[data-testid="stMain"] > div { padding-top: 1rem; }

/* Scrollbars */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #161b22; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 2px; }

/* Top bar */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #21262d;
    padding: 0.6rem 0 0.8rem 0;
    margin-bottom: 1.2rem;
}
.topbar-left { display: flex; align-items: center; gap: 1rem; }
.topbar-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    color: #e6edf3;
    text-transform: uppercase;
}
.topbar-sub {
    font-size: 0.7rem;
    color: #484f58;
    letter-spacing: 0.08em;
}
.badge {
    font-size: 0.65rem;
    padding: 2px 8px;
    border-radius: 3px;
    letter-spacing: 0.06em;
    font-weight: 600;
}
.badge-green  { background: #0d2b1a; color: #3fb950; border: 1px solid #238636; }
.badge-red    { background: #2d0f0f; color: #f85149; border: 1px solid #da3633; }
.badge-yellow { background: #2b1f00; color: #d29922; border: 1px solid #9e6a03; }
.badge-blue   { background: #0c1c35; color: #58a6ff; border: 1px solid #1f6feb; }
.badge-grey   { background: #161b22; color: #8b949e; border: 1px solid #30363d; }

/* Panel */
.panel {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 6px;
    padding: 1rem 1.1rem;
    margin-bottom: 0.8rem;
}
.panel-title {
    font-size: 0.65rem;
    letter-spacing: 0.14em;
    color: #484f58;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #21262d;
}

/* Stat row */
.stat-row { display: flex; gap: 1.2rem; flex-wrap: wrap; margin-bottom: 0.8rem; }
.stat-box {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 5px;
    padding: 0.5rem 0.9rem;
    min-width: 120px;
}
.stat-label {
    font-size: 0.6rem;
    color: #484f58;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 2px;
}
.stat-value { font-size: 1.1rem; font-weight: 700; color: #e6edf3; }
.stat-green { color: #3fb950 !important; }
.stat-red   { color: #f85149 !important; }
.stat-blue  { color: #58a6ff !important; }
.stat-yellow{ color: #d29922 !important; }

/* Grid */
.grid-wrap { font-size: 0; line-height: 0; }
.grid-row  { display: flex; gap: 3px; margin-bottom: 3px; }
.grid-row-label {
    font-size: 0.6rem;
    color: #484f58;
    width: 14px;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    padding-right: 4px;
    flex-shrink: 0;
}
.cell {
    width: 46px; height: 46px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 4px;
    font-size: 0.6rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    border: 1px solid transparent;
    flex-shrink: 0;
    transition: none;
}
.cell-mp      { background:#0c1c35; color:#58a6ff; border-color:#1f6feb; }
.cell-visited { background:#0d2010; color:#3fb950; border-color:#196c2e; }
.cell-safe    { background:#0f1f12; color:#2ea043; border-color:#1a3a1f; }
.cell-mine    { background:#2d0f0f; color:#f85149; border-color:#da3633; }
.cell-suspected{ background:#2b1800; color:#d29922; border-color:#9e6a03; }
.cell-file    { background:#1a1200; color:#e3b341; border-color:#9e6a03; }
.cell-agent   { background:#1c2128; color:#e6edf3; border-color:#8b949e; }
.cell-unknown { background:#0d1117; color:#21262d; border-color:#161b22; }
.cell-col-label {
    width: 46px; height: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.55rem; color: #484f58; flex-shrink: 0;
}

/* Legend */
.legend { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.6rem; }
.legend-item {
    display: flex; align-items: center; gap: 5px;
    font-size: 0.6rem; color: #8b949e;
}
.legend-dot {
    width: 10px; height: 10px; border-radius: 2px;
    display: inline-block; flex-shrink: 0;
}

/* Log */
.log-box {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 5px;
    padding: 0.7rem 0.9rem;
    max-height: 320px;
    overflow-y: auto;
    font-size: 0.72rem;
    line-height: 1.6;
    color: #8b949e;
}
.log-step   { color: #58a6ff; font-weight: 700; }
.log-action { color: #d29922; }
.log-inf    { color: #3fb950; }
.log-warn   { color: #f85149; }
.log-reason { color: #c9d1d9; }

/* Intel table */
.intel-row {
    display: flex; gap: 0.4rem; align-items: center;
    padding: 4px 0;
    border-bottom: 1px solid #161b22;
    font-size: 0.7rem;
}
.intel-id    { color: #484f58; width: 44px; flex-shrink: 0; }
.intel-claim { font-weight: 600; width: 54px; flex-shrink: 0; }
.intel-cell  { color: #8b949e; width: 46px; flex-shrink: 0; }
.intel-src   { color: #484f58; width: 70px; flex-shrink: 0; font-size: 0.62rem; }
.intel-score { text-align: right; flex: 1; }
.c-mine  { color: #f85149; }
.c-file  { color: #d29922; }
.c-clear { color: #3fb950; }

/* Metric row */
.metric-row { display: flex; gap: 0.4rem; flex-wrap: wrap; }
.metric-chip {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 0.68rem;
}
.metric-chip span { color: #58a6ff; font-weight: 700; }

/* Progress bar */
.prog-track {
    background: #161b22;
    border-radius: 3px;
    height: 6px;
    width: 100%;
    margin-top: 4px;
    overflow: hidden;
}
.prog-fill {
    height: 6px;
    border-radius: 3px;
    background: #238636;
    transition: width 0.3s ease;
}
.prog-fill-red { background: #da3633; }
.prog-fill-yellow { background: #9e6a03; }

/* Divider */
.div { border: none; border-top: 1px solid #21262d; margin: 0.7rem 0; }

/* Select box styling override */
div[data-baseweb="select"] > div {
    background: #161b22 !important;
    border-color: #30363d !important;
    color: #c9d1d9 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=5)
def load_trace(path: str) -> list[dict]:
    """Parse trace.log into a list of step dicts."""
    if not os.path.exists(path):
        return []
    text = Path(path).read_text()
    steps = []
    ml_summary = {}

    # ML summary
    ml_match = re.search(
        r"MACHINE LEARNING PRE-MISSION INTELLIGENCE\n={3,}\n(.*?)─{3,}",
        text, re.S
    )
    if ml_match:
        for line in ml_match.group(1).splitlines():
            m = re.match(r"\s+(.+?)\s*:\s*(.+)", line)
            if m:
                ml_summary[m.group(1).strip()] = m.group(2).strip()

    # Outcome
    outcome_match = re.search(
        r"MISSION OUTCOME\n={3,}\n(.*?)={3,}", text, re.S
    )
    outcome = {}
    if outcome_match:
        for line in outcome_match.group(1).splitlines():
            m = re.match(r"\s+(\w[\w ]+?)\s*:\s*(.+)", line)
            if m:
                outcome[m.group(1).strip()] = m.group(2).strip()

    # Steps
    step_blocks = re.split(r"─{3,}\nSTEP\s+(\d+)", text)
    # step_blocks[0] = preamble, then alternating: step_num, block_text
    i = 1
    while i < len(step_blocks) - 1:
        step_num = int(step_blocks[i])
        block    = step_blocks[i + 1]
        step = {"step": step_num}

        def _field(pattern, default=""):
            m = re.search(pattern, block)
            return m.group(1).strip() if m else default

        step["actions_left"] = _field(r"Actions Remaining:\s*(\d+)")
        step["pos"]          = _field(r"POSITION\s+:\s*(.+)")
        step["alive"]        = _field(r"ALIVE\s+:\s*(.+)")
        step["tremor"]       = _field(r"TREMOR\s+:\s*(.+)")
        step["signal"]       = _field(r"SIGNAL\s+:\s*(.+)")
        step["file_held"]    = _field(r"FILE HELD\s+:\s*(.+)")

        # Inferences
        inf_m = re.search(r"LOGICAL INFERENCES:(.*?)ACTION\s+:", block, re.S)
        step["inferences"] = []
        if inf_m:
            for line in inf_m.group(1).splitlines():
                line = line.strip().lstrip("•").strip()
                if line and line != "(No new facts deduced)":
                    step["inferences"].append(line)

        step["action"]  = _field(r"ACTION\s+:\s*(.+)")
        step["reason"]  = _field(r"REASON\s+:\s*(.+)")
        step["result"]  = _field(r"last_result\s+=\s*(.+)")

        # Grid snapshot
        grid_m = re.search(r"GRID BELIEF SNAPSHOT:\n(.*?)(?:─{3,}|={3,}|$)", block, re.S)
        step["grid_raw"] = grid_m.group(1).strip() if grid_m else ""

        steps.append(step)
        i += 2

    return steps, ml_summary, outcome


@st.cache_data
def load_intel(live_path: str, hist_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    live = pd.read_csv(live_path) if os.path.exists(live_path) else pd.DataFrame()
    hist = pd.read_csv(hist_path) if os.path.exists(hist_path) else pd.DataFrame()
    return live, hist


@st.cache_data
def load_map(map_path: str) -> dict:
    if not os.path.exists(map_path):
        return {}
    with open(map_path) as f:
        return json.load(f)


@st.cache_data
def load_ml_metrics() -> dict:
    path = _HERE / "models" / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


# ═══════════════════════════════════════════════════════════════════════════════
# GRID BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def parse_grid_snapshot(raw: str) -> dict[tuple, str]:
    """Parse ASCII grid into {(row,col): state} dict."""
    cells = {}
    char_map = {
        "@": "agent", ".": "visited", "s": "safe",
        "X": "mine",  "m": "suspected", "F": "file",
        "~": "unknown", "_": "unknown",
    }
    for line in raw.splitlines():
        m = re.match(r"\s*(\d+)\s+(.+)", line)
        if not m:
            continue
        row = int(m.group(1))
        chars = m.group(2).split()
        for col_idx, ch in enumerate(chars):
            if re.match(r"^\d+$", ch):
                continue
            col = col_idx + 1
            cells[(row, col)] = char_map.get(ch, "unknown")
    return cells


def render_grid(cells: dict, agent_pos: tuple | None, file_pos: tuple | None,
                mp_pos: tuple = (1, 1)) -> str:
    """Render an 8×8 HTML grid. Row 8 at top (north)."""
    html = '<div class="grid-wrap">'

    # Column labels
    html += '<div class="grid-row" style="margin-bottom:4px;">'
    html += '<div class="grid-row-label"></div>'
    for c in range(1, 9):
        html += f'<div class="cell-col-label">{c}</div>'
    html += '</div>'

    for r in range(8, 0, -1):
        html += '<div class="grid-row">'
        html += f'<div class="grid-row-label">{r}</div>'
        for c in range(1, 9):
            state = cells.get((r, c), "unknown")
            cell  = (r, c)

            if cell == agent_pos:
                css, label = "cell-agent", "AGENT"
            elif cell == mp_pos and cell != agent_pos:
                css, label = "cell-mp", "MP"
            elif state == "mine":
                css, label = "cell-mine", "MINE"
            elif state == "suspected":
                css, label = "cell-suspected", "SUSP"
            elif state == "file":
                css, label = "cell-file", "FILE"
            elif state == "agent":
                css, label = "cell-agent", "AGENT"
            elif state == "visited":
                css, label = "cell-visited", "SAFE"
            elif state == "safe":
                css, label = "cell-safe", "SAFE"
            elif state == "unknown":
                css, label = "cell-unknown", "·"
            else:
                css, label = "cell-unknown", "·"

            html += f'<div class="cell {css}" title="({r},{c})">{label}</div>'
        html += '</div>'

    html += '</div>'
    return html


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Map selector ─────────────────────────────────────────────────────────
    maps_available = ["map_A", "map_B"]
    maps_dir = _HERE / "maps"
    extra = [d.stem for d in maps_dir.glob("*.json") if d.stem not in maps_available]
    maps_available += extra

    # Top bar
    st.markdown("""
    <div class="topbar">
      <div class="topbar-left">
        <div>
          <div class="topbar-title">◈ SENTINEL</div>
          <div class="topbar-sub">OPERATION DEAD DROP · MISSION CONSOLE</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Controls row
    col_map, col_run, col_spacer = st.columns([2, 2, 8])
    with col_map:
        selected_map = st.selectbox("MAP", maps_available, label_visibility="collapsed")
    with col_run:
        run_btn = st.button("▶  RUN MISSION", use_container_width=True)

    # Run agent if button pressed
    if run_btn:
        with st.spinner("Running agent..."):
            ret = os.system(
                f"cd {_HERE} && python run_practice.py {selected_map} 2>/dev/null"
            )
        st.cache_data.clear()
        if ret == 0:
            st.success("Mission complete — trace updated.")
        else:
            st.error("Agent run failed. Check the terminal for errors.")

    # Load data
    trace_path = str(_HERE / "trace.log")
    result     = load_trace(trace_path)
    if not result or not result[0]:
        st.markdown(
            '<div class="panel" style="color:#484f58;font-size:0.8rem;">'
            'No trace.log found. Press ▶ RUN MISSION to start.</div>',
            unsafe_allow_html=True
        )
        return

    steps, ml_summary, outcome = result
    map_data = load_map(str(_HERE / "maps" / f"{selected_map}.json"))
    ml_metrics = load_ml_metrics()

    live_intel, hist_intel = load_intel(
        str(_HERE / "maps" / selected_map / "intel_live.csv"),
        str(_HERE / "data" / "intel_history.csv"),
    )

    total_steps   = len(steps)
    last_step     = steps[-1] if steps else {}
    success       = outcome.get("Result", "").upper() == "SUCCESS"
    actions_used  = int(outcome.get("Actions Used", last_step.get("step", 0)))
    actions_left  = int(last_step.get("actions_left", 0)) if last_step.get("actions_left", "").isdigit() else 100 - actions_used
    budget_pct    = max(0, min(100, int(actions_left)))

    # ── Status bar ────────────────────────────────────────────────────────────
    status_badge  = '<span class="badge badge-green">EXTRACTED</span>' if success else '<span class="badge badge-red">FAILED</span>'
    alive_badge   = '<span class="badge badge-green">ALIVE</span>'     if last_step.get("alive","True") == "True" else '<span class="badge badge-red">KIA</span>'
    file_badge    = '<span class="badge badge-yellow">FILE HELD</span>' if last_step.get("file_held","False") == "True" or success else '<span class="badge badge-grey">NO FILE</span>'
    signal_val    = last_step.get("signal", "—")
    signal_badge  = (f'<span class="badge badge-blue">{signal_val}</span>'
                     if signal_val in ("STRONG","WEAK")
                     else f'<span class="badge badge-grey">{signal_val}</span>')

    st.markdown(
        f'<div style="display:flex;gap:0.5rem;align-items:center;margin-bottom:1rem;flex-wrap:wrap;">'
        f'{status_badge}{alive_badge}{file_badge}{signal_badge}'
        f'<span style="font-size:0.65rem;color:#484f58;margin-left:0.4rem;">'
        f'map={selected_map} &nbsp;·&nbsp; steps={total_steps} &nbsp;·&nbsp; actions={actions_used}/100</span>'
        f'</div>',
        unsafe_allow_html=True
    )

    # ── Main columns ──────────────────────────────────────────────────────────
    left, right = st.columns([5, 7], gap="medium")

    # ── LEFT: Grid + step slider ──────────────────────────────────────────────
    with left:
        st.markdown('<div class="panel-title">BATTLEFIELD · BELIEF MAP</div>', unsafe_allow_html=True)

        # Step scrubber
        step_idx = st.slider(
            "Step", 1, max(1, total_steps), total_steps,
            label_visibility="collapsed", key="step_slider"
        )
        current_step = steps[step_idx - 1]

        # Parse grid for this step
        cells = parse_grid_snapshot(current_step.get("grid_raw", ""))

        # Agent position
        pos_str = current_step.get("pos", "(1, 1)")
        pos_m   = re.search(r"\((\d+),\s*(\d+)\)", pos_str)
        agent_pos = (int(pos_m.group(1)), int(pos_m.group(2))) if pos_m else (1, 1)

        file_pos_data = map_data.get("file")
        file_pos      = tuple(file_pos_data) if file_pos_data else None

        grid_html = render_grid(cells, agent_pos, file_pos)
        st.markdown(grid_html, unsafe_allow_html=True)

        # Legend
        st.markdown("""
        <div class="legend">
          <div class="legend-item"><div class="legend-dot" style="background:#1c2128;border:1px solid #8b949e;"></div>AGENT</div>
          <div class="legend-item"><div class="legend-dot" style="background:#0d2010;border:1px solid #196c2e;"></div>VISITED</div>
          <div class="legend-item"><div class="legend-dot" style="background:#0f1f12;border:1px solid #1a3a1f;"></div>SAFE</div>
          <div class="legend-item"><div class="legend-dot" style="background:#2d0f0f;border:1px solid #da3633;"></div>MINE</div>
          <div class="legend-item"><div class="legend-dot" style="background:#2b1800;border:1px solid #9e6a03;"></div>SUSPECTED</div>
          <div class="legend-item"><div class="legend-dot" style="background:#1a1200;border:1px solid #9e6a03;"></div>FILE TARGET</div>
          <div class="legend-item"><div class="legend-dot" style="background:#0c1c35;border:1px solid #1f6feb;"></div>MISSION PT</div>
          <div class="legend-item"><div class="legend-dot" style="background:#0d1117;border:1px solid #161b22;"></div>UNKNOWN</div>
        </div>
        """, unsafe_allow_html=True)

        # Step percept
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown(f'<div class="panel-title">PERCEPT · STEP {step_idx}</div>', unsafe_allow_html=True)

        tremor_color = "#f85149" if current_step.get("tremor") == "True" else "#3fb950"
        signal_color = {"STRONG": "#d29922", "WEAK": "#58a6ff"}.get(current_step.get("signal",""), "#484f58")
        st.markdown(
            f'<div style="display:flex;gap:0.6rem;flex-wrap:wrap;font-size:0.72rem;">'
            f'<div><span style="color:#484f58;">POS</span> <strong style="color:#e6edf3;">{current_step.get("pos","—")}</strong></div>'
            f'<div><span style="color:#484f58;">TREMOR</span> <strong style="color:{tremor_color};">{current_step.get("tremor","—")}</strong></div>'
            f'<div><span style="color:#484f58;">SIGNAL</span> <strong style="color:{signal_color};">{current_step.get("signal","—")}</strong></div>'
            f'<div><span style="color:#484f58;">ACT LEFT</span> <strong style="color:#e6edf3;">{current_step.get("actions_left","—")}</strong></div>'
            f'</div>',
            unsafe_allow_html=True
        )

        # Action + reason
        st.markdown(
            f'<div style="margin-top:0.5rem;font-size:0.72rem;">'
            f'<span style="color:#484f58;">ACTION</span> '
            f'<span class="log-action">{current_step.get("action","—")}</span>'
            f'</div>'
            f'<div style="margin-top:0.3rem;font-size:0.68rem;color:#8b949e;line-height:1.5;">'
            f'{current_step.get("reason","—")}'
            f'</div>',
            unsafe_allow_html=True
        )

        # Inferences
        inferences = current_step.get("inferences", [])
        if inferences:
            st.markdown('<hr class="div">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">INFERENCES</div>', unsafe_allow_html=True)
            items = "".join(
                f'<div style="font-size:0.68rem;color:#3fb950;padding:1px 0;">▸ {i}</div>'
                for i in inferences
            )
            st.markdown(f'<div>{items}</div>', unsafe_allow_html=True)

    # ── RIGHT: Stats + Intel + Log ────────────────────────────────────────────
    with right:

        # ── Mission stats ─────────────────────────────────────────────────────
        st.markdown('<div class="panel-title">MISSION STATS</div>', unsafe_allow_html=True)

        prog_color = "prog-fill-red" if actions_used > 80 else ("prog-fill-yellow" if actions_used > 60 else "")
        st.markdown(
            f'<div class="stat-row">'
            f'<div class="stat-box"><div class="stat-label">ACTIONS USED</div>'
            f'<div class="stat-value {"stat-red" if actions_used > 80 else "stat-green"}">{actions_used}</div>'
            f'<div class="prog-track"><div class="prog-fill {prog_color}" style="width:{actions_used}%;"></div></div>'
            f'</div>'
            f'<div class="stat-box"><div class="stat-label">STEPS LOGGED</div>'
            f'<div class="stat-value stat-blue">{total_steps}</div></div>'
            f'<div class="stat-box"><div class="stat-label">OUTCOME</div>'
            f'<div class="stat-value {"stat-green" if success else "stat-red"}">'
            f'{"SUCCESS" if success else "FAILURE"}</div></div>'
            f'<div class="stat-box"><div class="stat-label">AGENT</div>'
            f'<div class="stat-value stat-green">ALIVE</div></div>'
            f'</div>',
            unsafe_allow_html=True
        )

        # ── ML metrics ────────────────────────────────────────────────────────
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">ML INTELLIGENCE</div>', unsafe_allow_html=True)

        intel_m = ml_metrics.get("intel", {})
        signal_m = ml_metrics.get("signal", {})
        est_target = ml_summary.get("Target File Estimate", "—")
        est_conf   = ml_summary.get("Confidence Score", "—")

        st.markdown(
            f'<div class="metric-row">'
            f'<div class="metric-chip">Classifier Acc <span>{intel_m.get("accuracy", "—"):.3f if isinstance(intel_m.get("accuracy"), float) else "—"}</span></div>'
            f'<div class="metric-chip">F1 <span>{intel_m.get("f1", "—"):.3f if isinstance(intel_m.get("f1"), float) else "—"}</span></div>'
            f'<div class="metric-chip">AUC <span>{intel_m.get("roc_auc", "—"):.3f if isinstance(intel_m.get("roc_auc"), float) else "—"}</span></div>'
            f'<div class="metric-chip">Inv R² <span>{signal_m.get("inverse_r2", "—"):.3f if isinstance(signal_m.get("inverse_r2"), float) else "—"}</span></div>'
            f'<div class="metric-chip">File Estimate <span>{est_target}</span></div>'
            f'<div class="metric-chip">Confidence <span>{est_conf}</span></div>'
            f'</div>',
            unsafe_allow_html=True
        )

        # ── Intel reports ─────────────────────────────────────────────────────
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">LIVE INTEL REPORTS</div>', unsafe_allow_html=True)

        if not live_intel.empty:
            # Score with model if available
            try:
                from ml_model import get_trained_models
                clf, _ = get_trained_models(str(_HERE / "data"))
                probs  = clf.predict_credibility(live_intel)
            except Exception:
                probs = [None] * len(live_intel)

            rows_html = ""
            for i, row in live_intel.iterrows():
                claim = str(row.get("claim", "")).upper()
                claim_css = {"MINE": "c-mine", "FILE": "c-file", "CLEAR": "c-clear"}.get(claim, "")
                score = probs[i] if probs[i] is not None else 0.0
                bar_w = int(score * 100) if score else 0
                bar_col = "#3fb950" if score >= 0.65 else ("#d29922" if score >= 0.4 else "#484f58")
                reliable = "✓" if (score and score >= 0.65) else "·"
                rows_html += (
                    f'<div class="intel-row">'
                    f'<div class="intel-id">{row.get("report_id","—")}</div>'
                    f'<div class="intel-claim {claim_css}">{claim}</div>'
                    f'<div class="intel-cell">({row.get("row","?")},{row.get("col","?")})</div>'
                    f'<div class="intel-src">{str(row.get("source","")).upper()}</div>'
                    f'<div class="intel-score">'
                    f'<div style="display:flex;align-items:center;gap:5px;justify-content:flex-end;">'
                    f'<div style="width:50px;height:4px;background:#161b22;border-radius:2px;">'
                    f'<div style="width:{bar_w}%;height:4px;background:{bar_col};border-radius:2px;"></div></div>'
                    f'<span style="color:{bar_col};font-size:0.62rem;width:34px;text-align:right;">{score:.2f} {reliable}</span>'
                    f'</div></div>'
                    f'</div>'
                )
            st.markdown(f'<div class="log-box" style="max-height:160px;">{rows_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="font-size:0.7rem;color:#484f58;">No live intel for this map.</div>', unsafe_allow_html=True)

        # ── Full trace log ────────────────────────────────────────────────────
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">MISSION LOG</div>', unsafe_allow_html=True)

        log_html = ""
        for s in steps:
            action_str = s.get("action", "")
            result_str = s.get("result", "")
            res_color  = "#f85149" if "MINE" in result_str else ("#3fb950" if result_str in ("OK","EXTRACTED","FOUND_FILE") else "#8b949e")
            log_html += (
                f'<div style="padding:2px 0;border-bottom:1px solid #161b22;">'
                f'<span class="log-step">#{s["step"]:>2}</span>'
                f' <span style="color:#484f58;">{s.get("pos","—")}</span>'
                f' <span class="log-action">{action_str}</span>'
                f' <span style="color:{res_color};font-size:0.65rem;"> → {result_str}</span>'
                f'</div>'
            )
        st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)

    # ── Bottom: ROC + confusion matrix ────────────────────────────────────────
    st.markdown('<hr class="div">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">ML REPORT</div>', unsafe_allow_html=True)

    img_col1, img_col2, img_col3 = st.columns(3)
    for col, fname, title in [
        (img_col1, "confusion_matrix.png", "Confusion Matrix"),
        (img_col2, "roc_curve.png",        "ROC Curve"),
        (img_col3, "sigint_clusters.png",  "SIGINT Clusters"),
    ]:
        p = _HERE / "reports" / fname
        if p.exists():
            with col:
                st.markdown(f'<div style="font-size:0.62rem;color:#484f58;margin-bottom:4px;">{title}</div>', unsafe_allow_html=True)
                st.image(str(p), use_container_width=True)

    # Footer
    st.markdown(
        '<div style="text-align:center;font-size:0.6rem;color:#21262d;margin-top:2rem;padding-top:0.5rem;border-top:1px solid #161b22;">'
        'SENTINEL · OPERATION DEAD DROP · AUTONOMOUS AGENT CONSOLE'
        '</div>',
        unsafe_allow_html=True
    )


main()

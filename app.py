import streamlit as st
import pandas as pd
import base64
from agent import run_eda_agent
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EDA Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0f1117;
    color: #e0e0e0;
}

.main { background-color: #0f1117; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

h1 { font-family: 'Syne', sans-serif; font-weight: 800; }
h2, h3 { font-family: 'Syne', sans-serif; font-weight: 600; }

.stButton > button {
    background: linear-gradient(135deg, #4f8ef7, #7c3aed);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    cursor: pointer;
    transition: opacity 0.2s;
    width: 100%;
}
.stButton > button:hover { opacity: 0.85; }

.tool-badge {
    display: inline-block;
    background: #1a1d2e;
    border: 1px solid #4f8ef7;
    border-radius: 20px;
    padding: 4px 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #4f8ef7;
    margin: 4px 0;
}

.insight-box {
    background: #1a1d2e;
    border-left: 3px solid #4f8ef7;
    border-radius: 0 8px 8px 0;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
    font-size: 0.95rem;
    line-height: 1.7;
}

.metric-card {
    background: #1a1d2e;
    border: 1px solid #2a2d3e;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-card .value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #4f8ef7;
    font-family: 'JetBrains Mono', monospace;
}
.metric-card .label {
    font-size: 0.78rem;
    color: #888;
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.step-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #7c3aed;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

.stTextInput > div > div > input {
    background: #1a1d2e !important;
    border: 1px solid #2a2d3e !important;
    color: #e0e0e0 !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.sidebar .sidebar-content { background: #0a0d14; }

div[data-testid="stSidebar"] {
    background: #0a0d14;
    border-right: 1px solid #1a1d2e;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 EDA Agent")
    st.markdown("*Autonomous dataset analysis powered by Ollama*")
    st.divider()

    st.markdown("**Model**")
    st.markdown("mistral")
    st.markdown("Make sure Ollama is running:")
    st.code("ollama serve", language="bash")
    api_key = "local"

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("""
    1. Upload any CSV file
    2. Agent auto-profiles your data
    3. Mistral decides what to analyze
    4. Charts + insights generated live
    5. Download the full report
    """)

    st.divider()
    st.markdown("**Tools available:**")
    for tool in ["get_summary_stats", "plot_distribution", "plot_correlation_matrix", "plot_missing_values"]:
        st.markdown(f'<span class="tool-badge">{tool}</span>', unsafe_allow_html=True)

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# Autonomous EDA Agent")
st.markdown("Upload a dataset → AI explores it → Get instant insights")
st.divider()

uploaded_file = st.file_uploader(
    "Drop your CSV here",
    type=["csv"],
    help="Any CSV file works — the agent adapts to your data"
)

if uploaded_file:
    # Load dataframe
    df = pd.read_csv(uploaded_file)

    # Quick metrics row
    numeric_cols = df.select_dtypes(include='number').columns
    missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{df.shape[0]:,}</div>
            <div class="label">Rows</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{df.shape[1]}</div>
            <div class="label">Columns</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{len(numeric_cols)}</div>
            <div class="label">Numeric</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <div class="value">{missing_pct:.1f}%</div>
            <div class="label">Missing</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Data preview expander
    with st.expander("📋 Data Preview", expanded=False):
        st.dataframe(df.head(20), use_container_width=True)

    st.divider()

    # Run button
    if st.button("🚀 Run EDA Agent", use_container_width=True):
        st.markdown("### 🤖 Agent Analysis")
        st.markdown("<br>", unsafe_allow_html=True)

        all_insights = []
        images_generated = []

        with st.spinner("Agent is thinking..."):
            for step in run_eda_agent(df, api_key):

                if step["type"] == "tool_call":
                    tool_name = step["tool"]
                    args = step.get("args", {})
                    args_str = f"({', '.join(f'{k}={v}' for k,v in args.items())})" if args else "()"
                    st.markdown(f'<div class="step-header">▶ calling tool</div>', unsafe_allow_html=True)
                    st.markdown(f'<span class="tool-badge">{tool_name}{args_str}</span>', unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)

                elif step["type"] == "result":
                    result = step["result"]
                    if result["type"] == "image":
                        title = result.get("title", "Chart")
                        img_data = result["content"]
                        st.markdown(f"**{title}**")
                        st.image(
                            f"data:image/png;base64,{img_data}",
                            use_container_width=True
                        )
                        images_generated.append((title, img_data))
                        st.markdown("<br>", unsafe_allow_html=True)

                elif step["type"] == "insight":
                    st.divider()
                    st.markdown("### 📝 Agent Insights")
                    st.markdown(
                        f'<div class="insight-box">{step["content"]}</div>',
                        unsafe_allow_html=True
                    )
                    all_insights.append(step["content"])

        # Download report button
        if all_insights:
            st.divider()
            report_md = f"# EDA Report: {uploaded_file.name}\n\n"
            report_md += "\n\n---\n\n".join(all_insights)
            report_md += f"\n\n---\n*Generated by EDA Agent | Dataset: {df.shape[0]} rows × {df.shape[1]} cols*"

            st.download_button(
                label="⬇️ Download Report (Markdown)",
                data=report_md,
                file_name=f"eda_report_{uploaded_file.name.replace('.csv','')}.md",
                mime="text/markdown",
                use_container_width=True
            )

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding: 4rem 2rem; color: #444;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">📂</div>
        <div style="font-size: 1.1rem; font-family: 'Syne', sans-serif;">
            Upload a CSV to get started
        </div>
        <div style="font-size: 0.85rem; margin-top: 0.5rem; color: #333;">
            Try the Titanic, Iris, or any Kaggle dataset
        </div>
    </div>
    """, unsafe_allow_html=True)

# 🔍 Autonomous EDA Agent

An AI-powered exploratory data analysis agent that autonomously explores any CSV dataset, generates visualizations, and produces structured insight reports — without you writing a single analysis query.

> Upload a dataset → Agent decides what to analyze → Charts + insights generated live

---

## 🎯 What It Does

Most data analysis tools require you to know what questions to ask. This agent figures that out for you.

1. **Auto-profiles** your dataset (shape, dtypes, missing values, distributions)
2. **Decides autonomously** which analyses are most valuable using Gemini 1.5 Flash
3. **Generates charts** live — distributions, correlations, missing value heatmaps
4. **Writes a structured report** with key findings, data quality issues, and recommendations
5. **Exports the report** as a markdown file

---

## 🏗️ Architecture

```
CSV Upload
    │
    ▼
Auto-profiling (shape, dtypes, nulls)
    │
    ▼
Gemini 1.5 Flash (Tool Use Loop)
    │
    ├── get_summary_stats()      → descriptive stats
    ├── plot_distribution()      → histogram + boxplot / bar chart
    ├── plot_correlation_matrix() → seaborn heatmap
    └── plot_missing_values()    → missing % bar chart
    │
    ▼
Structured Insight Report
    │
    ▼
Streamlit UI (live streaming results)
```

**Key technical decisions:**
- Used Gemini's native function calling (tool use) instead of LangChain — fewer abstractions, easier to debug, and the agent loop is fully transparent
- Agent runs in a `while` loop checking for `function_call` parts in each response — clean separation between tool execution and model reasoning
- All plots rendered server-side as base64 PNGs — no temp files, works on any deployment

---

## 🚀 Quick Start

```bash
git clone https://github.com/yourusername/eda-agent
cd eda-agent

pip install -r requirements.txt

cp .env.example .env
# Add your Gemini API key to .env
# Get a free key at: aistudio.google.com

streamlit run app.py
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Mistral (via Ollama, local) |
| Agent Loop | Hardcoded pipeline + Mistral for insight generation |
| Data | Pandas |
| Visualizations | Matplotlib + Seaborn |
| UI | Streamlit |
| Deployment | Streamlit Community Cloud |

---

## 📊 Example Datasets to Try

- [Titanic](https://www.kaggle.com/datasets/yasserh/titanic-dataset) — survival prediction, lots of missing values
- [Netflix Movies](https://www.kaggle.com/datasets/shivamb/netflix-shows) — categorical heavy
- [NYC Taxi](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data) — large numeric dataset

---

## 🧠 What I Learned Building This

- **Agentic loops**: How to structure a model that decides its own next action using tool use, rather than following a fixed script
- **Function calling**: How to define tool schemas and handle multi-turn tool result conversations with the Gemini API
- **Data profiling**: What makes an EDA genuinely useful — not just describe(), but understanding distributions, relationships, and data quality holistically

---

## 📁 Project Structure

```
eda-agent/
├── app.py          # Streamlit UI + state management
├── agent.py        # Gemini tool-use agentic loop
├── tools.py        # pandas/matplotlib tool implementations + schemas
├── prompts.py      # System prompt + report prompt
└── requirements.txt
```
local deployment requires Ollama running. The live demo won't work without it

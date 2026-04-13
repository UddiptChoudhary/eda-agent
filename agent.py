import ollama
import pandas as pd
import json
from tools import (
    get_summary_stats, plot_distribution,
    plot_correlation_matrix, plot_missing_values
)

def run_eda_agent(df: pd.DataFrame, api_key: str = None):
    """
    Hardcoded analysis pipeline — charts always run.
    Ollama only used for final insight report.
    """

    # Step 1: Summary stats
    yield {"type": "tool_call", "tool": "get_summary_stats", "args": {}}
    stats = get_summary_stats(df)
    yield {"type": "result", "result": {"type": "text", "content": json.dumps(stats, default=str)}, "tool": "get_summary_stats"}

    # Step 2: Missing values (if any)
    if df.isnull().sum().sum() > 0:
        yield {"type": "tool_call", "tool": "plot_missing_values", "args": {}}
        img = plot_missing_values(df)
        if img:
            yield {"type": "result", "result": {"type": "image", "content": img, "title": "Missing Values"}, "tool": "plot_missing_values"}

    # Step 3: Distributions for top numeric + categorical columns
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    interesting_numeric = [
        c for c in numeric_cols
        if df[c].nunique() > 2 and not c.lower().endswith('id')
    ][:3]

    interesting_categorical = [
        c for c in categorical_cols
        if 2 <= df[c].nunique() <= 20
    ][:2]

    for col in interesting_numeric + interesting_categorical:
        yield {"type": "tool_call", "tool": "plot_distribution", "args": {"column": col}}
        img = plot_distribution(df, col)
        yield {"type": "result", "result": {"type": "image", "content": img, "title": f"Distribution: {col}"}, "tool": "plot_distribution"}

    # Step 4: Correlation matrix
    if len(numeric_cols) >= 2:
        yield {"type": "tool_call", "tool": "plot_correlation_matrix", "args": {}}
        img = plot_correlation_matrix(df)
        if img:
            yield {"type": "result", "result": {"type": "image", "content": img, "title": "Correlation Matrix"}, "tool": "plot_correlation_matrix"}

    # Step 5: LLM insight report
    col_preview = ", ".join(df.columns[:15].tolist())
    missing_info = df.isnull().sum()[df.isnull().sum() > 0].to_dict()

    prompt = f"""You are a senior data scientist. Write a professional EDA insight report for this dataset.

Dataset facts:
- Shape: {df.shape[0]} rows x {df.shape[1]} columns
- Columns: {col_preview}
- Dtypes: {dict(df.dtypes.astype(str))}
- Missing values: {missing_info if missing_info else 'None'}
- Numeric summary: {json.dumps(df.describe().round(2).to_dict(), default=str)}
- Categorical summary: { {c: df[c].value_counts().head(5).to_dict() for c in categorical_cols[:4]} }

Write your report using this exact structure:

### Dataset Overview
2-3 sentences about what this data is and its structure.

### Key Findings
5 specific bullet points with actual numbers from the data.

### Data Quality Issues
Missing values, outliers, type issues. Be specific.

### Recommendations
What ML tasks suit this data, what cleaning is needed first.

Be specific, use actual numbers, be concise."""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    yield {"type": "insight", "content": response["message"]["content"]}
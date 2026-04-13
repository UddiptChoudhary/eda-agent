import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import io
import base64
import json

def df_to_base64_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120, facecolor='#0f1117')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64

def get_summary_stats(df: pd.DataFrame) -> dict:
    """Returns a comprehensive summary of the dataframe."""
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    summary = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": df.isnull().sum().to_dict(),
        "null_percentages": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_summary": json.loads(df[numeric_cols].describe().to_json()) if numeric_cols else {},
        "categorical_summary": {
            col: {
                "unique_values": int(df[col].nunique()),
                "top_5": df[col].value_counts().head(5).to_dict()
            } for col in categorical_cols
        }
    }
    return summary

def plot_distribution(df: pd.DataFrame, column: str) -> str:
    """Plots distribution of a single column. Returns base64 image."""
    fig, axes = plt.subplots(1, 2 if pd.api.types.is_numeric_dtype(df[column]) else 1,
                              figsize=(12, 4), facecolor='#0f1117')
    fig.patch.set_facecolor('#0f1117')

    if pd.api.types.is_numeric_dtype(df[column]):
        ax1, ax2 = axes
        # Histogram
        ax1.set_facecolor('#1a1d2e')
        ax1.hist(df[column].dropna(), bins=30, color='#4f8ef7', edgecolor='#0f1117', alpha=0.85)
        ax1.set_title(f'Distribution: {column}', color='white', fontsize=13, pad=10)
        ax1.set_xlabel(column, color='#aaa')
        ax1.set_ylabel('Frequency', color='#aaa')
        ax1.tick_params(colors='#aaa')
        for spine in ax1.spines.values():
            spine.set_edgecolor('#2a2d3e')

        # Box plot
        ax2.set_facecolor('#1a1d2e')
        bp = ax2.boxplot(df[column].dropna(), patch_artist=True,
                         boxprops=dict(facecolor='#4f8ef7', color='#4f8ef7'),
                         medianprops=dict(color='white', linewidth=2),
                         whiskerprops=dict(color='#aaa'),
                         capprops=dict(color='#aaa'),
                         flierprops=dict(markerfacecolor='#f74f4f', marker='o', markersize=4))
        ax2.set_title(f'Boxplot: {column}', color='white', fontsize=13, pad=10)
        ax2.tick_params(colors='#aaa')
        for spine in ax2.spines.values():
            spine.set_edgecolor('#2a2d3e')
    else:
        if not isinstance(axes, plt.Axes):
            ax1 = axes[0]
        else:
            ax1 = axes
        top_vals = df[column].value_counts().head(10)
        ax1.set_facecolor('#1a1d2e')
        bars = ax1.barh(top_vals.index.astype(str), top_vals.values, color='#4f8ef7', alpha=0.85)
        ax1.set_title(f'Top Values: {column}', color='white', fontsize=13, pad=10)
        ax1.set_xlabel('Count', color='#aaa')
        ax1.tick_params(colors='#aaa')
        for spine in ax1.spines.values():
            spine.set_edgecolor('#2a2d3e')

    plt.tight_layout()
    return df_to_base64_img(fig)

def plot_correlation_matrix(df: pd.DataFrame) -> str:
    """Plots correlation heatmap for numeric columns. Returns base64 image."""
    numeric_df = df.select_dtypes(include='number')
    if numeric_df.shape[1] < 2:
        return None

    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(max(8, len(corr.columns)), max(6, len(corr.columns) - 1)),
                            facecolor='#0f1117')
    ax.set_facecolor('#0f1117')

    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, annot=True, fmt='.2f', cmap=cmap, center=0,
                ax=ax, linewidths=0.5, linecolor='#0f1117',
                annot_kws={'size': 9, 'color': 'white'},
                cbar_kws={'shrink': 0.8})

    ax.set_title('Correlation Matrix', color='white', fontsize=14, pad=15)
    ax.tick_params(colors='white', labelsize=9)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    colorbar = ax.collections[0].colorbar
    colorbar.ax.tick_params(colors='white')

    plt.tight_layout()
    return df_to_base64_img(fig)

def plot_missing_values(df: pd.DataFrame) -> str:
    """Plots missing value heatmap. Returns base64 image."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 4), facecolor='#0f1117')
    ax.set_facecolor('#1a1d2e')

    colors = ['#f74f4f' if v/len(df) > 0.3 else '#f7a44f' if v/len(df) > 0.1 else '#4f8ef7'
              for v in missing.values]
    bars = ax.bar(missing.index, (missing.values / len(df) * 100), color=colors, alpha=0.85, edgecolor='#0f1117')

    ax.set_title('Missing Values (%)', color='white', fontsize=13, pad=10)
    ax.set_ylabel('Missing %', color='#aaa')
    ax.tick_params(colors='#aaa')
    plt.xticks(rotation=45, ha='right')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2a2d3e')

    for bar, val in zip(bars, missing.values / len(df) * 100):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', color='white', fontsize=8)

    plt.tight_layout()
    return df_to_base64_img(fig)

# Tool definitions for Gemini
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_summary_stats",
            "description": "Get comprehensive summary statistics of the dataset. ALWAYS call this first.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_distribution",
            "description": "Plot the distribution of a single column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "The column name to plot"
                    }
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_correlation_matrix",
            "description": "Plot correlation heatmap for all numeric columns.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_missing_values",
            "description": "Plot missing value percentages per column.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]
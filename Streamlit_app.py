"""
Supply Chain Analytics - Inventory Decision Agent
Interactive Web Application powered by Streamlit and pure Python inventory models:
1. Economic Order Quantity (EOQ)
2. Quantity Discount Model
3. Safety Stock and Reorder Point (Continuous Review)
4. Fixed-Period Review (Periodic Review Order-Up-To)
5. Newsvendor Model (Single-Period Decision)
6. AI Natural Language Decision Agent
"""

import os
import sys
import math
import inspect
import importlib
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

# Ensure local workspace directory is prioritized and synchronize hot-reloaded modules cleanly
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

def _load_fresh_module(mod_name: str, expected_filename: str, force_reload: bool = False):
    """Loads a local module and reloads it if a stale cached version is present in sys.modules."""
    expected_path = os.path.abspath(os.path.join(_APP_DIR, expected_filename))
    current_mtime = os.path.getmtime(expected_path) if os.path.exists(expected_path) else None
    mod = importlib.import_module(mod_name)
    mod_file = os.path.abspath(getattr(mod, "__file__", "") or "")
    loaded_mtime = getattr(mod, "_agy_loaded_mtime", None)
    needs_reload = (
        force_reload
        or (mod_file != expected_path)
        or (loaded_mtime is not None and current_mtime is not None and loaded_mtime != current_mtime)
    )
    if needs_reload:
        mod = importlib.reload(mod)
    if current_mtime is not None:
        setattr(mod, "_agy_loaded_mtime", current_mtime)
    return mod, needs_reload

_tools_stale = (
    "inventory_tools" in sys.modules
    and (
        not hasattr(sys.modules["inventory_tools"], "calculate_multicriteria_abc")
        or not hasattr(sys.modules["inventory_tools"], "calculate_sales_hits_abcd")
    )
)
_inv_tools_mod, _tools_reloaded = _load_fresh_module("inventory_tools", "inventory_tools.py", force_reload=_tools_stale)

from inventory_tools import (
    calculate_eoq,
    calculate_quantity_discount,
    calculate_rop,
    calculate_periodic_review,
    calculate_newsvendor,
    calculate_multicriteria_abc,
    calculate_sales_hits_abcd,
    clean_numeric_series,
    assign_pareto_classes,
    get_top_items_by_sales,
    perform_multicriteria_classification,
    summarize_abcd_classification,
    get_sample_multicriteria_data,
    MCIC_CRITERIA_METADATA,
    get_annualization_factor,
    get_time_unit_conversion_factor,
    normal_cdf,
    normal_pdf,
    normal_ppf,
    EOQResult,
    QuantityDiscountResult,
    SafetyStockROPResult,
    FixedPeriodReviewResult,
    NewsvendorResult,
    MulticriteriaABCResult,
    SalesHitsABCDResult,
)

_agent_stale = _tools_reloaded
if "inventory_agent" in sys.modules and not _agent_stale:
    _cached_agent = sys.modules["inventory_agent"]
    if (
        not hasattr(getattr(_cached_agent, "InventoryModelType", None), "SALES_HITS_ABCD")
        or not hasattr(_cached_agent, "build_top_sku_step_by_step_derivation")
        or not hasattr(getattr(_cached_agent, "InventoryDecisionAgent", None), "_parse_pricing_tiers")
    ):
        _agent_stale = True
    else:
        _pq_params = inspect.signature(_cached_agent.InventoryDecisionAgent.process_question).parameters
        if "uploaded_sales_hits_df" not in _pq_params:
            _agent_stale = True

_inv_agent_mod, _ = _load_fresh_module("inventory_agent", "inventory_agent.py", force_reload=_agent_stale)

from inventory_agent import (
    InventoryDecisionAgent,
    InventoryModelType,
    AgentResponse,
    build_top_sku_step_by_step_derivation,
    generate_multicriteria_managerial_insights,
)

# =====================================================================
# Page Configuration & Global Styling
# =====================================================================

st.set_page_config(
    page_title="Supply Chain Analytics | Inventory Decision Agent",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for executive cards, metrics, and clean typography
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 15px 18px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
        margin-bottom: 10px;
        min-height: 108px;
    }
    .kpi-label {
        font-size: 0.90rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.50rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.25;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.88rem;
        color: #1D4ED8;
        margin-top: 5px;
        font-weight: 600;
        word-break: break-word;
    }
    .rec-box {
        background-color: #EFF6FF;
        border-left: 5px solid #1D4ED8;
        color: #0F172A;
        padding: 15px 20px;
        border-radius: 6px;
        margin: 15px 0;
    }
    .rec-box h4 {
        color: #1E3A8A;
        margin-top: 0;
        margin-bottom: 6px;
    }
    /* High-contrast readability for captions, static tables, and numerical inputs */
    [data-testid="stCaptionContainer"] p {
        font-size: 0.90rem;
        opacity: 0.95;
    }
    [data-testid="stWidgetLabel"] p {
        font-weight: 600;
    }
    .stNumberInput input {
        font-weight: 600;
    }
    [data-testid="stTable"] table {
        font-size: 0.92rem;
    }
    [data-testid="stTable"] th {
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Overview
st.markdown('<div class="main-header">📦 Supply Chain Analytics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Automated Inventory Optimization, Verification & Decision Support System</div>',
    unsafe_allow_html=True
)

# =====================================================================
# Sidebar: System Context & Quick Navigation
# =====================================================================

with st.sidebar:
    st.image("https://img.icons8.com/color/96/warehouse-window.png", width=64)
    st.title("Decision Framework")
    st.markdown("""
    **Deterministic Execution Pipeline:**
    1. **Customer Query**
    2. **Identify Model**
    3. **Extract Inputs**
    4. **Select Python Tool**
    5. **Calculate**
    6. **Verify Optimality**
    7. **Explain & Insights**
    """)
    st.divider()
    st.markdown("### Core Inventory Policies")
    st.caption("• **EOQ:** Optimal continuous replenishment lot size")
    st.caption("• **Quantity Discount:** Multi-tier bulk price optimization")
    st.caption("• **Safety Stock & ROP:** 4 uncertainty demand/lead-time regimes")
    st.caption("• **Fixed-Period Review:** Periodic review order-up-to (R, S)")
    st.caption("• **Newsvendor:** Single-period critical fractile stocking")
    st.caption("• **Multicriteria ABC:** Weighted min-max SKU classification")
    st.caption("• **AI Agent:** Natural language supply chain inquiry")
    st.divider()
    st.caption("Powered by `inventory_tools.py` & `inventory_agent.py`")

    # Data Upload Section (Last section in the sidebar)
    st.divider()
    st.subheader("Data Upload")
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

# =====================================================================
# CSV Data Processing, Schema Detection & Session-State Sync Helpers
# (Core Sales & Hits ABCD functions are imported from inventory_tools.py
#  and re-exported here for full backward compatibility.)
# =====================================================================


def build_sales_hits_display_df(df_classified: pd.DataFrame, sales_col: str = "Sales ($)") -> pd.DataFrame:
    """
    Formats the Sales & Hits ABCD classified DataFrame for display with all required
    intermediate calculations, rankings, shares, cumulative percentages, and classifications.
    """
    cols_to_show = [
        "Item Number",
        "Item Name",
        "UoM",
        sales_col,
        "Hits",
        "Sales Rank",
        "Sales Share %",
        "Cumulative Sales %",
        "Sales Class",
        "Hits Rank",
        "Hits Share %",
        "Cumulative Hits %",
        "Hits Class",
        "Composite Score",
        "Composite Rank",
        "Cumulative Composite %",
        "Multicriteria Class",
        "Matrix Class",
    ]
    existing_cols = [c for c in cols_to_show if c in df_classified.columns]
    df_display = df_classified[existing_cols].copy()

    if sales_col in df_display.columns and "_Sales_Numeric" in df_classified.columns:
        df_display[sales_col] = df_classified["_Sales_Numeric"].apply(lambda x: f"${x:,.2f}")
    if "Hits" in df_display.columns and "_Hits_Numeric" in df_classified.columns:
        df_display["Hits"] = df_classified["_Hits_Numeric"].apply(lambda x: f"{x:,.0f}")
    for pct_col in ("Sales Share %", "Hits Share %"):
        if pct_col in df_display.columns:
            df_display[pct_col] = df_classified[pct_col].apply(lambda x: f"{x:.4f}%")
    for cum_col in ("Cumulative Sales %", "Cumulative Hits %", "Cumulative Composite %"):
        if cum_col in df_display.columns:
            df_display[cum_col] = df_classified[cum_col].apply(lambda x: f"{x:.2f}%")
    if "Composite Score" in df_display.columns:
        df_display["Composite Score"] = df_classified["Composite Score"].apply(lambda x: f"{x:.6f}")

    return df_display


def build_sales_hits_export_df(df_classified: pd.DataFrame, sales_col: str = "Sales ($)") -> pd.DataFrame:
    """Returns a clean export DataFrame containing all required Sales/Hits intermediate and ranking columns."""
    ordered_cols = [
        "Item Number",
        "Item Name",
        "UoM",
        sales_col,
        "Hits",
        "Sales Rank",
        "Sales Share %",
        "Cumulative Sales %",
        "Sales Class",
        "Hits Rank",
        "Hits Share %",
        "Cumulative Hits %",
        "Hits Class",
        "Composite Score",
        "Composite Rank",
        "Cumulative Composite %",
        "Multicriteria Class",
        "Matrix Class",
    ]
    base = df_classified.drop(columns=["_Sales_Numeric", "_Hits_Numeric"], errors="ignore").copy()
    front = [c for c in ordered_cols if c in base.columns]
    rest = [c for c in base.columns if c not in front]
    return base[front + rest]


def sync_uploaded_csv_to_session(df_uploaded: pd.DataFrame, filename: str, session_state: dict) -> dict:
    """
    Synchronizes a newly uploaded CSV DataFrame into session state so all models
    (Module A, Model 6, and the AI Natural Language Decision Agent) immediately reflect
    the newly uploaded dataset and never retain stale records from a previous upload.
    """
    df_clean = df_uploaded.copy()
    df_clean.columns = [str(c).strip() for c in df_clean.columns]
    schema_info = detect_csv_schema(df_clean)

    session_state["uploaded_raw_df"] = df_clean.copy()
    session_state["uploaded_raw_filename"] = filename

    if schema_info["has_classification_schema"]:
        s_col = schema_info["sales_col"]
        df_cls = perform_multicriteria_classification(
            df_clean,
            sales_col=s_col,
            hits_col="Hits",
            w_sales=0.5,
            w_hits=0.5,
        )
        session_state["sales_hits_uploaded_df"] = df_clean.copy()
        session_state["sales_hits_classified_df"] = df_cls.copy()
        session_state["sales_hits_filename"] = filename
        session_state["sales_hits_sales_col"] = s_col
        session_state["active_uploaded_schema"] = "sales_hits_abcd"
        if not schema_info["has_multicriteria_abc_schema"]:
            session_state.pop("mcic_uploaded_df", None)
            session_state.pop("mcic_uploaded_filename", None)

    if schema_info["has_multicriteria_abc_schema"]:
        session_state["mcic_uploaded_df"] = df_clean.copy()
        session_state["mcic_uploaded_filename"] = filename
        session_state["active_uploaded_schema"] = "multicriteria_abc"
        if not schema_info["has_classification_schema"]:
            session_state.pop("sales_hits_uploaded_df", None)
            session_state.pop("sales_hits_classified_df", None)
            session_state.pop("sales_hits_filename", None)
            session_state.pop("sales_hits_sales_col", None)

    if not schema_info["has_classification_schema"] and not schema_info["has_multicriteria_abc_schema"]:
        session_state["active_uploaded_schema"] = "inventory_overview" if schema_info["has_overview_schema"] else "unknown"

    return schema_info


def detect_csv_schema(df: pd.DataFrame) -> dict:
    """
    Detects which supported inventory CSV schema(s) match the uploaded DataFrame:
      1. Inventory Overview: Product, Category, Units, Unit Cost
      2. Sales & Hits ABCD Classification: Item Number, Item Name, UoM, Sales ($), Hits
      3. Multicriteria ABC Classification: SKU, Annual Demand, Unit Cost, Lead Time,
         Item Criticality, Demand Variability (case-insensitive / alias-aware)
    """
    cols_clean = [str(c).strip() for c in df.columns]
    cols_lower = {c.lower() for c in cols_clean}

    # Schema 1: Inventory Overview
    overview_required = ["Product", "Category", "Units", "Unit Cost"]
    has_overview = set(overview_required).issubset(cols_clean)

    # Schema 2: Sales & Hits ABCD Classification
    classification_required = ["Item Number", "Item Name", "UoM", "Hits"]
    sales_col = None
    for candidate in ["Sales ($)", "Sales", "Sales($)", "Sales Amount", "Sales_Amount", "Revenue"]:
        if candidate in cols_clean:
            sales_col = candidate
            break
    has_sales_hits = set(classification_required).issubset(cols_clean) and (sales_col is not None)

    # Schema 3: Multicriteria ABC Classification (SKU, Annual Demand, Unit Cost, Lead Time, Item Criticality, Demand Variability)
    mcic_field_aliases = {
        "sku": {"sku", "item", "item number", "item_number", "item_id", "item id", "product"},
        "annual_demand": {"annual_demand", "annual demand", "demand", "annual_usage", "annual usage"},
        "unit_cost": {"unit_cost", "unit cost", "unit cost ($)", "unit_price", "unit price", "cost"},
        "lead_time": {"lead_time", "lead time", "lead time (days)", "lead_time_days", "lead time days"},
        "item_criticality": {"item_criticality", "item criticality", "criticality", "criticality score"},
        "demand_variability": {"demand_variability", "demand variability", "variability", "demand cv", "cv"},
    }
    has_mcic_abc = all(bool(cols_lower & aliases) for aliases in mcic_field_aliases.values())

    detected = []
    if has_sales_hits:
        detected.append("sales_hits_abcd")
    if has_mcic_abc:
        detected.append("multicriteria_abc")
    if has_overview:
        detected.append("inventory_overview")

    return {
        "has_overview_schema": has_overview,
        "has_classification_schema": has_sales_hits,
        "sales_col": sales_col,
        "has_multicriteria_abc_schema": has_mcic_abc,
        "detected_schemas": detected,
    }


def submit_agent_question(
    user_query: str,
    uploaded_df: pd.DataFrame = None,
    sales_hits_df: pd.DataFrame = None,
) -> AgentResponse:
    """
    Executes the Streamlit AI Natural Language Decision Agent submission path.
    Accepts optional uploaded 6-column Multicriteria ABC and/or Sales & Hits ABCD
    DataFrames preserved in session state and passes them to InventoryDecisionAgent.process_question().
    """
    active_records = None
    if uploaded_df is not None and len(uploaded_df) > 0:
        clean_df = uploaded_df.dropna(how="all")
        if len(clean_df) > 0 and detect_csv_schema(clean_df)["has_multicriteria_abc_schema"]:
            active_records = clean_df.to_dict(orient="records")

    active_sh_df = None
    if sales_hits_df is not None and len(sales_hits_df) > 0:
        clean_sh = sales_hits_df.dropna(how="all")
        if len(clean_sh) > 0 and detect_csv_schema(clean_sh)["has_classification_schema"]:
            active_sh_df = clean_sh.copy()

    agent = InventoryDecisionAgent()
    return agent.process_question(
        user_query,
        uploaded_items=active_records,
        uploaded_sales_hits_df=active_sh_df,
    )


def build_weighted_score_chart(mc_res: MulticriteriaABCResult) -> alt.Chart:
    """
    Builds a ranked Altair bar chart of Weighted Inventory Scores in ascending numerical
    rank order, including dynamic horizontal ABC classification threshold lines (e.g., 0.70 and 0.40)
    whenever score-based thresholds are active.
    """
    df_scores = pd.DataFrame({
        "Rank": [int(itm.rank) for itm in mc_res.items],
        "SKU": [f"#{itm.rank} {itm.sku}" for itm in mc_res.items],
        "Weighted Score": [itm.weighted_score for itm in mc_res.items],
        "ABC Class": [itm.abc_class for itm in mc_res.items],
    })
    abc_color_scale = alt.Scale(domain=["A", "B", "C"], range=["#1D4ED8", "#0F766E", "#64748B"])
    bars = (
        alt.Chart(df_scores)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "SKU:N",
                sort=alt.EncodingSortField(field="Rank", order="ascending"),
                title="SKU (Ascending Rank Order)",
                axis=alt.Axis(labelAngle=-35, labelFontSize=12, titleFontSize=13, labelLimit=140),
            ),
            y=alt.Y(
                "Weighted Score:Q",
                title="Weighted Inventory Score",
                scale=alt.Scale(domain=[0, 1.08]),
                axis=alt.Axis(labelFontSize=12, titleFontSize=13, format=".2f"),
            ),
            color=alt.Color(
                "ABC Class:N",
                scale=abc_color_scale,
                legend=alt.Legend(title="ABC Class", labelFontSize=12, titleFontSize=12),
            ),
            tooltip=[
                alt.Tooltip("Rank:Q", title="Rank"),
                alt.Tooltip("SKU:N", title="SKU"),
                alt.Tooltip("Weighted Score:Q", title="Weighted Score", format=".6f"),
                alt.Tooltip("ABC Class:N", title="ABC Class"),
            ],
        )
    )

    if mc_res.threshold_method == "score":
        thr_df = pd.DataFrame([
            {
                "Threshold": float(mc_res.class_a_threshold),
                "Label": f"Class A Threshold ({mc_res.class_a_threshold:.2f})",
                "LineColor": "#DC2626",
            },
            {
                "Threshold": float(mc_res.class_b_threshold),
                "Label": f"Class B Threshold ({mc_res.class_b_threshold:.2f})",
                "LineColor": "#D97706",
            },
        ])
        rules = (
            alt.Chart(thr_df)
            .mark_rule(strokeDash=[6, 4], strokeWidth=2)
            .encode(
                y=alt.Y("Threshold:Q"),
                color=alt.Color("LineColor:N", scale=None),
                tooltip=[alt.Tooltip("Label:N", title="Cutoff")],
            )
        )
        labels = (
            alt.Chart(thr_df)
            .mark_text(align="right", baseline="bottom", dx=-6, dy=-4, fontSize=12, fontWeight="bold")
            .encode(
                x=alt.value("width"),
                y=alt.Y("Threshold:Q"),
                text="Label:N",
                color=alt.Color("LineColor:N", scale=None),
            )
        )
        return alt.layer(bars, rules, labels).properties(height=360)

    return bars.properties(height=360)


# =====================================================================
# CSV Data Processing & Analysis (when CSV is uploaded in sidebar)
# =====================================================================

if uploaded_file is not None:
    st.header("📁 Uploaded Inventory Data & Analysis")
    try:
        # 1. Read CSV file into pandas DataFrame
        df_uploaded = pd.read_csv(uploaded_file)

        # Normalize column names by stripping whitespace
        df_uploaded.columns = df_uploaded.columns.str.strip()

        # Detect schemas and refresh session state cleanly for all models & AI Decision Agent
        uploaded_filename = getattr(uploaded_file, "name", "uploaded_inventory.csv")
        schema_info = sync_uploaded_csv_to_session(df_uploaded, uploaded_filename, st.session_state)
        has_overview_schema = schema_info["has_overview_schema"]
        has_classification_schema = schema_info["has_classification_schema"]
        sales_col = schema_info["sales_col"]
        has_multicriteria_abc_schema = schema_info["has_multicriteria_abc_schema"]

        if not has_overview_schema and not has_classification_schema and not has_multicriteria_abc_schema:
            st.error(
                "⚠️ Uploaded CSV file does not match any supported inventory schema:\n\n"
                "• **Multicriteria ABC Classification Schema:** Requires `SKU`, `Annual Demand`, `Unit Cost`, `Lead Time`, `Item Criticality`, `Demand Variability`\n"
                "• **Sales & Hits ABCD Classification Schema:** Requires `Item Number`, `Item Name`, `UoM`, `Sales ($)`, `Hits`\n"
                "• **Inventory Overview Schema:** Requires `Product`, `Category`, `Units`, `Unit Cost`\n\n"
                f"**Columns detected in uploaded file:** {', '.join(df_uploaded.columns)}"
            )

        # =================================================================
        # MODULE C: Multicriteria ABC Schema (SKU, Annual Demand, Unit Cost, Lead Time, Criticality, Variability)
        # =================================================================
        if has_multicriteria_abc_schema:
            # Persist in session state so Multicriteria ABC module & AI Decision Agent share the uploaded dataset
            st.session_state["mcic_uploaded_df"] = df_uploaded.copy()
            st.session_state["mcic_uploaded_filename"] = getattr(uploaded_file, "name", "uploaded_inventory.csv")

            st.subheader("🏷️ Multicriteria ABC Inventory Dataset Loaded")
            st.success(
                f"✅ **Multicriteria ABC Schema Detected (`{st.session_state['mcic_uploaded_filename']}`):** "
                f"**{len(df_uploaded)} SKUs** loaded and preserved in session state. "
                f"You can now customize weights/thresholds in **Multicriteria Inventory Classification** "
                f"or ask the **🤖 AI Natural Language Decision Agent** to analyze this dataset."
            )

            # Run real deterministic Multicriteria ABC calculation (never hardcoded)
            sidebar_mcic_records = df_uploaded.dropna(how="all").to_dict(orient="records")
            sidebar_mcic_res = calculate_multicriteria_abc(items=sidebar_mcic_records)

            mc_top1, mc_top2 = st.columns([1.0, 2.2])
            mc_top1.metric("Uploaded SKUs", f"{sidebar_mcic_res.total_items:,}")
            mc_top2.metric("Total Annual Dollar Usage", f"${sidebar_mcic_res.total_annual_dollar_usage:,.2f}")

            mc_k1, mc_k2, mc_k3 = st.columns(3)
            mc_k1.metric("Class A SKUs", f"{sidebar_mcic_res.class_summary['A']['count']}", f"{sidebar_mcic_res.class_summary['A']['pct_dollar_usage']:.1f}% ADU")
            mc_k2.metric("Class B SKUs", f"{sidebar_mcic_res.class_summary['B']['count']}", f"{sidebar_mcic_res.class_summary['B']['pct_dollar_usage']:.1f}% ADU")
            mc_k3.metric("Class C SKUs", f"{sidebar_mcic_res.class_summary['C']['count']}", f"{sidebar_mcic_res.class_summary['C']['pct_dollar_usage']:.1f}% ADU")

            sidebar_preview_rows = [
                {
                    "Rank": itm.rank,
                    "SKU": itm.sku,
                    "Annual Demand": itm.annual_demand,
                    "Unit Cost ($)": f"${itm.unit_cost:,.2f}",
                    "Annual Dollar Usage ($)": f"${itm.annual_dollar_usage:,.2f}",
                    "Lead Time": itm.lead_time,
                    "Item Criticality": itm.item_criticality,
                    "Demand Variability": itm.demand_variability,
                    "Weighted Score": round(itm.weighted_score, 4),
                    "ABC Class": itm.abc_class,
                }
                for itm in sidebar_mcic_res.items
            ]
            st.markdown("##### Quick Ranked Preview (Default Weights: 40% ADU, 20% Lead Time, 25% Criticality, 15% Variability)")
            st.dataframe(pd.DataFrame(sidebar_preview_rows), width="stretch")

        # =================================================================
        # MODULE A: Multicriteria Inventory Classification (Sales & Hits)
        # =================================================================
        if has_classification_schema:
            st.subheader("🏷️ Multicriteria Inventory Classification (A, B, C, D Classes — Provisional 50/50 Methodology)")
            st.caption(
                "Combines **Sales ($)** (monetary revenue impact) and **Hits** (pick transaction velocity) "
                "using Python and pandas. **Provisional Methodology:** Preserves the 50%/50% composite-score "
                "and 70%/90%/98% cumulative Pareto rules pending final BAN 517 lecture specification."
            )

            # Use the freshly classified DataFrame synced in session state
            df_classified = st.session_state["sales_hits_classified_df"]

            # Metadata & Data Integrity Audit
            total_items = len(df_uploaded)
            classified_items = len(df_classified)
            missing_items = int(df_classified["Multicriteria Class"].isna().sum())
            duplicate_records = int(df_uploaded.duplicated().sum())
            duplicate_item_nums = int(df_uploaded["Item Number"].duplicated().sum()) if "Item Number" in df_uploaded.columns else 0

            meta_c1, meta_c2, meta_c3, meta_c4 = st.columns([1, 1, 1, 1.5])
            meta_c1.metric("Total Items Uploaded", f"{total_items:,}")
            meta_c2.metric("Total Items Classified", f"{classified_items:,}")
            meta_c3.metric("Missing Records", f"{missing_items}")
            meta_c4.metric("Duplicate Items", f"{duplicate_item_nums}")

            # Audit confirmation badge
            abcd_sum = int(df_classified["Multicriteria Class"].isin(["A", "B", "C", "D"]).sum())
            if total_items == classified_items == abcd_sum and missing_items == 0 and duplicate_records == 0:
                st.success(
                    f"✅ **Audit Verified:** All **{total_items}** inventory items are accounted for and classified "
                    f"into A, B, C, or D without missing or duplicated records (100% record retention). "
                    f"Dataset is now shared with **Model 6 (Multicriteria Inventory Classification)** and the **🤖 AI Natural Language Decision Agent**."
                )
            else:
                st.warning(
                    f"⚠️ **Audit Notice:** {classified_items}/{total_items} items classified (valid ABCD: {abcd_sum}). "
                    f"Missing: {missing_items}, Duplicate records: {duplicate_records}."
                )

            # Display Classification Rules and Thresholds (explicitly marked provisional)
            with st.expander("📐 Provisional Classification Rules & Thresholds Used to Assign Each Class", expanded=True):
                st.warning(
                    "⚠️ **Provisional Methodology Notice:** The equal 50%/50% composite-score weights and 70%/90%/98% "
                    "Pareto thresholds below are **temporarily preserved as provisional** pending the exact BAN 517 lecture methodology."
                )
                st.markdown(r"""
                **Provisional Multicriteria Inventory Classification Rules & Thresholds:**

                1. **Monetary Dimension — Sales ($) Pareto Thresholds:**
                   - Sorted by `Sales ($)` descending (`mergesort`); `Sales Rank`, `Sales Share %`, and `Cumulative Sales %` determine `Sales Class`:
                   - **Class A:** Cumulative Sales $\le 70\%$ (includes the item crossing $70\%$)
                   - **Class B:** Cumulative Sales $70\% - 90\%$ (next $20\%$)
                   - **Class C:** Cumulative Sales $90\% - 98\%$ (next $8\%$)
                   - **Class D:** Cumulative Sales $> 98\%$ (trailing $2\%$)

                2. **Transaction Velocity Dimension — Hits Pareto Thresholds:**
                   - Sorted by `Hits` descending (`mergesort`); `Hits Rank`, `Hits Share %`, and `Cumulative Hits %` determine `Hits Class`:
                   - **Class A:** Cumulative Hits $\le 70\%$ (includes the item crossing $70\%$)
                   - **Class B:** Cumulative Hits $70\% - 90\%$ (next $20\%$)
                   - **Class C:** Cumulative Hits $90\% - 98\%$ (next $8\%$)
                   - **Class D:** Cumulative Hits $> 98\%$ (trailing $2\%$)

                3. **Provisional Multi-Attribute Composite Scoring Formula (Final Multicriteria Class):**
                   $$\text{Composite Score}_i = 0.50 \times \left(\frac{\text{Sales}_i}{\sum \text{Sales}}\right) + 0.50 \times \left(\frac{\text{Hits}_i}{\sum \text{Hits}}\right)$$
                   - Equal provisional weighting ($50\%$ Sales contribution $+ 50\%$ Hits contribution).
                   - Items are sorted by `Composite Score` descending (`Composite Rank`) and assigned to **Final Multicriteria Class (A, B, C, D)** using the provisional cumulative cutoffs ($\le 70\% \to \text{A}$, $70\%-90\% \to \text{B}$, $90\%-98\% \to \text{C}$, $> 98\% \to \text{D}$).

                4. **2D Operational Cross-Classification Matrix (`Matrix Class`):**
                   - Combines individual `Sales Class` and `Hits Class` (e.g. `AA`, `AB`, `AD`, `DA`, `DD`) for warehouse slotting, cycle count frequencies, and replenishment review policies.
                """)

            tot_portfolio_sales = float(df_classified["_Sales_Numeric"].sum())
            tot_portfolio_hits = float(df_classified["_Hits_Numeric"].sum())

            # Count of items in each Multicriteria Class
            class_counts = df_classified["Multicriteria Class"].value_counts().to_dict()
            cnt_a = class_counts.get("A", 0)
            cnt_b = class_counts.get("B", 0)
            cnt_c = class_counts.get("C", 0)
            cnt_d = class_counts.get("D", 0)
            n_items = len(df_classified) if len(df_classified) > 0 else 1

            # Sales in each class
            class_sales = df_classified.groupby("Multicriteria Class")["_Sales_Numeric"].sum().to_dict()
            sales_a = class_sales.get("A", 0.0)
            sales_b = class_sales.get("B", 0.0)
            sales_c = class_sales.get("C", 0.0)
            sales_d = class_sales.get("D", 0.0)

            # Executive KPI Cards — Two-Row Layout so all dollar amounts & percentages are 100% visible
            st.markdown("##### Executive Portfolio Summary")
            kpi_row1_c1, kpi_row1_c2 = st.columns(2)
            kpi_row1_c1.markdown(
                f'<div class="metric-card">'
                f'<div class="kpi-label">Total Portfolio Sales ($)</div>'
                f'<div class="kpi-value">${tot_portfolio_sales:,.2f}</div>'
                f'<div class="kpi-sub">{len(df_classified):,} Total Classified Inventory Items</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            kpi_row1_c2.markdown(
                f'<div class="metric-card">'
                f'<div class="kpi-label">Total Pick Hits</div>'
                f'<div class="kpi-value">{tot_portfolio_hits:,.0f} Hits</div>'
                f'<div class="kpi-sub">Avg {tot_portfolio_hits / n_items:,.1f} hits/item | Avg ${tot_portfolio_sales / n_items:,.2f} sales/item</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            kpi_row2 = st.columns(4)
            abcd_cards = [
                ("Class A Items", cnt_a, sales_a),
                ("Class B Items", cnt_b, sales_b),
                ("Class C Items", cnt_c, sales_c),
                ("Class D Items", cnt_d, sales_d),
            ]
            for col_obj, (lbl, c_cnt, c_sales) in zip(kpi_row2, abcd_cards):
                pct_i = (c_cnt / n_items * 100.0) if n_items > 0 else 0.0
                pct_s = (c_sales / tot_portfolio_sales * 100.0) if tot_portfolio_sales > 0 else 0.0
                col_obj.markdown(
                    f'<div class="metric-card">'
                    f'<div class="kpi-label">{lbl}</div>'
                    f'<div class="kpi-value">{c_cnt} ({pct_i:.1f}%)</div>'
                    f'<div class="kpi-sub">${c_sales:,.2f} ({pct_s:.2f}% Sales)</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # =============================================================
            # Top 5 Items by Sales for Each Final Inventory Class
            # =============================================================
            st.markdown("---")
            st.subheader("Top 5 Items by Sales for Each Final Inventory Class")
            st.caption(
                "Separate tables for Classes A, B, C, and D, each showing Item Number, Item Name, "
                "Sales ($), Hits, and Final Multicriteria Class, sorted from highest to lowest Sales ($)."
            )

            col_top_a, col_top_b = st.columns(2)
            with col_top_a:
                st.markdown("##### 🥇 Class A — Top 5 Items by Sales")
                tbl_a = get_top_items_by_sales(df_classified, "A", top_n=5)
                if len(tbl_a) > 0:
                    st.dataframe(tbl_a, width="stretch")
                else:
                    st.info("No items in Class A.")

                st.markdown("##### 🥉 Class C — Top 5 Items by Sales")
                tbl_c = get_top_items_by_sales(df_classified, "C", top_n=5)
                if len(tbl_c) > 0:
                    st.dataframe(tbl_c, width="stretch")
                else:
                    st.info("No items in Class C.")

            with col_top_b:
                st.markdown("##### 🥈 Class B — Top 5 Items by Sales")
                tbl_b = get_top_items_by_sales(df_classified, "B", top_n=5)
                if len(tbl_b) > 0:
                    st.dataframe(tbl_b, width="stretch")
                else:
                    st.info("No items in Class B.")

                st.markdown("##### 📦 Class D — Top 5 Items by Sales")
                tbl_d = get_top_items_by_sales(df_classified, "D", top_n=5)
                if len(tbl_d) > 0:
                    st.dataframe(tbl_d, width="stretch")
                else:
                    st.info("No items in Class D.")

            st.markdown("---")

            # Analytics Tabs
            tab_summary, tab_matrix, tab_table = st.tabs([
                "📊 Classification Distribution & Charts",
                "🎯 2D Multicriteria Matrix (Sales × Hits)",
                "📋 Complete Classified Inventory Table"
            ])

            with tab_summary:
                # Grouped summary table (Final Multicriteria Class with Total verification row)
                st.markdown("##### Final Multicriteria ABCD Category Summary")
                df_summary = summarize_abcd_classification(df_classified, class_col="Multicriteria Class", include_total=True)
                st.dataframe(df_summary, width="stretch")

                # Side-by-side single-criterion summaries for complete auditability
                sub_col1, sub_col2 = st.columns(2)
                with sub_col1:
                    st.markdown("##### Individual Sales ($) ABCD Summary")
                    df_sales_summary = summarize_abcd_classification(df_classified, class_col="Sales Class", include_total=True)
                    st.dataframe(df_sales_summary[["Class", "Item Count", "% of Items", "Total Sales ($)", "% of Sales"]], width="stretch")
                with sub_col2:
                    st.markdown("##### Individual Hits ABCD Summary")
                    df_hits_summary = summarize_abcd_classification(df_classified, class_col="Hits Class", include_total=True)
                    st.dataframe(df_hits_summary[["Class", "Item Count", "% of Items", "Total Hits", "% of Hits"]], width="stretch")

                # Charts
                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    st.markdown("**Item Count by Multicriteria Class**")
                    chart_counts = pd.DataFrame({
                        "Class": ["A", "B", "C", "D"],
                        "Items": [cnt_a, cnt_b, cnt_c, cnt_d]
                    }).set_index("Class")
                    st.bar_chart(chart_counts["Items"])

                with chart_col2:
                    st.markdown("**Total Sales ($) by Multicriteria Class**")
                    chart_sales_df = pd.DataFrame({
                        "Class": ["A", "B", "C", "D"],
                        "Sales ($)": [sales_a, sales_b, sales_c, sales_d]
                    }).set_index("Class")
                    st.bar_chart(chart_sales_df["Sales ($)"])

            with tab_matrix:
                st.markdown("##### 2D Cross-Classification Matrix (`Sales Class` × `Hits Class`)")
                st.caption("Distribution of SKUs across monetary volume (Sales) and physical pick frequency (Hits).")
                matrix_df = pd.crosstab(
                    df_classified["Sales Class"],
                    df_classified["Hits Class"],
                    margins=True,
                    margins_name="Total"
                )
                st.dataframe(matrix_df, width="stretch")

                st.markdown("""
                **Operational Management Strategies:**
                - **Class A-A (High Sales, High Hits):** Fast-moving top earners. Place near shipping bays; implement continuous review, automated replenishment, and tight cycle counts.
                - **Class A-D (High Sales, Low Hits):** High dollar value, slow movement. Expensive capital risk; store in secure high-bay locations with periodic review.
                - **Class D-A (Low Sales, High Hits):** Low unit revenue, high pick frequency. Essential consumable components; position at ergonomic pick faces to minimize picker travel.
                - **Class D-D (Low Sales, Low Hits):** Dead or obsolete stock candidates. Review for vendor rationalization, minimum batch sizing, or liquidation.
                """)

            with tab_table:
                st.markdown("##### Enriched Inventory Dataset (Individual & Final Multicriteria Classifications)")
                ctrl_c1, ctrl_c2 = st.columns([1.2, 1.0])
                with ctrl_c1:
                    filter_choice = st.radio(
                        "Filter by Final Multicriteria Class:",
                        ["All", "A", "B", "C", "D"],
                        horizontal=True
                    )
                with ctrl_c2:
                    sort_choice = st.selectbox(
                        "Sort Items By:",
                        [
                            "Original Order",
                            "Sales ($) Descending",
                            "Hits Descending",
                            "Composite Score Descending"
                        ],
                        index=0
                    )

                df_view = df_classified if filter_choice == "All" else df_classified[df_classified["Multicriteria Class"] == filter_choice]
                if sort_choice == "Sales ($) Descending":
                    df_view = df_view.sort_values(by="_Sales_Numeric", ascending=False, kind="mergesort")
                elif sort_choice == "Hits Descending":
                    df_view = df_view.sort_values(by="_Hits_Numeric", ascending=False, kind="mergesort")
                elif sort_choice == "Composite Score Descending":
                    df_view = df_view.sort_values(by="Composite Score", ascending=False, kind="mergesort")

                # Prepare clean display DataFrame with ALL intermediate calculations & rankings
                df_display = build_sales_hits_display_df(df_view, sales_col=sales_col)
                st.dataframe(df_display, width="stretch")

                # Export Classified CSV including all intermediate calculations & rankings
                csv_download = build_sales_hits_export_df(df_classified, sales_col=sales_col).to_csv(index=False)
                st.download_button(
                    label="📥 Download Classified Inventory CSV (All Intermediate Calculations & Ranks)",
                    data=csv_download,
                    file_name="classified_inventory_results.csv",
                    mime="text/csv",
                    width="stretch"
                )

        # =================================================================
        # MODULE B: Existing Inventory Overview (Product, Category, Units, Unit Cost)
        # =================================================================
        if has_overview_schema:
            st.subheader("📊 Basic Inventory Portfolio Overview")
            meta_c1, meta_c2, meta_c3 = st.columns([1, 1, 2])
            meta_c1.metric("Number of Rows", f"{len(df_uploaded):,}")
            meta_c2.metric("Number of Columns", f"{len(df_uploaded.columns):,}")
            meta_c3.write(f"**Column Names:** {', '.join(df_uploaded.columns)}")

            st.markdown("##### Uploaded Dataframe Preview")
            st.dataframe(df_uploaded, width="stretch")

            # DATA ANALYSIS using pandas and the uploaded dataframe:
            df_analysis = df_uploaded.copy()
            df_analysis["Units"] = pd.to_numeric(df_analysis["Units"], errors="coerce").fillna(0)
            df_analysis["Unit Cost"] = pd.to_numeric(df_analysis["Unit Cost"], errors="coerce").fillna(0.0)

            # 1. Calculate total Units
            total_units = float(df_analysis["Units"].sum())

            # 2. Calculate average Unit Cost
            avg_unit_cost = float(df_analysis["Unit Cost"].mean()) if len(df_analysis) > 0 else 0.0

            # 3. Identify Product with highest Units
            if len(df_analysis) > 0:
                highest_idx = df_analysis["Units"].idxmax()
                highest_product = str(df_analysis.loc[highest_idx, "Product"])
                highest_units = float(df_analysis.loc[highest_idx, "Units"])
            else:
                highest_product = "N/A"
                highest_units = 0.0

            # 4. Group data by Category and calculate total Units for each Category
            category_units_df = (
                df_analysis.groupby("Category")["Units"]
                .sum()
                .reset_index()
                .sort_values(by="Units", ascending=False)
            )

            # 5. Create new calculated column: Inventory Value = Units × Unit Cost
            df_analysis["Inventory Value"] = df_analysis["Units"] * df_analysis["Unit Cost"]

            # 6. Calculate total Inventory Value across all products
            total_inventory_value = float(df_analysis["Inventory Value"].sum())

            # RESULTS DISPLAY
            st.markdown("##### Key Inventory Metrics")
            kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
            kpi_c1.metric("Total Units", f"{total_units:,.0f}")
            kpi_c2.metric("Average Unit Cost", f"${avg_unit_cost:,.2f}")
            kpi_c3.metric("Product with Highest Units", f"{highest_product}", f"{highest_units:,.0f} units")
            kpi_c4.metric("Total Inventory Value", f"${total_inventory_value:,.2f}")

            # Total Units by Category
            st.markdown("##### Total Units by Category")
            cat_col1, cat_col2 = st.columns([1, 1.2])
            with cat_col1:
                st.dataframe(category_units_df, width="stretch")
            with cat_col2:
                st.bar_chart(category_units_df.set_index("Category")["Units"])

            # Dataframe including the new Inventory Value column with currency formatting
            st.markdown("##### Complete Inventory Dataframe (with Calculated Inventory Value)")
            df_display = df_analysis.copy()
            df_display["Unit Cost"] = df_display["Unit Cost"].apply(lambda x: f"${x:,.2f}")
            df_display["Inventory Value"] = df_display["Inventory Value"].apply(lambda x: f"${x:,.2f}")
            st.dataframe(df_display, width="stretch")

    except Exception as e:
        st.error(f"Error reading or processing CSV file: {str(e)}")

    st.divider()

# =====================================================================
# Model Selection Dropdown
# =====================================================================

model = st.selectbox(
    "Select an Inventory Model",
    [
        "Economic Order Quantity (EOQ)",
        "Quantity Discount Model",
        "Safety Stock and Reorder Point",
        "Fixed-Period Review",
        "Newsvendor Model",
        "Multicriteria Inventory Classification",
        "🤖 AI Natural Language Decision Agent"
    ],
    index=0
)

st.divider()


# =====================================================================
# Model 1: Economic Order Quantity (EOQ)
# =====================================================================

if model == "Economic Order Quantity (EOQ)":
    st.header("📦 Economic Order Quantity (EOQ) Calculator")
    st.write(
        "Find the optimal order quantity ($Q^* = \\sqrt{\\frac{2DS}{H}}$) that minimizes the total annual inventory cost "
        "by converting demand and holding costs into consistent **annual** units before calculation."
    )

    period_label_to_key = {
        "Annual (per year)": "annual",
        "Monthly (per month)": "monthly",
        "Weekly (per week)": "weekly",
        "Daily (per day)": "daily",
    }
    period_short_unit = {
        "annual": "year",
        "monthly": "month",
        "weekly": "week",
        "daily": "day",
    }

    col1, col2, col3 = st.columns([1.1, 1.1, 1.0])

    with col1:
        st.subheader("1. Demand & Ordering")
        demand_period_label = st.selectbox(
            "Demand Time Unit",
            list(period_label_to_key.keys()),
            index=0,
            help="Select whether your demand input is daily, weekly, monthly, or annual."
        )
        demand_period_key = period_label_to_key[demand_period_label]
        demand_unit_short = period_short_unit[demand_period_key]
        raw_demand = st.number_input(
            f"Demand (units/{demand_unit_short})",
            min_value=0.01,
            value=12000.0 if demand_period_key == "annual" else (1000.0 if demand_period_key == "monthly" else (250.0 if demand_period_key == "weekly" else 40.0)),
            step=100.0 if demand_period_key in ("annual", "monthly") else 10.0,
            help=f"Customer demand in physical units per {demand_unit_short}."
        )
        ordering_cost = st.number_input(
            "Ordering / Setup Cost (S, $ per order)",
            min_value=0.01,
            value=50.0,
            step=5.0,
            help="Fixed administrative and handling expense incurred each time an order is placed."
        )

    with col2:
        st.subheader("2. Holding / Carrying Cost")
        holding_mode = st.radio(
            "Holding Cost Specification",
            ["Fixed Holding Cost ($/unit)", "Percentage of Unit Purchase Price (%)"],
            help="Specify carrying cost as either a fixed dollar amount per unit or a percentage of purchase price."
        )
        holding_period_label = st.selectbox(
            "Holding Cost Time Unit",
            list(period_label_to_key.keys()),
            index=0,
            help="Select the time period for your holding cost input (automatically annualized before EOQ)."
        )
        holding_period_key = period_label_to_key[holding_period_label]
        holding_unit_short = period_short_unit[holding_period_key]

        unit_cost = None
        holding_cost_rate = None
        holding_cost_per_unit = None

        if holding_mode == "Fixed Holding Cost ($/unit)":
            holding_cost_per_unit = st.number_input(
                f"Holding Cost per Unit (H, $/unit/{holding_unit_short})",
                min_value=0.0001,
                value=4.0,
                step=0.25,
                format="%.4f",
                help=f"Capital, warehousing, insurance, and obsolescence expense per unit per {holding_unit_short}."
            )
        else:
            unit_cost = st.number_input(
                "Unit Purchase Price (C, $)",
                min_value=0.01,
                value=25.0,
                step=1.0,
                help="Purchase cost paid per unit to the supplier."
            )
            holding_rate_pct = st.number_input(
                f"Holding Rate (h, % of unit price per {holding_unit_short})",
                min_value=0.01,
                max_value=100.0,
                value=20.0,
                step=1.0,
                help=f"Carrying cost rate as a percentage of unit purchase cost per {holding_unit_short}."
            )
            holding_cost_rate = holding_rate_pct / 100.0

    with col3:
        st.subheader("3. Operational Parameters")
        lead_time_days = st.number_input(
            "Replenishment Lead Time (days, optional)",
            min_value=0.0,
            value=5.0,
            step=1.0,
            help="Time required from order placement to delivery arrival."
        )
        work_days = st.number_input(
            "Operating Days per Year",
            min_value=1.0,
            max_value=366.0,
            value=365.0,
            step=5.0,
            help="Annual operating or business days used for daily-to-annual conversion and cycle time (e.g., 365 calendar or 250 business days)."
        )
        st.caption("Standard annualization factors: **12 months/yr**, **52 weeks/yr**, and **Operating Days/yr** above.")

    # Live Unit Conversion Preview when non-annual inputs are selected
    d_factor_prev = get_annualization_factor(demand_period_key, work_days=work_days)
    h_factor_prev = get_annualization_factor(holding_period_key, work_days=work_days)
    if demand_period_key != "annual" or holding_period_key != "annual":
        preview_parts = []
        if demand_period_key != "annual":
            preview_parts.append(
                f"Demand: **{raw_demand:,.2f} units/{demand_unit_short} × {d_factor_prev:g} = {raw_demand * d_factor_prev:,.2f} units/year**"
            )
        if holding_period_key != "annual":
            raw_h_prev = holding_cost_per_unit if holding_cost_per_unit is not None else (holding_cost_rate * unit_cost)
            preview_parts.append(
                f"Holding Cost: **${raw_h_prev:,.4f}/unit/{holding_unit_short} × {h_factor_prev:g} = ${raw_h_prev * h_factor_prev:,.4f}/unit/year**"
            )
        st.info("🔄 **Automatic Annual Unit Conversion:** " + " | ".join(preview_parts))

    if st.button("Calculate EOQ", type="primary", width="stretch"):
        try:
            # Deterministic execution via inventory_tools.py (converts demand & holding cost to annual units)
            result = calculate_eoq(
                annual_demand=raw_demand,
                ordering_cost=ordering_cost,
                holding_cost_per_unit=holding_cost_per_unit,
                holding_cost_rate=holding_cost_rate,
                unit_cost=unit_cost,
                lead_time_days=lead_time_days if lead_time_days > 0 else None,
                work_days=work_days,
                demand_period=demand_period_key,
                holding_cost_period=holding_period_key,
            )

            st.markdown(
                f'<div class="rec-box">'
                f'<h4>🎯 Executive Recommendation (Final Answer)</h4>'
                f'<b>Order {result.optimal_order_quantity:,.2f} units (≈ {round(result.optimal_order_quantity):,} units)</b> per replenishment order '
                f'(approx. <b>{result.orders_per_year:.2f} orders/year</b>). '
                f'Total annual inventory policy cost is <b>${result.total_inventory_cost:,.2f}</b>.'
                f'</div>',
                unsafe_allow_html=True
            )

            # Key Performance Indicators
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Optimal Batch Size (Q*)", f"{result.optimal_order_quantity:,.2f} units", f"{round(result.optimal_order_quantity):,} rounded")
            kpi2.metric("Total Inventory Cost", f"${result.total_inventory_cost:,.2f}")
            kpi3.metric("Annual Ordering Cost", f"${result.annual_ordering_cost:,.2f}")
            kpi4.metric("Annual Holding Cost", f"${result.annual_holding_cost:,.2f}")

            kpi5, kpi6, kpi7, kpi8 = st.columns(4)
            kpi5.metric("Order Frequency", f"{result.orders_per_year:.2f} orders/yr")
            kpi6.metric("Cycle Time Between Orders", f"{result.cycle_time_days:.1f} days", f"{result.cycle_time_years*52:.1f} weeks")
            kpi7.metric("Average Cycle Inventory", f"{result.average_cycle_inventory:,.1f} units")
            if result.reorder_point is not None:
                kpi8.metric("Reorder Point (ROP)", f"{result.reorder_point:,.1f} units", "Place order at this level")
            elif result.total_acquisition_cost is not None:
                kpi8.metric("Total Acquisition Cost", f"${result.total_acquisition_cost:,.2f}")

            # Original vs Converted Annual Inputs
            st.subheader("🔄 Original Inputs vs. Converted Annual Inputs")
            orig_col, conv_col = st.columns(2)
            with orig_col:
                orig_h_val = result.original_holding_cost if result.original_holding_cost is not None else result.holding_cost_per_unit
                orig_rows = [
                    {"Input Parameter": "Demand", "Original Value": f"{result.original_demand:,.2f} units / {period_short_unit[result.demand_period]}"},
                    {"Input Parameter": "Ordering / Setup Cost (S)", "Original Value": f"${result.ordering_cost:,.2f} / order"},
                    {"Input Parameter": "Holding Cost per Unit", "Original Value": f"${orig_h_val:,.4f} / unit / {period_short_unit[result.holding_cost_period]}"},
                    {"Input Parameter": "Operating Days per Year", "Original Value": f"{work_days:g} days/year"},
                ]
                if unit_cost is not None and holding_cost_rate is not None:
                    orig_rows.append({"Input Parameter": "Unit Cost & Holding Rate", "Original Value": f"${unit_cost:,.2f} × {holding_cost_rate*100:.2f}% / {period_short_unit[result.holding_cost_period]}"})
                st.markdown("**Original Inputs**")
                st.table(pd.DataFrame(orig_rows))

            with conv_col:
                d_fac = result.converted_inputs.get("demand_annualization_factor", 1.0)
                h_fac = result.converted_inputs.get("holding_annualization_factor", 1.0)
                conv_rows = [
                    {
                        "Annualized Parameter": "Annual Demand (D)",
                        "Conversion": f"{result.original_demand:,.2f} × {d_fac:g}",
                        "Annual Value": f"{result.annual_demand:,.2f} units/year"
                    },
                    {
                        "Annualized Parameter": "Ordering Cost (S)",
                        "Conversion": "Per order (invariant)",
                        "Annual Value": f"${result.ordering_cost:,.2f} / order"
                    },
                    {
                        "Annualized Parameter": "Annual Holding Cost (H)",
                        "Conversion": f"${orig_h_val:,.4f} × {h_fac:g}",
                        "Annual Value": f"${result.holding_cost_per_unit:,.4f} / unit/year"
                    },
                ]
                st.markdown("**Converted Annual Inputs (Consistent Time Units)**")
                st.table(pd.DataFrame(conv_rows))

            # Cost Sensitivity Chart (strictly using annualized demand D)
            st.subheader("📊 Inventory Cost Trade-Off Curve")
            q_vals = np.linspace(max(10, result.optimal_order_quantity * 0.2), result.optimal_order_quantity * 2.5, 60)
            h_eff = result.holding_cost_per_unit
            d_eff = result.annual_demand
            df_costs = pd.DataFrame({
                "Order Quantity (Q)": q_vals,
                "Annual Ordering Cost ($)": (d_eff / q_vals) * ordering_cost,
                "Annual Holding Cost ($)": (q_vals / 2.0) * h_eff,
                "Total Annual Cost ($)": ((d_eff / q_vals) * ordering_cost) + ((q_vals / 2.0) * h_eff)
            }).set_index("Order Quantity (Q)")
            st.line_chart(df_costs)

            # Technical Details, Formula, Intermediate Calculations & Verification
            tab1, tab2, tab3 = st.tabs(["📐 Formula & Intermediate Calculations", "✅ Verification Audit", "📋 Model Assumptions"])
            with tab1:
                st.latex(r"Q^* = \sqrt{\frac{2 \cdot D \cdot S}{H}}")
                num_2ds = result.intermediate_calculations.get("numerator_2DS", 2.0 * result.annual_demand * result.ordering_cost)
                ratio_2ds_h = result.intermediate_calculations.get("ratio_2DS_over_H", num_2ds / result.holding_cost_per_unit)
                st.code(
                    f"1. Consistent Annual Inputs:\n"
                    f"   D = {result.annual_demand:,.2f} units/year\n"
                    f"   S = ${result.ordering_cost:,.2f} per order\n"
                    f"   H = ${result.holding_cost_per_unit:,.4f} per unit/year\n\n"
                    f"2. Intermediate Calculations:\n"
                    f"   2 * D * S       = 2 * {result.annual_demand:,.2f} * ${result.ordering_cost:,.2f} = {num_2ds:,.2f}\n"
                    f"   (2 * D * S) / H = {num_2ds:,.2f} / {result.holding_cost_per_unit:,.4f} = {ratio_2ds_h:,.2f}\n"
                    f"   Q*              = sqrt({ratio_2ds_h:,.2f}) = {result.optimal_order_quantity:,.4f} units\n\n"
                    f"3. Annual Cost Breakdown & Operating Cadence:\n"
                    f"   Annual Ordering Cost = (D / Q*) * S = ({result.annual_demand:,.2f} / {result.optimal_order_quantity:,.4f}) * ${result.ordering_cost:,.2f} = ${result.annual_ordering_cost:,.2f}\n"
                    f"   Annual Holding Cost  = (Q* / 2) * H = ({result.optimal_order_quantity:,.4f} / 2) * ${result.holding_cost_per_unit:,.4f} = ${result.annual_holding_cost:,.2f}\n"
                    f"   Total Inventory Cost = ${result.annual_ordering_cost:,.2f} + ${result.annual_holding_cost:,.2f} = ${result.total_inventory_cost:,.2f}\n"
                    f"   Orders per Year (N)  = {result.orders_per_year:,.2f} orders/year\n"
                    f"   Cycle Time (T)       = {result.cycle_time_days:,.1f} operating days ({result.cycle_time_years*52:,.2f} weeks)\n"
                    f"   Average Cycle Stock  = Q* / 2 = {result.average_cycle_inventory:,.2f} units\n\n"
                    f"4. Final Answer:\n"
                    f"   Optimal Order Quantity Q* = {result.optimal_order_quantity:,.2f} units (Rounded: {round(result.optimal_order_quantity):,} units)\n"
                    f"   Total Annual Inventory Cost = ${result.total_inventory_cost:,.2f}",
                    language="text"
                )
            with tab2:
                check_data = [
                    {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Details": c.message}
                    for c in result.checks
                ]
                st.table(pd.DataFrame(check_data))
            with tab3:
                for a in result.assumptions:
                    st.markdown(f"- {a}")

        except Exception as e:
            st.error(f"Calculation Error: {str(e)}")


# =====================================================================
# Model 2: Quantity Discount Model
# =====================================================================

elif model == "Quantity Discount Model":
    st.header("🏷️ Quantity Discount Model Calculator")
    st.write(
        "Evaluate all-units quantity discount schedules across price tiers. "
        "Compares feasible unconstrained EOQs and price breakpoints to identify the global cost-minimizing order lot size."
    )

    col1, col2 = st.columns([1.1, 1.1])

    with col1:
        st.subheader("1. Demand & Ordering")
        annual_demand = st.number_input(
            "Annual Demand (D, units/year)",
            min_value=1.0,
            value=5000.0,
            step=500.0,
            help="Total annual requirements."
        )
        ordering_cost = st.number_input(
            "Ordering / Setup Cost (S, $ per order)",
            min_value=0.01,
            value=50.0,
            step=5.0,
            help="Fixed cost per order."
        )

    with col2:
        st.subheader("2. Holding Cost Specification")
        qd_holding_type = st.radio(
            "Holding Cost Rule",
            ["Percentage of Unit Price (%)", "Fixed Cost ($/unit/year)"],
            help="In all-units discount models, holding cost is typically a percentage of each tier's unit purchase price."
        )
        holding_rate = None
        fixed_holding = None
        if qd_holding_type == "Percentage of Unit Price (%)":
            hr_pct = st.number_input("Annual Holding Rate (h, %)", min_value=0.1, max_value=100.0, value=20.0, step=1.0)
            holding_rate = hr_pct / 100.0
        else:
            fixed_holding = st.number_input("Fixed Holding Cost (H, $/unit/year)", min_value=0.01, value=4.0, step=0.5)

    st.subheader("3. Quantity Discount Price Schedule")
    st.write("Configure the discount tiers and price breaks (Min Qty, Max Qty, Unit Price):")

    default_tiers = [
        {"Tier": 1, "Min Qty": 1, "Max Qty": 499, "Unit Price ($)": 20.0},
        {"Tier": 2, "Min Qty": 500, "Max Qty": 999, "Unit Price ($)": 18.0},
        {"Tier": 3, "Min Qty": 1000, "Max Qty": 999999, "Unit Price ($)": 16.0},
    ]
    edited_tiers = st.data_editor(pd.DataFrame(default_tiers), num_rows="dynamic", width="stretch")

    if st.button("Calculate Quantity Discount", type="primary", width="stretch"):
        try:
            # Parse schedule from edited table
            schedule = []
            for _, row in edited_tiers.iterrows():
                min_q = float(row["Min Qty"])
                max_q_raw = row["Max Qty"]
                max_q = None if pd.isna(max_q_raw) or float(max_q_raw) >= 999999 else float(max_q_raw)
                p_val = float(row["Unit Price ($)"])
                schedule.append({"min_qty": min_q, "max_qty": max_q, "unit_price": p_val})

            if not schedule:
                st.error("Please provide at least one discount tier.")
            else:
                result = calculate_quantity_discount(
                    annual_demand=annual_demand,
                    ordering_cost=ordering_cost,
                    discount_schedule=schedule,
                    holding_cost_rate=holding_rate,
                    fixed_holding_cost=fixed_holding
                )

                st.markdown(
                    f'<div class="rec-box">'
                    f'<h4>🎯 Executive Recommendation</h4>'
                    f'Order <b>{result.optimal_order_quantity:,.0f} units</b> at <b>${result.optimal_unit_price:.2f}/unit</b> '
                    f'(<b>Tier {result.optimal_tier_id}</b>). '
                    f'Generates <b>${result.annual_savings:,.2f} ({result.percentage_savings:.1f}%)</b> in annual net savings '
                    f'compared to the baseline price tier.'
                    f'</div>',
                    unsafe_allow_html=True
                )

                # Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Recommended Tier", f"Tier {result.optimal_tier_id}", f"${result.optimal_unit_price:.2f}/unit")
                m2.metric("Optimal Order Quantity", f"{result.optimal_order_quantity:,.0f} units")
                m3.metric("Total Annual Cost", f"${result.optimal_total_cost:,.2f}")
                m4.metric("Annual Net Savings", f"${result.annual_savings:,.2f}", f"{result.percentage_savings:.1f}%")

                # Detailed Evaluation Table
                st.subheader("📋 Comprehensive Tier Evaluation")
                tier_rows = []
                for t in result.tiers:
                    max_label = f"{t.max_qty:,.0f}" if t.max_qty is not None else "Above"
                    tier_rows.append({
                        "Tier": t.tier_id,
                        "Quantity Range": f"{t.min_qty:,.0f} – {max_label}",
                        "Unit Price": f"${t.unit_price:.2f}",
                        "Holding Cost (H)": f"${t.holding_cost:.2f}",
                        "Unconstrained EOQ": f"{t.eoq_unconstrained:,.1f}",
                        "Candidate Lot Size": f"{t.candidate_qty:,.0f}",
                        "Feasible?": "Yes" if t.is_feasible else "No",
                        "Purchase Cost ($)": f"${t.annual_purchase_cost:,.2f}",
                        "Ordering Cost ($)": f"${t.annual_ordering_cost:,.2f}",
                        "Holding Cost ($)": f"${t.annual_holding_cost:,.2f}",
                        "Total Annual Cost ($)": f"${t.total_annual_cost:,.2f}",
                        "Optimal?": "⭐ BEST" if t.tier_id == result.optimal_tier_id else ""
                    })
                st.dataframe(pd.DataFrame(tier_rows), width="stretch")

                # Tier Cost Comparison Bar Chart
                st.subheader("📊 Total Annual Cost Comparison by Tier")
                df_bar = pd.DataFrame({
                    "Tier": [f"Tier {t.tier_id} (${t.unit_price:.2f})" for t in result.tiers],
                    "Total Annual Cost ($)": [t.total_annual_cost for t in result.tiers]
                }).set_index("Tier")
                st.bar_chart(df_bar)

                # Derivation & Verification
                tab1, tab2 = st.tabs(["✅ Verification Checks", "📋 Assumptions"])
                with tab1:
                    check_data = [
                        {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Details": c.message}
                        for c in result.checks
                    ]
                    st.table(pd.DataFrame(check_data))
                with tab2:
                    for a in result.assumptions:
                        st.markdown(f"- {a}")

        except Exception as e:
            st.error(f"Calculation Error: {str(e)}")


# =====================================================================
# Model 3: Safety Stock and Reorder Point
# =====================================================================

elif model == "Safety Stock and Reorder Point":
    st.header("🛡️ Safety Stock & Reorder Point (Continuous Review)")
    st.write(
        "Determine the Reorder Point ($ROP = d \\cdot L + SS$) and buffer safety stock across all "
        "**4 demand and lead-time uncertainty regimes**, with automatic time-unit harmonization."
    )

    col1, col2, col3 = st.columns([1.1, 1.1, 1.0])

    with col1:
        st.subheader("1. Demand Dynamics")
        demand_time_unit = st.selectbox("Demand Time Unit", ["days", "weeks", "months", "years"], index=0)
        d_unit_singular = demand_time_unit[:-1]
        mean_demand = st.number_input(
            f"Average Demand per {d_unit_singular} (d)",
            min_value=0.0,
            value=100.0,
            step=10.0,
            help=f"Expected mean demand per {d_unit_singular}."
        )
        std_demand = st.number_input(
            f"Demand Std Dev per {d_unit_singular} (σ_d)",
            min_value=0.0,
            value=20.0,
            step=1.0,
            help=f"Standard deviation of demand per {d_unit_singular}. Set to 0 if demand is constant."
        )

    with col2:
        st.subheader("2. Lead-Time Dynamics")
        lead_time_unit = st.selectbox(
            "Lead-Time Unit",
            ["days", "weeks", "months", "years"],
            index=0,
            help="Can differ from Demand Time Unit; lead time and its std dev will be converted automatically."
        )
        lead_time_mode = st.radio(
            "Lead-Time Behavior",
            ["Variable Lead Time (σ_L > 0)", "Constant Lead Time (σ_L = 0)"],
            horizontal=False,
            help="Select Constant if supplier delivery time is fixed (σ_L = 0), or Variable if delivery time fluctuates."
        )
        lead_time = st.number_input(
            f"Average Lead Time ({lead_time_unit}) (L)",
            min_value=0.0,
            value=4.0,
            step=0.5,
            help=f"Average replenishment lead time in {lead_time_unit}."
        )
        if lead_time_mode == "Variable Lead Time (σ_L > 0)":
            std_lead_time = st.number_input(
                f"Lead-Time Std Dev ({lead_time_unit}) (σ_L)",
                min_value=0.0,
                value=1.0,
                step=0.1,
                help=f"Standard deviation of replenishment lead time in {lead_time_unit}."
            )
        else:
            std_lead_time = 0.0
            st.caption("Lead-Time Std Dev (σ_L) is fixed at **0.0** for Constant Lead Time.")

    with col3:
        st.subheader("3. Service Level & Unit Settings")
        service_level = st.slider(
            "Cycle Service Level (CSL)",
            min_value=0.50,
            max_value=0.999,
            value=0.95,
            step=0.005,
            format="%.3f",
            help="Probability of zero stockouts during a replenishment cycle."
        )
        st.caption(f"Corresponding Standard Normal Z-Score: **Z = {normal_ppf(service_level):.4f}**")
        order_quantity = st.number_input(
            "Order Quantity Q (optional, for Fill Rate)",
            min_value=0.0,
            value=500.0,
            step=50.0,
            help="Batch size Q to evaluate Type 2 Service Level (Fill Rate)."
        )

        # Unit conversion assumptions (editable whenever demand & lead-time units differ)
        days_per_week = 7.0
        days_per_month = 30.0
        days_per_year = 365.0
        if demand_time_unit != lead_time_unit:
            week_regime = st.selectbox(
                "Operating Days per Week (for conversion)",
                ["7 days/week (Calendar Week)", "5 days/week (Business Week)"],
                index=0,
                help="Choose 5 days/week for business-day operations or 7 days/week for continuous calendar operations."
            )
            days_per_week = 5.0 if "5 days" in week_regime else 7.0
            if "months" in (demand_time_unit, lead_time_unit):
                days_per_month = st.number_input("Days per Month", min_value=1.0, max_value=31.0, value=30.0, step=1.0)
            if "years" in (demand_time_unit, lead_time_unit):
                days_per_year = st.number_input("Days per Year", min_value=1.0, max_value=366.0, value=365.0, step=5.0)

    # Dynamic Uncertainty Regime & Conversion Preview Banner
    conv_factor_prev = get_time_unit_conversion_factor(
        from_unit=lead_time_unit,
        to_unit=demand_time_unit,
        days_per_week=days_per_week,
        days_per_month=days_per_month,
        days_per_year=days_per_year,
    )
    lt_conv_prev = lead_time * conv_factor_prev
    slt_conv_prev = std_lead_time * conv_factor_prev

    if std_demand == 0.0 and slt_conv_prev == 0.0:
        regime_label = "Regime 1: Constant Demand & Constant Lead Time (Zero Safety Stock; ROP = d × L)"
    elif std_demand > 0.0 and slt_conv_prev == 0.0:
        regime_label = "Regime 2: Variable Demand & Constant Lead Time (σ_LT = σ_d × √L)"
    elif std_demand == 0.0 and slt_conv_prev > 0.0:
        regime_label = "Regime 3: Constant Demand & Variable Lead Time (σ_LT = d × σ_L)"
    else:
        regime_label = "Regime 4: Variable Demand & Variable Lead Time (σ_LT = √(L·σ_d² + d²·σ_L²))"

    st.info(f"**Detected Uncertainty Scenario:** {regime_label}")
    if demand_time_unit != lead_time_unit:
        st.info(
            f"🔄 **Time-Unit Alignment Preview (to `{demand_time_unit}`):** "
            f"L = {lead_time:g} {lead_time_unit} × {conv_factor_prev:.4g} = **{lt_conv_prev:.4g} {demand_time_unit}** | "
            f"σ_L = {std_lead_time:g} {lead_time_unit} × {conv_factor_prev:.4g} = **{slt_conv_prev:.4g} {demand_time_unit}**"
        )

    if st.button("Calculate Safety Stock & ROP", type="primary", width="stretch"):
        try:
            result = calculate_rop(
                mean_demand=mean_demand,
                lead_time=lead_time,
                service_level=service_level,
                std_demand=std_demand,
                std_lead_time=std_lead_time,
                time_unit=demand_time_unit,
                demand_time_unit=demand_time_unit,
                lead_time_unit=lead_time_unit,
                days_per_week=days_per_week,
                days_per_month=days_per_month,
                days_per_year=days_per_year,
                order_quantity=order_quantity if order_quantity > 0 else None,
            )

            st.markdown(
                f'<div class="rec-box">'
                f'<h4>🎯 Executive Recommendation</h4>'
                f'Set the <b>Reorder Point (ROP) to {result.reorder_point:,.2f} units (≈ {math.ceil(result.reorder_point):,} units rounded up)</b> '
                f'(incorporating <b>{result.safety_stock:,.2f} units of Safety Stock</b>, Z = <b>{result.z_score:.4f}</b>) '
                f'to achieve a <b>{result.service_level*100:.1f}% Cycle Service Level</b>. '
                f'Reorder immediately when inventory drops to this threshold.'
                f'</div>',
                unsafe_allow_html=True
            )

            # Key Metrics
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Reorder Point (ROP)", f"{result.reorder_point:,.2f} units", f"Ceil: {math.ceil(result.reorder_point):,} units")
            r2.metric("Safety Stock Buffer (SS)", f"{result.safety_stock:,.2f} units", f"Ceil: {math.ceil(result.safety_stock):,} units")
            r3.metric("Service-Level Z-Score", f"{result.z_score:.4f}", f"{result.service_level*100:.1f}% CSL")
            r4.metric("Lead-Time Demand Std Dev (σ_LT)", f"{result.lead_time_demand_std:,.2f} units")

            r5, r6, r7, r8 = st.columns(4)
            r5.metric("Expected Lead-Time Demand (μ_LTD)", f"{result.lead_time_demand_mean:,.2f} units", f"d × L ({result.time_unit})")
            r6.metric("Stockout Risk per Cycle", f"{result.stockout_risk:.1f}%")
            if result.fill_rate is not None:
                r7.metric("Item Fill Rate (Type 2 SL)", f"{result.fill_rate*100:.2f}%")
                r8.metric("Exp. Shortage per Cycle", f"{result.expected_shortage_per_cycle:,.2f} units")
            else:
                r7.metric("Uncertainty Regime", result.uncertainty_type)
                r8.metric("Safety Stock Coverage", f"{(result.safety_stock / (result.mean_demand_per_period or 1)):.2f} {result.time_unit}")

            # Original vs Converted Inputs Table
            st.subheader("🔄 Original Inputs vs. Converted Consistent Inputs")
            rop_c1, rop_c2 = st.columns(2)
            with rop_c1:
                st.markdown("**Original Inputs**")
                orig_rop_rows = [
                    {"Parameter": "Average Demand (d)", "Value": f"{mean_demand:,.2f} units / {d_unit_singular}"},
                    {"Parameter": "Demand Std Dev (σ_d)", "Value": f"{std_demand:,.2f} units / {d_unit_singular}"},
                    {"Parameter": "Average Lead Time (L)", "Value": f"{lead_time:g} {lead_time_unit}"},
                    {"Parameter": "Lead-Time Std Dev (σ_L)", "Value": f"{std_lead_time:g} {lead_time_unit}"},
                    {"Parameter": "Cycle Service Level (CSL)", "Value": f"{service_level*100:.2f}% (Z = {result.z_score:.4f})"},
                ]
                st.table(pd.DataFrame(orig_rop_rows))

            with rop_c2:
                st.markdown(f"**Converted Consistent Inputs (All in `{result.time_unit}`)**")
                lt_fac = result.converted_inputs.get("lead_time_conversion_factor", 1.0)
                conv_rop_rows = [
                    {"Parameter": f"Mean Demand (d)", "Converted Value": f"{result.mean_demand_per_period:,.2f} units / {result.time_unit[:-1]}"},
                    {"Parameter": f"Demand Std Dev (σ_d)", "Converted Value": f"{result.std_demand_per_period:,.2f} units / {result.time_unit[:-1]}"},
                    {"Parameter": f"Lead Time (L)", "Converted Value": f"{result.mean_lead_time:,.4g} {result.time_unit} (factor = {lt_fac:.4g})"},
                    {"Parameter": f"Lead-Time Std Dev (σ_L)", "Converted Value": f"{result.std_lead_time:,.4g} {result.time_unit} (factor = {lt_fac:.4g})"},
                    {"Parameter": "Service-Level Z-Score", "Converted Value": f"{result.z_score:.4f}"},
                ]
                st.table(pd.DataFrame(conv_rop_rows))

            # Normal Distribution Density Chart
            if result.lead_time_demand_std > 0:
                st.subheader("📊 Lead-Time Demand Distribution & Safety Stock Buffer")
                mu_ltd = result.lead_time_demand_mean
                sig_ltd = result.lead_time_demand_std
                x_vals = np.linspace(max(0, mu_ltd - 3.5 * sig_ltd), mu_ltd + 3.5 * sig_ltd, 100)
                pdf_vals = [normal_pdf((x - mu_ltd) / sig_ltd) / sig_ltd for x in x_vals]
                df_dist = pd.DataFrame({
                    "Lead Time Demand": x_vals,
                    "Probability Density": pdf_vals
                }).set_index("Lead Time Demand")
                st.line_chart(df_dist)
                st.caption(f"Mean Demand during Lead Time = {mu_ltd:,.2f} | Reorder Point = {result.reorder_point:,.2f} (Z = {result.z_score:.4f})")

            # Mathematical Details & Explicit Assumptions
            tab1, tab2, tab3 = st.tabs(["📐 Formula & Mathematical Derivation", "✅ Verification Audit", "📋 Model Assumptions"])
            with tab1:
                st.markdown(f"**Active Uncertainty Regime:** {result.uncertainty_type}")
                st.code(
                    f"Formula Applied: {result.formula_used}\n\n"
                    f"1. Expected Lead-Time Demand (in {result.time_unit}):\n"
                    f"   mu_LTD = d * L = {result.mean_demand_per_period:,.2f} * {result.mean_lead_time:,.4g} = {result.lead_time_demand_mean:,.2f} units\n\n"
                    f"2. Lead-Time Demand Uncertainty ({result.uncertainty_type}):\n"
                    f"   Demand Variance Term (L * sigma_d^2)    = {result.intermediate_calculations.get('demand_variance_component', 0.0):,.4f}\n"
                    f"   Lead-Time Variance Term (d^2 * sigma_L^2) = {result.intermediate_calculations.get('lead_time_variance_component', 0.0):,.4f}\n"
                    f"   sigma_LTD = {result.lead_time_demand_std:,.4f} units\n\n"
                    f"3. Safety Stock (SS):\n"
                    f"   Z for {result.service_level*100:.2f}% Cycle Service Level = {result.z_score:.4f}\n"
                    f"   SS = Z * sigma_LTD = {result.z_score:.4f} * {result.lead_time_demand_std:,.4f} = {result.safety_stock:,.2f} units\n\n"
                    f"4. Reorder Point (ROP):\n"
                    f"   ROP = mu_LTD + SS = {result.lead_time_demand_mean:,.2f} + {result.safety_stock:,.2f} = {result.reorder_point:,.2f} units",
                    language="text"
                )
            with tab2:
                check_data = [
                    {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Details": c.message}
                    for c in result.checks
                ]
                st.table(pd.DataFrame(check_data))
            with tab3:
                for a in result.assumptions:
                    st.markdown(f"- {a}")

            # Clearly surface key assumptions directly below so none are overlooked
            with st.expander("📋 Summary of All Model & Unit-Conversion Assumptions", expanded=True):
                for a in result.assumptions:
                    st.markdown(f"- {a}")

        except Exception as e:
            st.error(f"Calculation Error: {str(e)}")


# =====================================================================
# Model 4: Fixed-Period Review
# =====================================================================

elif model == "Fixed-Period Review":
    st.header("📅 Fixed-Period Review Policy (Order-Up-To Level / (R, S))")
    st.write(
        "For periodic inventory reviews where stock is counted every $R$ periods. "
        "The system protects across the **protection horizon ($R + L$)** and sets a target base-stock level ($S$). "
        "The recommended order quantity is $Q = \\max(0, S - IP)$."
    )

    col1, col2, col3 = st.columns([1.1, 1.1, 1.1])

    with col1:
        st.subheader("1. Review & Lead Time")
        time_unit = st.selectbox("Review Time Unit", ["weeks", "days", "months"], index=0)
        review_period = st.number_input(
            f"Review Period Interval (R, {time_unit})",
            min_value=0.1,
            value=2.0,
            step=0.5,
            help="Interval between scheduled periodic reviews (e.g. reviewed every 2 weeks)."
        )
        lead_time = st.number_input(
            f"Delivery Lead Time (L, {time_unit})",
            min_value=0.0,
            value=1.0,
            step=0.5,
            help="Supplier replenishment lead time."
        )

    with col2:
        st.subheader("2. Demand Dynamics")
        unit_sing = time_unit[:-1]
        mean_demand = st.number_input(
            f"Mean Demand per {unit_sing} (d)",
            min_value=0.0,
            value=100.0,
            step=10.0,
            help="Expected average demand per periodic time unit."
        )
        std_demand = st.number_input(
            f"Demand Std Dev per {unit_sing} (σ_d)",
            min_value=0.0,
            value=20.0,
            step=1.0,
            help="Standard deviation of demand per period."
        )
        ss_mode = st.radio("Safety Stock Calculation", ["From Service Level (CSL %)", "Direct Safety Stock Entry"])
        service_level = None
        direct_ss = None
        if ss_mode == "From Service Level (CSL %)":
            service_level = st.slider("Target Service Level (CSL)", 0.50, 0.999, 0.95, 0.005)
        else:
            direct_ss = st.number_input("Direct Safety Stock Units (SS)", min_value=0.0, value=40.0, step=5.0)

    with col3:
        st.subheader("3. Current Inventory Position (IP)")
        ip_mode = st.radio("Inventory Position Entry", ["Component Breakdown (OH + OO - BO)", "Direct Inventory Position (IP)"])
        on_hand = 0.0
        on_order = 0.0
        backorders = 0.0
        inventory_position = None

        if ip_mode == "Component Breakdown (OH + OO - BO)":
            on_hand = st.number_input("On-Hand Physical Stock (OH)", min_value=0.0, value=80.0, step=10.0)
            on_order = st.number_input("On-Order / Pipeline Stock (OO)", min_value=0.0, value=50.0, step=10.0)
            backorders = st.number_input("Backorders / Unfilled Demand (BO)", min_value=0.0, value=10.0, step=5.0)
        else:
            inventory_position = st.number_input("Net Inventory Position (IP)", min_value=-500.0, value=120.0, step=10.0)

    if st.button("Calculate Periodic Review Order", type="primary", width="stretch"):
        try:
            result = calculate_periodic_review(
                review_period=review_period,
                lead_time=lead_time,
                mean_demand_per_period=mean_demand,
                std_demand_per_period=std_demand,
                service_level=service_level,
                safety_stock=direct_ss,
                time_unit=time_unit,
                on_hand=on_hand,
                on_order=on_order,
                backorders=backorders,
                inventory_position=inventory_position
            )

            st.markdown(
                f'<div class="rec-box">'
                f'<h4>🎯 Executive Recommendation</h4>'
                f'Set Target Order-Up-To Level (S) to <b>{result.target_inventory_level:,.1f} units</b>. '
                f'<b>Order {result.recommended_order_quantity:,.0f} units today</b> '
                f'(Current IP = {result.inventory_position:,.0f} units).'
                f'</div>',
                unsafe_allow_html=True
            )

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Order-Up-To Target (S)", f"{result.target_inventory_level:,.1f} units", "Base-stock level")
            p2.metric("Recommended Order (Q)", f"{result.recommended_order_quantity:,.0f} units", f"max(0, S - IP)")
            p3.metric("Current Inventory Position", f"{result.inventory_position:,.1f} units", "OH + OO - BO")
            p4.metric("Safety Stock Buffer", f"{result.safety_stock:,.1f} units")

            p5, p6, p7, p8 = st.columns(4)
            p5.metric("Protection Horizon", f"{result.protection_interval:.1f} {time_unit}", f"R ({review_period}) + L ({lead_time})")
            p6.metric("Protection Demand Mean", f"{result.protection_demand_mean:,.1f} units")
            p7.metric("Protection Demand Std Dev", f"{result.protection_demand_std:,.2f} units")
            p8.metric("Periodic SS Multiplier", f"{result.periodic_ss_multiplier:.2f}x", f"vs Continuous Review SS ({result.continuous_ss_equivalent:,.1f})")

            # Inventory Breakdown Chart
            st.subheader("📊 Inventory Position vs. Target Level S")
            df_ip = pd.DataFrame({
                "Component": ["On-Hand", "On-Order", "Backorders", "Net IP", "Order Quantity (Q)", "Target Level (S)"],
                "Units": [result.on_hand, result.on_order, -result.backorders, result.inventory_position, result.recommended_order_quantity, result.target_inventory_level]
            }).set_index("Component")
            st.bar_chart(df_ip)

            # Technical Details
            tab1, tab2, tab3 = st.tabs(["📐 Mathematical Derivation", "✅ Verification Audit", "📋 Model Assumptions"])
            with tab1:
                st.code(
                    f"Periodic Review (R, S) Formulation:\n"
                    f"  Protection Interval = Review Period ({result.review_period}) + Lead Time ({result.lead_time}) = {result.protection_interval:.1f} {result.time_unit}\n"
                    f"  Expected Demand during Protection Interval = d * (R + L) = {result.mean_demand_per_period:,.1f} * {result.protection_interval:.1f} = {result.protection_demand_mean:,.1f} units\n"
                    f"  Protection Std Dev = sigma_d * sqrt(R + L) = {result.std_demand_per_period:,.2f} * sqrt({result.protection_interval:.1f}) = {result.protection_demand_std:,.2f} units\n"
                    f"  Safety Stock = Z * sigma_prot = {result.safety_stock:,.2f} units\n"
                    f"  Target Base-Stock Level S = mu_prot + SS = {result.protection_demand_mean:,.1f} + {result.safety_stock:,.2f} = {result.target_inventory_level:,.2f} units\n"
                    f"  Current Inventory Position IP = OH + OO - BO = {result.inventory_position:,.1f} units\n"
                    f"  Order Quantity Q = max(0, S - IP) = max(0, {result.target_inventory_level:,.1f} - {result.inventory_position:,.1f}) = {result.recommended_order_quantity:,.2f} units",
                    language="text"
                )
            with tab2:
                check_data = [
                    {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Details": c.message}
                    for c in result.checks
                ]
                st.table(pd.DataFrame(check_data))
            with tab3:
                for a in result.assumptions:
                    st.markdown(f"- {a}")

        except Exception as e:
            st.error(f"Calculation Error: {str(e)}")


# =====================================================================
# Model 5: Newsvendor Model
# =====================================================================

elif model == "Newsvendor Model":
    st.header("📰 Newsvendor Model (Single-Period Inventory Decision)")
    st.write(
        "Optimize single-period commitments for perishable, seasonal, or fashion items. "
        "Balances the cost of underage ($C_u$, lost margin) against the cost of overage ($C_o$, disposal loss) "
        "via the **Critical Fractile (CR)**: $P(D \\le Q^*) = \\frac{C_u}{C_u + C_o}$."
    )

    col1, col2 = st.columns([1.1, 1.1])

    with col1:
        st.subheader("1. Cost Economics")
        nv_cost_mode = st.radio(
            "Cost Input Method",
            ["Retail & Procurement Economics (P, C, V, g)", "Direct Marginal Costs (Cu, Co)"]
        )

        selling_price = None
        purchase_cost = None
        salvage_value = 0.0
        shortage_penalty = 0.0
        cost_of_underage = None
        cost_of_overage = None

        if nv_cost_mode == "Retail & Procurement Economics (P, C, V, g)":
            selling_price = st.number_input("Selling / Retail Price (P, $)", min_value=0.01, value=150.0, step=10.0)
            purchase_cost = st.number_input("Procurement / Purchase Cost (C, $)", min_value=0.01, value=60.0, step=5.0)
            salvage_value = st.number_input("Salvage / Clearance Value (V, $)", min_value=0.0, value=20.0, step=5.0)
            shortage_penalty = st.number_input("Shortage / Goodwill Penalty (g, $)", min_value=0.0, value=0.0, step=5.0)
        else:
            cost_of_underage = st.number_input("Cost of Underage (Cu, $)", min_value=0.01, value=90.0, step=5.0, help="Unit profit margin lost per unmet demand.")
            cost_of_overage = st.number_input("Cost of Overage (Co, $)", min_value=0.01, value=40.0, step=5.0, help="Loss incurred on each leftover unsold unit.")

    with col2:
        st.subheader("2. Demand Distribution")
        dist_choice = st.selectbox("Distribution Model", ["Normal Distribution", "Uniform Distribution"], index=0)

        mean_demand = None
        std_demand = None
        uniform_a = None
        uniform_b = None
        dist_key = "normal"

        if dist_choice == "Normal Distribution":
            dist_key = "normal"
            mean_demand = st.number_input("Expected Mean Demand (μ)", min_value=1.0, value=500.0, step=25.0)
            std_demand = st.number_input("Demand Standard Deviation (σ)", min_value=0.1, value=100.0, step=10.0)
        else:
            dist_key = "uniform"
            uniform_a = st.number_input("Minimum Demand (a)", min_value=0.0, value=200.0, step=25.0)
            uniform_b = st.number_input("Maximum Demand (b)", min_value=1.0, value=800.0, step=25.0)

    if st.button("Calculate Newsvendor Order Quantity", type="primary", width="stretch"):
        try:
            result = calculate_newsvendor(
                selling_price=selling_price,
                purchase_cost=purchase_cost,
                salvage_value=salvage_value,
                shortage_penalty=shortage_penalty,
                cost_of_underage=cost_of_underage,
                cost_of_overage=cost_of_overage,
                mean_demand=mean_demand,
                std_demand=std_demand,
                demand_distribution=dist_key,
                uniform_a=uniform_a,
                uniform_b=uniform_b
            )

            st.markdown(
                f'<div class="rec-box">'
                f'<h4>🎯 Executive Recommendation</h4>'
                f'<b>Order {result.optimal_order_quantity:,.0f} units</b> '
                f'(Critical Fractile: <b>{result.critical_fractile*100:.1f}%</b>). '
                f'Generates an expected single-period profit of <b>${result.expected_profit:,.2f}</b>.'
                f'</div>',
                unsafe_allow_html=True
            )

            n1, n2, n3, n4 = st.columns(4)
            n1.metric("Optimal Order Quantity (Q*)", f"{result.optimal_order_quantity:,.0f} units", f"{result.optimal_order_quantity:,.1f}")
            n2.metric("Critical Fractile (CR)", f"{result.critical_fractile*100:.2f}%", "Target in-stock rate")
            n3.metric("Cost of Underage (Cu)", f"${result.cost_of_underage:.2f}", "Lost margin")
            n4.metric("Cost of Overage (Co)", f"${result.cost_of_overage:.2f}", "Disposal loss")

            n5, n6, n7, n8 = st.columns(4)
            n5.metric("Expected Total Profit", f"${result.expected_profit:,.2f}")
            n6.metric("Expected Units Sold", f"{result.expected_sales:,.1f} units")
            n7.metric("Expected Leftover Units", f"{result.expected_leftover:,.1f} units")
            n8.metric("Expected EVPI", f"${result.evpi:,.2f}", "Value of perfect info")

            # Distribution Curve
            if dist_key == "normal" and result.std_demand is not None:
                st.subheader("📊 Demand Distribution & Critical Fractile Cutoff")
                mu = result.mean_demand
                sig = result.std_demand
                q_opt = result.optimal_order_quantity
                x_vals = np.linspace(max(0, mu - 3.5 * sig), mu + 3.5 * sig, 100)
                pdf_vals = [normal_pdf((x - mu) / sig) / sig for x in x_vals]
                cdf_vals = [normal_cdf((x - mu) / sig) for x in x_vals]
                df_nv = pd.DataFrame({
                    "Demand": x_vals,
                    "Demand PDF": pdf_vals,
                    "Cumulative CDF": cdf_vals
                }).set_index("Demand")
                st.line_chart(df_nv)
                st.caption(f"Mean Demand = {mu:,.0f} | Q* = {q_opt:,.0f} (CDF = {result.critical_fractile*100:.1f}%)")

            # Technical Details
            tab1, tab2, tab3 = st.tabs(["📐 Mathematical Derivation", "✅ Verification Audit", "📋 Model Assumptions"])
            with tab1:
                st.code(
                    f"Newsvendor Formulation:\n"
                    f"  Cost of Underage (Cu) = ${result.cost_of_underage:.2f}\n"
                    f"  Cost of Overage  (Co) = ${result.cost_of_overage:.2f}\n"
                    f"  Critical Ratio   (CR) = Cu / (Cu + Co) = ${result.cost_of_underage:.2f} / (${result.cost_of_underage:.2f} + ${result.cost_of_overage:.2f}) = {result.critical_fractile:.4f}\n"
                    f"  Z-Score (Norm Inv)    = {result.z_score:.4f} (if normal distribution)\n"
                    f"  Optimal Quantity (Q*) = Mean + Z * StdDev = {result.optimal_order_quantity:,.2f} units\n\n"
                    f"Expected Profit Performance:\n"
                    f"  Expected Revenue     = ${result.expected_revenue:,.2f}\n"
                    f"  Expected Cost        = ${result.expected_purchase_cost:,.2f}\n"
                    f"  Expected Net Profit  = ${result.expected_profit:,.2f}\n"
                    f"  Profit w/ Perfect Info = ${result.profit_under_perfect_information:,.2f}\n"
                    f"  EVPI                 = ${result.evpi:,.2f}",
                    language="text"
                )
            with tab2:
                check_data = [
                    {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Details": c.message}
                    for c in result.checks
                ]
                st.table(pd.DataFrame(check_data))
            with tab3:
                for a in result.assumptions:
                    st.markdown(f"- {a}")

        except Exception as e:
            st.error(f"Calculation Error: {str(e)}")


# =====================================================================
# Model 6: Multicriteria Inventory Classification (ABCD & Weighted ABC)
# =====================================================================

elif model == "Multicriteria Inventory Classification":
    st.header("🏷️ Multicriteria Inventory Classification")
    st.write(
        "Perform multicriteria inventory classification using either the **Sales & Hits ABCD Classification "
        "(Provisional 50/50 Composite Score)** on your uploaded sidebar CSV or the **Weighted Min-Max ABC "
        "(6-Column SKU Model)** across operational and financial criteria."
    )

    has_active_sales_hits = (
        st.session_state.get("sales_hits_classified_df") is not None
        and len(st.session_state.get("sales_hits_classified_df")) > 0
    )
    active_schema = st.session_state.get("active_uploaded_schema")
    default_mcic_mode_idx = (
        0
        if (active_schema == "sales_hits_abcd" or (has_active_sales_hits and active_schema != "multicriteria_abc"))
        else 1
    )

    mcic_mode = st.radio(
        "Select Multicriteria Classification Method:",
        [
            "Sales & Hits ABCD Classification (Provisional 50/50)",
            "Weighted Min-Max ABC (6-Column SKU Model)",
        ],
        index=default_mcic_mode_idx,
        horizontal=True,
        help="Upload any supported CSV once in the sidebar Data Upload panel; datasets are shared automatically across modules via session state.",
    )

    st.divider()

    if mcic_mode == "Sales & Hits ABCD Classification (Provisional 50/50)":
        st.subheader("📦 Sales ($) & Hits Multicriteria ABCD Classification (Provisional Methodology)")
        st.info(
            "⚠️ **Provisional Methodology Notice:** This module currently applies the provisional "
            "**50% Sales ($) Share + 50% Hits Share** composite score with cumulative Pareto cutoffs at "
            "**70% (Class A) / 90% (Class B) / 98% (Class C) / >98% (Class D)** (boundary-crossing items remain in the higher tier). "
            "Weights and classification rules are marked provisional pending the final BAN 517 lecture specification."
        )

        df_sh_raw = st.session_state.get("sales_hits_uploaded_df")
        df_sh_classified = st.session_state.get("sales_hits_classified_df")
        sh_sales_col = st.session_state.get("sales_hits_sales_col", "Sales ($)")
        sh_filename = st.session_state.get("sales_hits_filename", "uploaded_inventory.csv")

        if df_sh_raw is None or df_sh_classified is None or len(df_sh_classified) == 0:
            st.warning(
                "📂 **No Sales & Hits inventory CSV loaded yet.** "
                "Please upload a CSV file containing `Item Number`, `Item Name`, `UoM`, `Sales ($)`, and `Hits` "
                "using the **Data Upload** control in the left sidebar. Once uploaded, your dataset is automatically "
                "classified and shared with this module and the AI Natural Language Decision Agent."
            )
        else:
            st.success(
                f"📂 Using sidebar-uploaded dataset **`{sh_filename}`** (**{len(df_sh_classified):,} items**) "
                "from shared session state (automatically synchronized with the AI Decision Agent)."
            )

            sh_res: SalesHitsABCDResult = calculate_sales_hits_abcd(
                df_sh_raw,
                sales_col=sh_sales_col,
                hits_col="Hits",
                w_sales=0.50,
                w_hits=0.50,
                cutoffs=(0.70, 0.90, 0.98),
            )
            df_sh_classified = sh_res.classified_df
            st.session_state["sales_hits_classified_df"] = df_sh_classified

            # Executive Recommendation Banner
            cs_a = sh_res.class_summary["A"]
            cs_b = sh_res.class_summary["B"]
            cs_c = sh_res.class_summary["C"]
            cs_d = sh_res.class_summary["D"]
            st.markdown(
                f'<div class="rec-box">'
                f'<h4>🎯 Executive Summary (Provisional 50/50 Sales & Hits ABCD)</h4>'
                f'Classified <b>{sh_res.total_items:,} items</b> totaling <b>${sh_res.total_sales:,.2f}</b> in annual sales '
                f'and <b>{sh_res.total_hits:,.0f}</b> pick hits: '
                f'<b>Class A ({cs_a["count"]} items, {cs_a["pct_sales"]:.2f}% of sales, {cs_a["pct_hits"]:.2f}% of hits)</b>, '
                f'<b>Class B ({cs_b["count"]} items, {cs_b["pct_sales"]:.2f}% sales)</b>, '
                f'<b>Class C ({cs_c["count"]} items, {cs_c["pct_sales"]:.2f}% sales)</b>, and '
                f'<b>Class D ({cs_d["count"]} items, {cs_d["pct_sales"]:.2f}% sales)</b>.'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Spacious Two-Row KPI Card Layout (zero truncation)
            sh_row1 = st.columns(3)
            row1_cards = [
                ("Total Items Classified", f"{sh_res.total_items:,} Items", "100.0% of uploaded CSV evaluated"),
                ("Total Portfolio Sales", f"${sh_res.total_sales:,.2f}", "Exact sum of Sales ($) across all items"),
                ("Total Pick Hits", f"{sh_res.total_hits:,.0f}", "Exact sum of warehouse pick Hits"),
            ]
            for col_obj, (lbl, val, sub) in zip(sh_row1, row1_cards):
                col_obj.markdown(
                    f'<div class="metric-card">'
                    f'<div class="kpi-label">{lbl}</div>'
                    f'<div class="kpi-value">{val}</div>'
                    f'<div class="kpi-sub">{sub}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            sh_row2 = st.columns(4)
            for col_obj, cls_k in zip(sh_row2, ("A", "B", "C", "D")):
                c_info = sh_res.class_summary[cls_k]
                col_obj.markdown(
                    f'<div class="metric-card">'
                    f'<div class="kpi-label">Class {cls_k} Items</div>'
                    f'<div class="kpi-value">{c_info["count"]} ({c_info["pct_items"]:.1f}%)</div>'
                    f'<div class="kpi-sub">${c_info["total_sales"]:,.2f} ({c_info["pct_sales"]:.2f}% Sales)</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Multi-Tab Detailed Analysis
            m6_t_sum, m6_t_top, m6_t_tbl, m6_t_mat, m6_t_form, m6_t_aud = st.tabs([
                "📊 ABCD Summary & Charts",
                "🏆 Top 5 by Class",
                "📋 Full Intermediate Calculations & Ranks",
                "🎯 2D Matrix (Sales × Hits)",
                "📐 Provisional Formulas",
                "✅ Verification Audit",
            ])

            with m6_t_sum:
                st.markdown("##### Final Multicriteria ABCD Portfolio Summary")
                st.dataframe(sh_res.summary_df, width="stretch")

                sub_s1, sub_s2 = st.columns(2)
                with sub_s1:
                    st.markdown("##### Individual Sales ($) ABCD Summary")
                    st.dataframe(
                        sh_res.sales_summary_df[["Class", "Item Count", "% of Items", "Total Sales ($)", "% of Sales"]],
                        width="stretch",
                    )
                with sub_s2:
                    st.markdown("##### Individual Hits ABCD Summary")
                    st.dataframe(
                        sh_res.hits_summary_df[["Class", "Item Count", "% of Items", "Total Hits", "% of Hits"]],
                        width="stretch",
                    )

                abcd_chart_df = pd.DataFrame({
                    "Class": ["A", "B", "C", "D"],
                    "Item Count": [sh_res.class_summary[c]["count"] for c in ("A", "B", "C", "D")],
                    "Total Sales ($)": [sh_res.class_summary[c]["total_sales"] for c in ("A", "B", "C", "D")],
                })
                abcd_palette = alt.Scale(domain=["A", "B", "C", "D"], range=["#1D4ED8", "#0F766E", "#D97706", "#64748B"])
                ch_m1, ch_m2 = st.columns(2)
                with ch_m1:
                    st.markdown("**Item Count by Multicriteria Class**")
                    c_cnt_chart = (
                        alt.Chart(abcd_chart_df)
                        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                        .encode(
                            x=alt.X("Class:N", sort=["A", "B", "C", "D"], axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("Item Count:Q", title="Number of Items"),
                            color=alt.Color("Class:N", scale=abcd_palette, legend=None),
                            tooltip=["Class", "Item Count"],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(c_cnt_chart, width="stretch")
                with ch_m2:
                    st.markdown("**Total Sales ($) by Multicriteria Class**")
                    c_sales_chart = (
                        alt.Chart(abcd_chart_df)
                        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                        .encode(
                            x=alt.X("Class:N", sort=["A", "B", "C", "D"], axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("Total Sales ($):Q", title="Total Sales ($)", axis=alt.Axis(format="$,.0f")),
                            color=alt.Color("Class:N", scale=abcd_palette, legend=None),
                            tooltip=["Class", alt.Tooltip("Total Sales ($):Q", format="$,.2f")],
                        )
                        .properties(height=300)
                    )
                    st.altair_chart(c_sales_chart, width="stretch")

            with m6_t_top:
                tc1, tc2 = st.columns(2)
                with tc1:
                    st.markdown("##### 🥇 Class A — Top 5 Items by Sales")
                    st.dataframe(sh_res.top_5_by_class["A"], width="stretch")
                    st.markdown("##### 🥉 Class C — Top 5 Items by Sales")
                    st.dataframe(sh_res.top_5_by_class["C"], width="stretch")
                with tc2:
                    st.markdown("##### 🥈 Class B — Top 5 Items by Sales")
                    st.dataframe(sh_res.top_5_by_class["B"], width="stretch")
                    st.markdown("##### 📦 Class D — Top 5 Items by Sales")
                    st.dataframe(sh_res.top_5_by_class["D"], width="stretch")

            with m6_t_tbl:
                st.markdown("##### Complete Classified Inventory Table (All Intermediate Calculations & Rankings)")
                m6_f1, m6_f2 = st.columns([1.2, 1.0])
                with m6_f1:
                    m6_cls_filter = st.radio(
                        "Filter by Multicriteria Class:",
                        ["All", "A", "B", "C", "D"],
                        horizontal=True,
                        key="m6_sh_cls_filter",
                    )
                with m6_f2:
                    m6_sort_opt = st.selectbox(
                        "Sort Items By:",
                        [
                            "Composite Rank Ascending",
                            "Sales ($) Descending",
                            "Hits Descending",
                            "Original Order",
                        ],
                        index=0,
                        key="m6_sh_sort_opt",
                    )
                df_m6_view = (
                    df_sh_classified
                    if m6_cls_filter == "All"
                    else df_sh_classified[df_sh_classified["Multicriteria Class"] == m6_cls_filter]
                )
                if m6_sort_opt == "Composite Rank Ascending":
                    df_m6_view = df_m6_view.sort_values(by="Composite Rank", ascending=True, kind="mergesort")
                elif m6_sort_opt == "Sales ($) Descending":
                    df_m6_view = df_m6_view.sort_values(by="_Sales_Numeric", ascending=False, kind="mergesort")
                elif m6_sort_opt == "Hits Descending":
                    df_m6_view = df_m6_view.sort_values(by="_Hits_Numeric", ascending=False, kind="mergesort")

                st.dataframe(build_sales_hits_display_df(df_m6_view, sales_col=sh_sales_col), width="stretch")
                st.download_button(
                    label="📥 Download Full Sales & Hits ABCD Results (CSV)",
                    data=build_sales_hits_export_df(df_sh_classified, sales_col=sh_sales_col).to_csv(index=False).encode("utf-8"),
                    file_name="sales_hits_abcd_classification_results.csv",
                    mime="text/csv",
                    width="stretch",
                )

            with m6_t_mat:
                st.markdown("##### 2D Cross-Classification Matrix (`Sales Class` × `Hits Class`)")
                m6_matrix = pd.crosstab(
                    df_sh_classified["Sales Class"],
                    df_sh_classified["Hits Class"],
                    margins=True,
                    margins_name="Total",
                )
                st.dataframe(m6_matrix, width="stretch")

            with m6_t_form:
                st.markdown("##### Provisional Mathematical Formulation (Sales & Hits ABCD)")
                st.latex(r"\text{Sales Share}_i = \frac{\text{Sales}_i}{\sum_{k=1}^{n} \text{Sales}_k}, \qquad \text{Hits Share}_i = \frac{\text{Hits}_i}{\sum_{k=1}^{n} \text{Hits}_k}")
                st.latex(r"\text{Composite Score}_i = 0.50 \times \text{Sales Share}_i + 0.50 \times \text{Hits Share}_i")
                st.markdown(
                    "- **Ranking Procedure:** Sort items descending by `Sales ($)` for `Sales Rank`, descending by `Hits` for `Hits Rank`, "
                    "and descending by `Composite Score` for `Composite Rank`.\n"
                    "- **Cumulative Cutoffs (Provisional):** Class **A** ≤ `70%` | Class **B** `70%–90%` | Class **C** `90%–98%` | Class **D** `> 98%` "
                    "(boundary-crossing items stay in the higher tier: `prev_cum < cutoff or cum <= cutoff`).\n"
                    "- **Methodology Status:** Provisional until final BAN 517 lecture criteria weights/matrix rules are provided."
                )

            with m6_t_aud:
                sh_audit_rows = [
                    {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Severity": c.severity, "Details": c.message}
                    for c in sh_res.checks
                ]
                st.table(pd.DataFrame(sh_audit_rows))
                for a_txt in sh_res.assumptions:
                    st.markdown(f"- {a_txt}")

    else:
        st.subheader("⚖️ Weighted Min-Max ABC Classification (6-Column SKU Model)")
        st.write(
            "Classify SKUs into **A, B, and C** control tiers across multiple operational and financial criteria "
            "(**Annual Dollar Usage**, **Lead Time**, **Item Criticality**, **Demand Variability**, and optional volume/cost metrics) "
            "using **Min-Max Normalization** and **Weighted Additive Scoring**."
        )

        # 1. Shared Sidebar Data Input & Downloadable Sample CSV Template (NO duplicate file_uploader)
        st.subheader("1. Inventory Data Input & Sample CSV Template")
        sample_records = get_sample_multicriteria_data()
        sample_df = pd.DataFrame(sample_records)
        sample_csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

        up_col1, up_col2 = st.columns([1.5, 1.0])
        with up_col1:
            st.info(
                "📂 **Single CSV Uploader:** Upload a 6-column Multicriteria ABC CSV "
                "(`SKU`, `Annual Demand`, `Unit Cost`, `Lead Time`, `Item Criticality`, `Demand Variability`) "
                "using the **Data Upload** control in the left sidebar. Uploaded files are automatically shared "
                "across modules via `st.session_state`."
            )
        with up_col2:
            st.markdown("**Need a template?** Download the pre-formatted sample CSV:")
            st.download_button(
                label="📥 Download Sample CSV Template",
                data=sample_csv_bytes,
                file_name="sample_multicriteria_inventory.csv",
                mime="text/csv",
                width="stretch",
            )

        if "mcic_uploaded_df" in st.session_state and st.session_state["mcic_uploaded_df"] is not None:
            df_mcic_input = st.session_state["mcic_uploaded_df"].copy()
            active_fname = st.session_state.get("mcic_uploaded_filename", "uploaded_inventory.csv")
            info_c1, info_c2 = st.columns([3.0, 1.0])
            with info_c1:
                st.success(
                    f"📂 Using preserved uploaded dataset **`{active_fname}`** (**{len(df_mcic_input)}** SKUs). "
                    "Shared automatically with the AI Natural Language Decision Agent."
                )
            with info_c2:
                if st.button("Reset to Sample Data", width="stretch"):
                    st.session_state.pop("mcic_uploaded_df", None)
                    st.session_state.pop("mcic_uploaded_filename", None)
                    st.rerun()
        else:
            st.info("No 6-column SKU CSV uploaded yet — displaying the built-in **12-SKU sample dataset** below (edit directly or upload your own CSV in the left sidebar).")
            df_mcic_input = sample_df.copy()

        st.markdown("**Preview / Edit Input SKU Table** (supports adding, editing, or removing rows):")
        edited_mcic_df = st.data_editor(df_mcic_input, num_rows="dynamic", width="stretch", key="mcic_data_editor")

        st.divider()

        # 2. Criteria Selection, Weights (Must Total 100%), and Benefit/Cost Direction
        st.subheader("2. Criteria Selection, Weights (Total = 100%) & Optimization Direction")
        all_criteria_keys = list(MCIC_CRITERIA_METADATA.keys())
        label_to_key = {MCIC_CRITERIA_METADATA[k]["label"]: k for k in all_criteria_keys}
        key_to_label = {k: MCIC_CRITERIA_METADATA[k]["label"] for k in all_criteria_keys}

        default_labels = [
            key_to_label["annual_dollar_usage"],
            key_to_label["lead_time"],
            key_to_label["item_criticality"],
            key_to_label["demand_variability"],
        ]
        selected_labels = st.multiselect(
            "Select Classification Criteria",
            options=[key_to_label[k] for k in all_criteria_keys],
            default=default_labels,
            help="Annual Dollar Usage (= Annual Demand × Unit Cost) is computed automatically from your SKU inputs."
        )
        selected_keys = [label_to_key[lbl] for lbl in selected_labels]

        default_weight_map = {
            "annual_dollar_usage": 40.0,
            "lead_time": 20.0,
            "item_criticality": 25.0,
            "demand_variability": 15.0,
            "annual_demand": 0.0,
            "unit_cost": 0.0,
        }

        weights_input: dict = {}
        directions_input: dict = {}

        if not selected_keys:
            st.warning("Please select at least one classification criterion.")
        else:
            w_cols = st.columns(min(len(selected_keys), 3))
            for idx, c_key in enumerate(selected_keys):
                with w_cols[idx % len(w_cols)]:
                    st.markdown(f"**{key_to_label[c_key]}**")
                    st.caption(MCIC_CRITERIA_METADATA[c_key]["description"])
                    w_val = st.number_input(
                        f"Weight (%) — {key_to_label[c_key]}",
                        min_value=0.0,
                        max_value=100.0,
                        value=default_weight_map.get(c_key, 0.0),
                        step=5.0,
                        key=f"mcic_weight_{c_key}"
                    )
                    dir_choice = st.selectbox(
                        f"Direction — {key_to_label[c_key]}",
                        ["Benefit (Higher = Higher Score)", "Cost (Lower = Higher Score)"],
                        index=0 if MCIC_CRITERIA_METADATA[c_key]["default_direction"] == "benefit" else 1,
                        key=f"mcic_dir_{c_key}"
                    )
                    weights_input[c_key] = w_val
                    directions_input[c_key] = "benefit" if dir_choice.startswith("Benefit") else "cost"

            total_weight_pct = sum(weights_input.values())
            if abs(total_weight_pct - 100.0) <= 0.01:
                st.success(f"✅ **Weight Validation Passed:** Selected criteria weights sum to **{total_weight_pct:.2f}%** (100.00% required).")
            else:
                diff = 100.0 - total_weight_pct
                action_hint = f"add {diff:.2f}%" if diff > 0 else f"reduce by {abs(diff):.2f}%"
                st.error(f"⚠️ **Weight Validation Error:** Weights currently sum to **{total_weight_pct:.2f}%**. Please {action_hint} so weights total exactly **100.00%**.")

        st.divider()

        # 3. Adjustable ABC Classification Thresholds
        st.subheader("3. Adjustable ABC Classification Thresholds")
        thr_col1, thr_col2, thr_col3 = st.columns([1.2, 1.0, 1.0])
        with thr_col1:
            threshold_mode_label = st.selectbox(
                "ABC Classification Threshold Method",
                [
                    "Weighted Score Cutoffs (Direct Score)",
                    "Cumulative Weighted Score %",
                    "Top-SKU Rank Percentiles",
                ],
                index=0,
                help="Choose how ranked weighted inventory scores are segmented into Class A, Class B, and Class C."
            )
        if threshold_mode_label == "Weighted Score Cutoffs (Direct Score)":
            threshold_method_key = "score"
            with thr_col2:
                thr_a = st.slider("Class A Minimum Score (Score ≥ A)", min_value=0.10, max_value=0.95, value=0.70, step=0.05)
            with thr_col3:
                thr_b = st.slider("Class B Minimum Score (B ≤ Score < A)", min_value=0.05, max_value=0.90, value=0.40, step=0.05)
            st.caption(f"Rule: **Class A** if Weighted Score ≥ `{thr_a:.2f}` | **Class B** if `{thr_b:.2f}` ≤ Score < `{thr_a:.2f}` | **Class C** if Score < `{thr_b:.2f}`.")
        elif threshold_mode_label == "Cumulative Weighted Score %":
            threshold_method_key = "cumulative_score_pct"
            with thr_col2:
                thr_a = st.slider("Class A Cutoff (Cumulative Score % ≤ A)", min_value=10.0, max_value=90.0, value=70.0, step=5.0)
            with thr_col3:
                thr_b = st.slider("Class B Cutoff (Cumulative Score % ≤ B)", min_value=20.0, max_value=99.0, value=90.0, step=5.0)
            st.caption(f"Rule: **Class A** ≤ `{thr_a:.0f}%` cumulative score | **Class B** `{thr_a:.0f}%–{thr_b:.0f}%` | **Class C** > `{thr_b:.0f}%`.")
        else:
            threshold_method_key = "top_sku_pct"
            with thr_col2:
                thr_a = st.slider("Class A Top SKU Percentile (%)", min_value=5.0, max_value=80.0, value=20.0, step=5.0)
            with thr_col3:
                thr_b = st.slider("Class B Cumulative SKU Percentile (%)", min_value=15.0, max_value=95.0, value=50.0, step=5.0)
            st.caption(f"Rule: Top `{thr_a:.0f}%` ranked SKUs → **Class A** | Next `{max(0.0, thr_b - thr_a):.0f}%` (up to `{thr_b:.0f}%`) → **Class B** | Remaining → **Class C**.")

        if st.button("Run Multicriteria ABC Classification", type="primary", width="stretch"):
            try:
                if not selected_keys:
                    st.error("Please select at least one criterion.")
                elif abs(sum(weights_input.values()) - 100.0) > 0.01:
                    st.error(f"Criteria weights must sum to 100% before calculation (currently {sum(weights_input.values()):.2f}%).")
                else:
                    # Convert edited dataframe to list of dicts (drop completely empty rows)
                    clean_input_df = edited_mcic_df.dropna(how="all").copy()
                    # Preserve active dataset in session state so switching to AI Decision Agent uses latest data
                    if "mcic_uploaded_df" in st.session_state:
                        st.session_state["mcic_uploaded_df"] = clean_input_df.copy()
                    records = clean_input_df.to_dict(orient="records")

                    mcic_res: MulticriteriaABCResult = calculate_multicriteria_abc(
                        items=records,
                        weights=weights_input,
                        criteria_directions=directions_input,
                        threshold_method=threshold_method_key,
                        class_a_threshold=thr_a,
                        class_b_threshold=thr_b,
                    )

                    # Executive Recommendation Banner
                    cnt_a = mcic_res.class_summary["A"]["count"]
                    cnt_b = mcic_res.class_summary["B"]["count"]
                    cnt_c = mcic_res.class_summary["C"]["count"]
                    pct_adu_a = mcic_res.class_summary["A"]["pct_dollar_usage"]
                    top_itm = mcic_res.items[0]

                    st.markdown(
                        f'<div class="rec-box">'
                        f'<h4>🎯 Executive Recommendation</h4>'
                        f'Classified <b>{mcic_res.total_items} SKUs</b> into <b>Class A ({cnt_a} SKUs, {pct_adu_a:.1f}% of Annual Dollar Usage)</b>, '
                        f'<b>Class B ({cnt_b} SKUs, {mcic_res.class_summary["B"]["pct_dollar_usage"]:.1f}% ADU)</b>, and '
                        f'<b>Class C ({cnt_c} SKUs, {mcic_res.class_summary["C"]["pct_dollar_usage"]:.1f}% ADU)</b>. '
                        f'Highest-priority item is <b>{top_itm.sku}</b> (Weighted Score = <b>{top_itm.weighted_score:.4f}</b>, Annual Dollar Usage = <b>${top_itm.annual_dollar_usage:,.2f}</b>). '
                        f'Prioritize continuous review (s, Q), weekly cycle counting, and high service buffers (95%–99%) for Class A items.'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    # Executive KPI Metrics (spacious 2-row layout prevents currency truncation)
                    mk_top1, mk_top2 = st.columns([1.0, 2.2])
                    mk_top1.metric("Total SKUs", f"{mcic_res.total_items:,}")
                    mk_top2.metric("Total Annual Dollar Usage", f"${mcic_res.total_annual_dollar_usage:,.2f}")

                    mk3, mk4, mk5 = st.columns(3)
                    mk3.metric("Class A Items", f"{cnt_a} ({mcic_res.class_summary['A']['pct_items']:.1f}%)", f"{pct_adu_a:.1f}% ADU")
                    mk4.metric("Class B Items", f"{cnt_b} ({mcic_res.class_summary['B']['pct_items']:.1f}%)", f"{mcic_res.class_summary['B']['pct_dollar_usage']:.1f}% ADU")
                    mk5.metric("Class C Items", f"{cnt_c} ({mcic_res.class_summary['C']['pct_items']:.1f}%)", f"{mcic_res.class_summary['C']['pct_dollar_usage']:.1f}% ADU")

                    # ABC Portfolio Summary Table
                    st.subheader("📊 ABC Classification Portfolio Summary")
                    abc_summary_rows = []
                    for cls_lbl in ("A", "B", "C"):
                        s_info = mcic_res.class_summary[cls_lbl]
                        abc_summary_rows.append({
                            "ABC Class": cls_lbl,
                            "SKU Count": s_info["count"],
                            "% of SKUs": f"{s_info['pct_items']:.2f}%",
                            "Total Annual Dollar Usage ($)": f"${s_info['total_dollar_usage']:,.2f}",
                            "% of Annual Dollar Usage": f"{s_info['pct_dollar_usage']:.2f}%",
                            "Avg Weighted Score": f"{s_info['avg_score']:.4f}",
                        })
                    abc_summary_rows.append({
                        "ABC Class": "Total",
                        "SKU Count": mcic_res.total_items,
                        "% of SKUs": "100.00%",
                        "Total Annual Dollar Usage ($)": f"${mcic_res.total_annual_dollar_usage:,.2f}",
                        "% of Annual Dollar Usage": "100.00%",
                        "Avg Weighted Score": f"{sum(x.weighted_score for x in mcic_res.items) / mcic_res.total_items:.4f}",
                    })
                    st.dataframe(pd.DataFrame(abc_summary_rows), width="stretch")

                    # Visual Charts
                    st.subheader("📈 Visual Portfolio Analytics")
                    ch_col1, ch_col2 = st.columns([1.3, 1.0])
                    with ch_col1:
                        st.markdown("**Weighted Inventory Score by SKU (Ranked)**")
                        score_chart = build_weighted_score_chart(mcic_res)
                        st.altair_chart(score_chart, width="stretch")
                    with ch_col2:
                        st.markdown("**Annual Dollar Usage ($) by ABC Class**")
                        df_adu_chart = pd.DataFrame({
                            "ABC Class": ["Class A", "Class B", "Class C"],
                            "Annual Dollar Usage ($)": [
                                mcic_res.class_summary["A"]["total_dollar_usage"],
                                mcic_res.class_summary["B"]["total_dollar_usage"],
                                mcic_res.class_summary["C"]["total_dollar_usage"],
                            ],
                        }).set_index("ABC Class")
                        st.bar_chart(df_adu_chart["Annual Dollar Usage ($)"])

                    # Build structured DataFrames for tabs & CSV export
                    final_rows = []
                    orig_rows = []
                    norm_rows = []
                    inter_rows = []
                    export_rows = []

                    for itm in mcic_res.items:
                        final_rows.append({
                            "Rank": itm.rank,
                            "SKU": itm.sku,
                            "Annual Dollar Usage ($)": f"${itm.annual_dollar_usage:,.2f}",
                            "Weighted Score": round(itm.weighted_score, 4),
                            "Cumulative Score %": f"{itm.cumulative_score_pct:.2f}%",
                            "Cumulative ADU %": f"{itm.cumulative_dollar_usage_pct:.2f}%",
                            "ABC Class": itm.abc_class,
                        })
                        orig_rows.append({
                            "Rank": itm.rank,
                            "SKU": itm.sku,
                            "Annual Demand": itm.annual_demand,
                            "Unit Cost ($)": f"${itm.unit_cost:,.2f}",
                            "Annual Dollar Usage ($)": f"${itm.annual_dollar_usage:,.2f}",
                            "Lead Time": itm.lead_time,
                            "Item Criticality": itm.item_criticality,
                            "Demand Variability": itm.demand_variability,
                        })
                        n_row = {"Rank": itm.rank, "SKU": itm.sku}
                        i_row = {"Rank": itm.rank, "SKU": itm.sku}
                        e_row = {
                            "Rank": itm.rank,
                            "SKU": itm.sku,
                            "Annual Demand": itm.annual_demand,
                            "Unit Cost": itm.unit_cost,
                            "Annual Dollar Usage": round(itm.annual_dollar_usage, 2),
                            "Lead Time": itm.lead_time,
                            "Item Criticality": itm.item_criticality,
                            "Demand Variability": itm.demand_variability,
                        }
                        for c_key in mcic_res.selected_criteria:
                            lbl = key_to_label[c_key]
                            n_row[f"Norm: {lbl}"] = round(itm.normalized_values[c_key], 4)
                            i_row[f"Weighted: {lbl} ({mcic_res.weights_pct[c_key]:.1f}%)"] = round(itm.weighted_contributions[c_key], 4)
                            e_row[f"Norm_{c_key}"] = round(itm.normalized_values[c_key], 6)
                            e_row[f"Weighted_{c_key}"] = round(itm.weighted_contributions[c_key], 6)
                        i_row["Total Weighted Score"] = round(itm.weighted_score, 4)
                        i_row["ABC Class"] = itm.abc_class
                        e_row["Weighted Score"] = round(itm.weighted_score, 6)
                        e_row["Cumulative Score %"] = round(itm.cumulative_score_pct, 2)
                        e_row["Cumulative ADU %"] = round(itm.cumulative_dollar_usage_pct, 2)
                        e_row["ABC Class"] = itm.abc_class

                        norm_rows.append(n_row)
                        inter_rows.append(i_row)
                        export_rows.append(e_row)

                    # Multi-Tab Detailed Transparency View
                    t_final, t_orig, t_norm, t_inter, t_form, t_audit, t_assump = st.tabs([
                        "🏆 Final Classifications",
                        "📥 Original Inputs",
                        "⚖️ Normalized Values",
                        "🧮 Intermediate Calculations",
                        "📐 Formulas & Policy",
                        "✅ Verification Audit",
                        "📋 Assumptions",
                    ])

                    with t_final:
                        st.markdown("##### Ranked SKUs & Final ABC Classifications")
                        st.dataframe(pd.DataFrame(final_rows), width="stretch")

                        export_csv = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Full Classification Results (CSV)",
                            data=export_csv,
                            file_name="multicriteria_abc_classification_results.csv",
                            mime="text/csv",
                            width="stretch",
                        )

                    with t_orig:
                        st.markdown("##### Original SKU Inputs & Calculated Annual Dollar Usage")
                        st.dataframe(pd.DataFrame(orig_rows), width="stretch")

                    with t_norm:
                        st.markdown("##### Criterion Min-Max Scaling Statistics & Zero-Range Audit")
                        stat_rows = [
                            {
                                "Criterion": st_info["label"],
                                "Weight (%)": f"{st_info['weight_pct']:.2f}%",
                                "Direction": st_info["direction"].title(),
                                "Min": round(st_info["min"], 4),
                                "Max": round(st_info["max"], 4),
                                "Range (Max - Min)": round(st_info["range"], 4),
                                "Zero-Range Handled?": "Yes (set to 0.0)" if st_info["zero_range"] else "No",
                            }
                            for st_info in mcic_res.normalization_stats.values()
                        ]
                        st.table(pd.DataFrame(stat_rows))
                        st.markdown("##### Normalized Criteria Matrix (`[0, 1]`)")
                        st.dataframe(pd.DataFrame(norm_rows), width="stretch")

                    with t_inter:
                        st.markdown("##### Weighted Criterion Contributions (`w_j × x'_ij`) & Total Score")
                        st.dataframe(pd.DataFrame(inter_rows), width="stretch")

                    with t_form:
                        st.markdown("##### Mathematical Formulation")
                        st.latex(r"\text{Annual Dollar Usage}_i = \text{Annual Demand}_i \times \text{Unit Cost}_i")
                        st.latex(r"\text{Benefit Normalization: } x'_{ij} = \frac{x_{ij} - \min_k(x_{kj})}{\max_k(x_{kj}) - \min_k(x_{kj})}")
                        st.latex(r"\text{Cost Normalization: } x'_{ij} = \frac{\max_k(x_{kj}) - x_{ij}}{\max_k(x_{kj}) - \min_k(x_{kj})}")
                        st.latex(r"\text{Zero-Range Rule: if } \max_k(x_{kj}) = \min_k(x_{kj}), \text{ then } x'_{ij} = 0.0")
                        st.latex(r"\text{Weighted Inventory Score: } S_i = \sum_{j=1}^{m} w_j \cdot x'_{ij}, \quad \sum_{j=1}^{m} w_j = 1.0")
                        st.markdown("""
                        ##### Executive Inventory Policy Recommendations by ABC Class
                        *Note: Suggested cycle service levels below are **Management Recommendations** (policy guidelines), not mathematically optimized service levels.*
                        - **Class A (High Priority):** Continuous review `(s, Q)` control, weekly cycle counting (≥ 99.5% inventory accuracy), suggested 95%–99% cycle service level *(Management Recommendation)*, prime warehouse slotting, and proactive supplier lead-time SLAs.
                        - **Class B (Moderate Priority):** Periodic or automated reorder-point replenishment, monthly/quarterly cycle counts, and suggested 90%–95% service level *(Management Recommendation)*.
                        - **Class C (Low Priority):** Simplified two-bin or min-max bulk ordering, semi-annual audits, and suggested 85%–90% service level *(Management Recommendation)* to minimize administrative overhead.
                        """)

                    with t_audit:
                        check_data = [
                            {"Check": c.name, "Status": "PASS" if c.passed else "FAIL", "Severity": c.severity, "Details": c.message}
                            for c in mcic_res.checks
                        ]
                        st.table(pd.DataFrame(check_data))

                    with t_assump:
                        for a in mcic_res.assumptions:
                            st.markdown(f"- {a}")

            except Exception as e:
                st.error(f"Multicriteria Classification Error: {str(e)}")


# =====================================================================
# Model 7: 🤖 AI Natural Language Decision Agent
# =====================================================================

elif model == "🤖 AI Natural Language Decision Agent":
    st.header("🤖 AI Natural Language Inventory Decision Agent")
    st.write(
        "Ask inventory questions in plain English. The agent automatically executes the 7-stage pipeline: "
        "**Question → Identify Model → Extract Inputs → Select Python Tool → Calculate → Verify → Explain**."
    )

    # Check if an uploaded inventory dataset is preserved in session state
    active_mcic_df = st.session_state.get("mcic_uploaded_df")
    active_mcic_records = None
    if active_mcic_df is not None and len(active_mcic_df) > 0:
        active_mcic_records = active_mcic_df.dropna(how="all").to_dict(orient="records")
        active_mcic_name = st.session_state.get("mcic_uploaded_filename", "uploaded_inventory.csv")
        st.info(
            f"📂 **Uploaded 6-Column Multicriteria ABC Dataset Connected:** `{active_mcic_name}` (**{len(active_mcic_records)} SKUs**). "
            "Ask the agent to classify, rank, or recommend inventory policies for your uploaded dataset!"
        )

    active_sales_hits_df = st.session_state.get("sales_hits_uploaded_df")
    has_active_sales_hits_df = active_sales_hits_df is not None and len(active_sales_hits_df) > 0
    if has_active_sales_hits_df:
        active_sh_name = st.session_state.get("sales_hits_filename", "uploaded_inventory.csv")
        st.info(
            f"📂 **Uploaded Sales & Hits ABCD Dataset Connected:** `{active_sh_name}` (**{len(active_sales_hits_df):,} items**). "
            "Ask the agent to run provisional 50/50 ABCD classification, summarize portfolio sales/hits, or look up any item (e.g., Item 1170)!"
        )

    # Preset Sample Queries
    st.markdown("##### 💡 Or select a pre-loaded industry query:")
    preset_cols = st.columns(6)
    sample_q = ""

    if preset_cols[0].button("EOQ Inquiry", width="stretch"):
        st.session_state["query_input"] = (
            "We sell 12,000 units of widgets per year. Ordering cost is $50, unit purchase price is $10, "
            "and annual holding rate is 20%. What is our EOQ and total cost?"
        )
    if preset_cols[1].button("Quantity Discount", width="stretch"):
        st.session_state["query_input"] = (
            "Annual demand of 5,000 units with cost per order of $50. Percentage holding cost is 20%. "
            "Price schedule: 1-499 units at unit price $20, 500-999 units at $18, 1000+ units at $16."
        )
    if preset_cols[2].button("Safety Stock & ROP", width="stretch"):
        st.session_state["query_input"] = (
            "Average demand is 100 with a standard deviation of 20. Lead time averages 4 days with a standard deviation of 1 day. "
            "Target service level is 95%."
        )
    if preset_cols[3].button("Periodic Review", width="stretch"):
        st.session_state["query_input"] = (
            "Review period is 2 weeks. Supplier lead time is 1 week. Weekly demand averages 100 units with std dev 20. "
            "On-hand inventory is 80 units, on-order inventory is 50 units, and backorders are 10 units. Service level is 95%."
        )
    if preset_cols[4].button("Newsvendor", width="stretch"):
        st.session_state["query_input"] = (
            "A fashion retailer sells ski jackets for selling price $150, purchase cost $60, and salvage value $20. "
            "Forecast demand is normal with mean 500 jackets and demand standard deviation of 100."
        )
    if preset_cols[5].button("Multicriteria ABC", width="stretch"):
        if has_active_sales_hits_df and (
            st.session_state.get("active_uploaded_schema") == "sales_hits_abcd" or not active_mcic_records
        ):
            st.session_state["query_input"] = (
                "Classify my uploaded Sales & Hits inventory dataset into A, B, C, and D classes using the provisional "
                "50/50 multicriteria methodology. Summarize total portfolio sales, pick hits, class counts, top items per class, "
                "and check Item 1170."
            )
        elif active_mcic_records:
            st.session_state["query_input"] = (
                "Analyze and classify my uploaded inventory dataset using multicriteria ABC classification. "
                "Provide rankings, weighted scores, annual dollar usage, ABC classifications, and inventory management recommendations."
            )
        else:
            st.session_state["query_input"] = (
                "Perform multicriteria ABC classification on: "
                "SKU-101 annual demand 5000, unit cost $45, lead time 21, item criticality 9, demand variability 0.42; "
                "SKU-102 annual demand 1800, unit cost $22, lead time 10, item criticality 6, demand variability 0.25; "
                "SKU-103 annual demand 400, unit cost $3, lead time 3, item criticality 1, demand variability 0.08. "
                "Weights: annual dollar usage 40%, lead time 20%, item criticality 25%, demand variability 15%."
            )

    user_query = st.text_area(
        "Customer / Manager Question:",
        value=st.session_state.get("query_input", "We sell 12,000 units of widgets per year. Ordering cost is $50, unit cost is $10, and annual holding rate is 20%. What is our EOQ?"),
        height=100
    )

    if st.button("Submit to Decision Agent", type="primary", width="stretch"):
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Processing natural language through 7-stage supply chain pipeline..."):
                response: AgentResponse = submit_agent_question(
                    user_query,
                    uploaded_df=active_mcic_df,
                    sales_hits_df=active_sales_hits_df,
                )

                # Pipeline Stage Trace
                st.subheader("1. Pipeline Trace & Model Identification")
                trace_col1, trace_col2 = st.columns([1.6, 1.0])
                with trace_col1:
                    st.success(f"**Identified Model:** {response.model_identification.selected_model.value}")
                    st.caption(
                        f"**Model Identification Confidence (Routing Heuristic):** {response.model_identification.confidence*100:.0f}% — "
                        f"{response.model_identification.reasoning}"
                    )
                    st.info(
                        "ℹ️ **Note on Confidence:** Model identification confidence measures how strongly the query phrasing "
                        "matched this inventory model for routing purposes — it is **not** a measure of mathematical accuracy. "
                        "All numerical computations are executed deterministically in Python and verified in the audit section below."
                    )
                with trace_col2:
                    st.info(f"**Selected Tool:** `{response.tool_execution.tool_name}`")

                with st.expander("Detailed Pipeline Execution Log", expanded=False):
                    for step in response.execution_pipeline_trace:
                        st.text(step)

                # Extracted Inputs (raw JSON placed cleanly inside a collapsed expander; DataFrames serialized safely)
                st.subheader("2. Extracted Numerical Inputs")
                if response.input_extraction.missing_required_params:
                    st.error(f"**Missing Parameters:** {response.input_extraction.missing_required_params}")
                else:
                    st.success("All required parameters successfully extracted!")
                if response.input_extraction.assumptions_applied:
                    st.markdown("**Applied Assumptions:**")
                    for a in response.input_extraction.assumptions_applied:
                        st.caption(f"• {a}")
                safe_extracted_json = {}
                for ek, ev in response.input_extraction.extracted_params.items():
                    if isinstance(ev, pd.DataFrame):
                        safe_extracted_json[ek] = {
                            "type": "pandas.DataFrame",
                            "rows": int(len(ev)),
                            "columns": list(ev.columns),
                        }
                    else:
                        safe_extracted_json[ek] = ev
                with st.expander("🔍 View Raw Extracted Numerical Inputs (JSON)", expanded=False):
                    st.json(safe_extracted_json)

                # Executive Recommendation
                st.subheader("3. Executive Recommendation")
                st.markdown(
                    f'<div class="rec-box">'
                    f'<h4>🎯 {response.explanation.headline_recommendation}</h4>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                # Redesigned KPI Cards (zero truncation for all dollar amounts, percentages, and weighted scores)
                st.subheader("4. Key Performance Indicators")
                if response.tool_execution.is_success and isinstance(response.tool_execution.raw_result, SalesHitsABCDResult):
                    sh_kpi: SalesHitsABCDResult = response.tool_execution.raw_result
                    st.info(
                        "⚠️ **Provisional Methodology Notice:** Results below use the provisional **50% Sales ($) Share + 50% Hits Share** "
                        "composite score with **70% / 90% / 98%** cumulative cutoffs pending the final BAN 517 lecture specification."
                    )
                    sh_kpi_row1 = st.columns(3)
                    sh_row1_cards = [
                        ("Total Items Classified", f"{sh_kpi.total_items:,} Items", "100.0% of uploaded CSV evaluated"),
                        ("Total Portfolio Sales", f"${sh_kpi.total_sales:,.2f}", "Exact sum of Sales ($) across all items"),
                        ("Total Pick Hits", f"{sh_kpi.total_hits:,.0f}", "Exact sum of warehouse pick Hits"),
                    ]
                    for col_obj, (lbl, val, sub) in zip(sh_kpi_row1, sh_row1_cards):
                        col_obj.markdown(
                            f'<div class="metric-card">'
                            f'<div class="kpi-label">{lbl}</div>'
                            f'<div class="kpi-value">{val}</div>'
                            f'<div class="kpi-sub">{sub}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    sh_kpi_row2 = st.columns(4)
                    for col_obj, cls_k in zip(sh_kpi_row2, ("A", "B", "C", "D")):
                        c_info = sh_kpi.class_summary[cls_k]
                        col_obj.markdown(
                            f'<div class="metric-card">'
                            f'<div class="kpi-label">Class {cls_k} Items</div>'
                            f'<div class="kpi-value">{c_info["count"]} ({c_info["pct_items"]:.1f}%)</div>'
                            f'<div class="kpi-sub">${c_info["total_sales"]:,.2f} ({c_info["pct_sales"]:.2f}% Sales)</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    if sh_kpi.queried_item_record:
                        q_rec = sh_kpi.queried_item_record
                        q_num = q_rec["Item Number"]
                        q_name = q_rec["Item Name"]
                        q_sales = q_rec["Sales ($)"]
                        q_srank = q_rec["Sales Rank"]
                        q_scls = q_rec["Sales Class"]
                        q_hits = q_rec["Hits"]
                        q_hrank = q_rec["Hits Rank"]
                        q_hcls = q_rec["Hits Class"]
                        q_cscore = q_rec["Composite Score"]
                        q_crank = q_rec["Composite Rank"]
                        q_mcls = q_rec["Multicriteria Class"]
                        q_mat = q_rec["Matrix Class"]
                        st.success(
                            f"🔎 **Queried Item Lookup — Item `{q_num}` (`{q_name}`):** "
                            f"Sales = **${q_sales:,.2f}** (Rank **#{q_srank}**, Class **{q_scls}**) | "
                            f"Hits = **{q_hits:,.0f}** (Rank **#{q_hrank}**, Class **{q_hcls}**) | "
                            f"Composite Score = **{q_cscore:.6f}** (Rank **#{q_crank}**) → "
                            f"Final Multicriteria Class: **{q_mcls}** (Matrix: `{q_mat}`)."
                        )

                elif response.tool_execution.is_success and isinstance(response.tool_execution.raw_result, QuantityDiscountResult):
                    qd_kpi: QuantityDiscountResult = response.tool_execution.raw_result
                    qd_row1 = [
                        (
                            "Optimal Order Quantity (Q*)",
                            f"{qd_kpi.optimal_order_quantity:,.0f} units",
                            f"Tier {qd_kpi.optimal_tier_id} @ ${qd_kpi.optimal_unit_price:,.2f}/unit",
                        ),
                        (
                            "Minimum Total Annual Cost",
                            f"${qd_kpi.optimal_total_cost:,.2f}",
                            f"Purchase + Ordering + Holding",
                        ),
                        (
                            "Annual Net Savings vs. Baseline",
                            f"${qd_kpi.annual_savings:,.2f} ({qd_kpi.percentage_savings:.2f}%)",
                            f"Baseline Tier 1 TAC: ${qd_kpi.baseline_total_cost:,.2f}",
                        ),
                    ]
                    qd_row2 = [
                        (
                            "Annual Purchasing Cost",
                            f"${qd_kpi.optimal_purchase_cost:,.2f}",
                            f"{qd_kpi.annual_demand:,.0f} units × ${qd_kpi.optimal_unit_price:,.2f}",
                        ),
                        (
                            "Annual Ordering Cost",
                            f"${qd_kpi.optimal_ordering_cost:,.2f}",
                            f"{qd_kpi.annual_demand / qd_kpi.optimal_order_quantity:.2f} orders/yr × ${qd_kpi.ordering_cost:,.2f}",
                        ),
                        (
                            "Annual Holding Cost",
                            f"${qd_kpi.optimal_holding_cost:,.2f}",
                            f"Avg Cycle Inv: {qd_kpi.optimal_order_quantity / 2.0:,.1f} units",
                        ),
                    ]
                    for card_row in (qd_row1, qd_row2):
                        r_cols = st.columns(3)
                        for col_obj, (lbl, val, sub) in zip(r_cols, card_row):
                            col_obj.markdown(
                                f'<div class="metric-card">'
                                f'<div class="kpi-label">{lbl}</div>'
                                f'<div class="kpi-value">{val}</div>'
                                f'<div class="kpi-sub">{sub}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                elif response.tool_execution.is_success and isinstance(response.tool_execution.raw_result, MulticriteriaABCResult):
                    mc_kpi = response.tool_execution.raw_result
                    top_sku_obj = mc_kpi.items[0]
                    kpi_cards_row1 = [
                        (
                            "Total SKUs Classified",
                            f"{mc_kpi.total_items:,} SKUs",
                            f"100.0% of active dataset evaluated",
                        ),
                        (
                            "Total Annual Dollar Usage",
                            f"${mc_kpi.total_annual_dollar_usage:,.2f}",
                            f"Sum of Annual Demand × Unit Cost",
                        ),
                        (
                            "Highest-Priority SKU (Rank #1)",
                            f"{top_sku_obj.sku} — Class {top_sku_obj.abc_class}",
                            f"Weighted Score: {top_sku_obj.weighted_score:.6f} | ADU: ${top_sku_obj.annual_dollar_usage:,.2f}",
                        ),
                    ]
                    kpi_cards_row2 = [
                        (
                            "Class A Items",
                            f"{mc_kpi.class_summary['A']['count']} SKUs ({mc_kpi.class_summary['A']['pct_items']:.1f}%)",
                            f"${mc_kpi.class_summary['A']['total_dollar_usage']:,.2f} ({mc_kpi.class_summary['A']['pct_dollar_usage']:.1f}% of ADU)",
                        ),
                        (
                            "Class B Items",
                            f"{mc_kpi.class_summary['B']['count']} SKUs ({mc_kpi.class_summary['B']['pct_items']:.1f}%)",
                            f"${mc_kpi.class_summary['B']['total_dollar_usage']:,.2f} ({mc_kpi.class_summary['B']['pct_dollar_usage']:.1f}% of ADU)",
                        ),
                        (
                            "Class C Items",
                            f"{mc_kpi.class_summary['C']['count']} SKUs ({mc_kpi.class_summary['C']['pct_items']:.1f}%)",
                            f"${mc_kpi.class_summary['C']['total_dollar_usage']:,.2f} ({mc_kpi.class_summary['C']['pct_dollar_usage']:.1f}% of ADU)",
                        ),
                    ]
                    for card_row in (kpi_cards_row1, kpi_cards_row2):
                        r_cols = st.columns(3)
                        for col_obj, (lbl, val, sub) in zip(r_cols, card_row):
                            col_obj.markdown(
                                f'<div class="metric-card">'
                                f'<div class="kpi-label">{lbl}</div>'
                                f'<div class="kpi-value">{val}</div>'
                                f'<div class="kpi-sub">{sub}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                else:
                    kpi_items = list(response.explanation.numeric_breakdown.items())
                    cols_per_row = min(len(kpi_items), 3) if len(kpi_items) > 0 else 1
                    for start_i in range(0, len(kpi_items), cols_per_row):
                        row_slice = kpi_items[start_i:start_i + cols_per_row]
                        row_cols = st.columns(len(row_slice))
                        for col_obj, (k, v) in zip(row_cols, row_slice):
                            col_obj.markdown(
                                f'<div class="metric-card">'
                                f'<div class="kpi-label">{k}</div>'
                                f'<div class="kpi-value" style="font-size:1.25rem;">{v}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                # Mathematical Formulas & Step-by-Step Numerical Calculation
                st.subheader("5. Mathematical Formulas & Step-by-Step Calculation")
                if response.tool_execution.is_success and isinstance(response.tool_execution.raw_result, SalesHitsABCDResult):
                    sh_raw: SalesHitsABCDResult = response.tool_execution.raw_result
                    st.markdown("##### Provisional Mathematical Model Formulas (Sales & Hits ABCD)")
                    st.latex(r"\text{Sales Share}_i = \frac{\text{Sales}_i}{\sum_{k=1}^{n} \text{Sales}_k}, \qquad \text{Hits Share}_i = \frac{\text{Hits}_i}{\sum_{k=1}^{n} \text{Hits}_k}")
                    st.latex(r"\text{Composite Score}_i = 0.50 \times \text{Sales Share}_i + 0.50 \times \text{Hits Share}_i")
                    st.caption(
                        "Provisional Pareto Cutoffs: Class A ≤ 70% | Class B 70%–90% | Class C 90%–98% | Class D > 98% "
                        "(boundary-crossing items stay in the higher tier)."
                    )

                    with st.expander("View Full Plain-Text Derivation Log", expanded=False):
                        st.code(response.explanation.mathematical_derivation, language="text")

                    st.subheader("6. Ranked Sales & Hits ABCD Classification Results")
                    st.markdown("##### Portfolio ABCD Summary")
                    st.dataframe(sh_raw.summary_df, width="stretch")

                    st.markdown("##### Complete Classified Inventory Table (All Intermediate Calculations & Rankings)")
                    sh_sorted_df = sh_raw.classified_df.sort_values(by="Composite Rank", ascending=True, kind="mergesort")
                    st.dataframe(
                        build_sales_hits_display_df(sh_sorted_df, sales_col=sh_raw.sales_col),
                        width="stretch",
                    )
                    st.download_button(
                        label="📥 Download Agent Sales & Hits ABCD Results (CSV)",
                        data=build_sales_hits_export_df(sh_raw.classified_df, sales_col=sh_raw.sales_col).to_csv(index=False).encode("utf-8"),
                        file_name="agent_sales_hits_abcd_results.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                    st.subheader("7. Visual Portfolio Analytics")
                    sh_dist_df = pd.DataFrame({
                        "ABCD Class": ["A", "B", "C", "D"],
                        "Item Count": [sh_raw.class_summary[c]["count"] for c in ("A", "B", "C", "D")],
                        "Total Sales ($)": [sh_raw.class_summary[c]["total_sales"] for c in ("A", "B", "C", "D")],
                    })
                    abcd_palette = alt.Scale(domain=["A", "B", "C", "D"], range=["#1D4ED8", "#0F766E", "#D97706", "#64748B"])
                    av1, av2 = st.columns(2)
                    with av1:
                        st.markdown("**ABCD Classification Distribution (Item Count)**")
                        sh_cnt_chart = (
                            alt.Chart(sh_dist_df)
                            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                            .encode(
                                x=alt.X("ABCD Class:N", sort=["A", "B", "C", "D"], axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Item Count:Q", title="Number of Items"),
                                color=alt.Color("ABCD Class:N", scale=abcd_palette, legend=None),
                                tooltip=["ABCD Class", "Item Count"],
                            )
                            .properties(height=300)
                        )
                        st.altair_chart(sh_cnt_chart, width="stretch")
                    with av2:
                        st.markdown("**Total Sales ($) by ABCD Class**")
                        sh_sales_chart = (
                            alt.Chart(sh_dist_df)
                            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                            .encode(
                                x=alt.X("ABCD Class:N", sort=["A", "B", "C", "D"], axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Total Sales ($):Q", title="Total Sales ($)", axis=alt.Axis(format="$,.0f")),
                                color=alt.Color("ABCD Class:N", scale=abcd_palette, legend=None),
                                tooltip=["ABCD Class", alt.Tooltip("Total Sales ($):Q", format="$,.2f")],
                            )
                            .properties(height=300)
                        )
                        st.altair_chart(sh_sales_chart, width="stretch")

                elif response.tool_execution.is_success and isinstance(response.tool_execution.raw_result, QuantityDiscountResult):
                    qd_raw: QuantityDiscountResult = response.tool_execution.raw_result
                    st.markdown("##### Mathematical Model Formulas (All-Units Quantity Discount)")
                    if qd_raw.holding_cost_rate is not None:
                        st.latex(r"\text{Tier Holding Cost: } \quad H_i = I \times P_i")
                    else:
                        st.latex(r"\text{Tier Holding Cost: } \quad H_i = H_{\text{fixed}}")
                    st.latex(r"\text{Unconstrained Tier EOQ: } \quad EOQ_i = \sqrt{\frac{2 D S}{H_i}}")
                    st.latex(r"\text{Total Annual Cost: } \quad TAC(Q_i) = D \cdot P_i + \left(\frac{D}{Q_i}\right) S + \left(\frac{Q_i}{2}\right) H_i")

                    with st.expander("View Full Step-by-Step Numerical Derivation", expanded=True):
                        st.code(response.explanation.mathematical_derivation, language="text")

                    st.subheader("6. Pricing Tier Comparison Table")
                    qd_table_rows = []
                    qd_chart_rows = []
                    for t in qd_raw.tiers:
                        rng_str = f"{t.min_qty:,.0f} – {t.max_qty:,.0f}" if t.max_qty is not None else f"{t.min_qty:,.0f}+"
                        eoq_in_range = (t.eoq_unconstrained >= t.min_qty) and (t.max_qty is None or t.eoq_unconstrained <= t.max_qty)
                        if eoq_in_range:
                            feas_lbl = "Yes (Feasible EOQ)"
                        elif t.eoq_unconstrained < t.min_qty:
                            feas_lbl = "No (Adjusted to Breakpoint)"
                        else:
                            feas_lbl = "No (Above Max Qty)"
                        status_lbl = "⭐ OPTIMAL" if t.tier_id == qd_raw.optimal_tier_id else ("Feasible" if t.is_feasible else "Infeasible")
                        qd_table_rows.append({
                            "Tier": f"Tier {t.tier_id}",
                            "Quantity Range": rng_str,
                            "Unit Price ($)": f"${t.unit_price:,.2f}",
                            "Tier Holding Cost H ($/unit/yr)": f"${t.holding_cost:,.2f}",
                            "Unconstrained EOQ": round(t.eoq_unconstrained, 2),
                            "EOQ Feasibility": feas_lbl,
                            "Candidate Qty (Q)": round(t.candidate_qty, 2),
                            "Purchasing Cost ($)": f"${t.annual_purchase_cost:,.2f}",
                            "Ordering Cost ($)": f"${t.annual_ordering_cost:,.2f}",
                            "Holding Cost ($)": f"${t.annual_holding_cost:,.2f}",
                            "Total Annual Cost ($)": f"${t.total_annual_cost:,.2f}",
                            "Decision": status_lbl,
                        })
                        qd_chart_rows.append({
                            "Tier": f"Tier {t.tier_id} (${t.unit_price:,.2f})",
                            "Total Annual Cost ($)": round(t.total_annual_cost, 2),
                            "Status": "Optimal" if t.tier_id == qd_raw.optimal_tier_id else ("Feasible" if t.is_feasible else "Infeasible"),
                        })
                    df_qd_tbl = pd.DataFrame(qd_table_rows)
                    st.dataframe(df_qd_tbl, width="stretch")
                    st.download_button(
                        label="📥 Download Pricing Tier Comparison Table (CSV)",
                        data=df_qd_tbl.to_csv(index=False).encode("utf-8"),
                        file_name="quantity_discount_tier_comparison.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                    st.subheader("7. Total Annual Cost Comparison Across Pricing Tiers")
                    df_qd_chart = pd.DataFrame(qd_chart_rows)
                    qd_palette = alt.Scale(
                        domain=["Optimal", "Feasible", "Infeasible"],
                        range=["#1D4ED8", "#0F766E", "#94A3B8"],
                    )
                    qd_bar = (
                        alt.Chart(df_qd_chart)
                        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                        .encode(
                            x=alt.X("Tier:N", sort=None, title="Pricing Tier", axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("Total Annual Cost ($):Q", title="Total Annual Cost ($)", axis=alt.Axis(format="$,.0f")),
                            color=alt.Color("Status:N", scale=qd_palette, title="Tier Status"),
                            tooltip=["Tier", "Status", alt.Tooltip("Total Annual Cost ($):Q", format="$,.2f")],
                        )
                        .properties(height=320)
                    )
                    st.altair_chart(qd_bar, width="stretch")

                elif response.tool_execution.is_success and isinstance(response.tool_execution.raw_result, MulticriteriaABCResult):
                    mc_raw = response.tool_execution.raw_result

                    st.markdown("##### Mathematical Model Formulas")
                    st.latex(r"\text{Annual Dollar Usage: } \quad \text{ADU}_i = \text{Annual Demand}_i \times \text{Unit Cost}_i")
                    st.latex(r"\text{Benefit Normalization (Higher = Higher Priority): } \quad x'_{ij} = \frac{x_{ij} - \min_k(x_{kj})}{\max_k(x_{kj}) - \min_k(x_{kj})}")
                    st.latex(r"\text{Cost Normalization (Lower = Higher Priority): } \quad x'_{ij} = \frac{\max_k(x_{kj}) - x_{ij}}{\max_k(x_{kj}) - \min_k(x_{kj})}")
                    st.latex(r"\text{Zero-Range Rule: } \quad \text{if } \max_k(x_{kj}) = \min_k(x_{kj}), \text{ then } x'_{ij} = 0")
                    st.latex(r"\text{Weighted Inventory Score: } \quad S_i = \sum_{j=1}^{m} w_j \cdot x'_{ij}, \qquad \sum_{j=1}^{m} w_j = 1.0 \; (100\%)")

                    # Step-by-step worked numerical calculation for the highest-priority SKU from actual dataset
                    top_calc = build_top_sku_step_by_step_derivation(mc_raw)
                    st.markdown(f"##### Worked Step-by-Step Calculation for Highest-Priority SKU: `{top_calc['sku']}` (Rank #{top_calc['rank']}, Class {top_calc['abc_class']})")
                    st.markdown("**Step 1 — Annual Dollar Usage:**")
                    st.latex(top_calc["adu_latex"])
                    st.markdown("**Step 2 — Min-Max Normalization (Using Actual Dataset Min & Max):**")
                    for norm_eq in top_calc["norm_latex_list"]:
                        st.latex(norm_eq)
                    st.dataframe(pd.DataFrame(top_calc["rows"]), width="stretch")
                    st.markdown("**Step 3 — Weighted Score Summation:**")
                    st.latex(top_calc["weighted_sum_latex"])
                    st.markdown(f"**Step 4 — ABC Classification Assignment:** {top_calc['threshold_explanation']}")

                    with st.expander("View Full Plain-Text Derivation Log", expanded=False):
                        st.code(response.explanation.mathematical_derivation, language="text")

                    # Interactive Ranked Classification Table
                    st.subheader("6. Ranked Multicriteria ABC Classification Results")
                    agent_mc_rows = [
                        {
                            "Rank": int(itm.rank),
                            "SKU": itm.sku,
                            "Annual Demand": int(itm.annual_demand) if float(itm.annual_demand).is_integer() else round(itm.annual_demand, 2),
                            "Unit Cost ($)": f"${itm.unit_cost:,.2f}",
                            "Annual Dollar Usage ($)": f"${itm.annual_dollar_usage:,.2f}",
                            "% of Total ADU": f"{(itm.annual_dollar_usage / mc_raw.total_annual_dollar_usage * 100.0 if mc_raw.total_annual_dollar_usage > 0 else 0.0):.2f}%",
                            "Lead Time": itm.lead_time,
                            "Item Criticality": itm.item_criticality,
                            "Demand Variability": round(itm.demand_variability, 4),
                            "Weighted Score": f"{itm.weighted_score:.6f}",
                            "Cumulative Score %": f"{itm.cumulative_score_pct:.2f}%",
                            "ABC Class": itm.abc_class,
                        }
                        for itm in mc_raw.items
                    ]
                    df_agent_mc = pd.DataFrame(agent_mc_rows)
                    st.dataframe(df_agent_mc, width="stretch")

                    st.download_button(
                        label="📥 Download Agent Classification Results (CSV)",
                        data=df_agent_mc.to_csv(index=False).encode("utf-8"),
                        file_name="agent_multicriteria_abc_results.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                    # Visual Analytics: 3 Charts (ABC Distribution, ADU by Class, Weighted Scores by SKU)
                    st.subheader("7. Visual Portfolio Analytics")
                    abc_dist_df = pd.DataFrame({
                        "ABC Class": ["A", "B", "C"],
                        "SKU Count": [
                            mc_raw.class_summary["A"]["count"],
                            mc_raw.class_summary["B"]["count"],
                            mc_raw.class_summary["C"]["count"],
                        ],
                        "Annual Dollar Usage ($)": [
                            mc_raw.class_summary["A"]["total_dollar_usage"],
                            mc_raw.class_summary["B"]["total_dollar_usage"],
                            mc_raw.class_summary["C"]["total_dollar_usage"],
                        ],
                    })

                    abc_palette = alt.Scale(domain=["A", "B", "C"], range=["#1D4ED8", "#0F766E", "#64748B"])
                    vc1, vc2 = st.columns(2)
                    with vc1:
                        st.markdown("**ABC Classification Distribution (SKU Count)**")
                        dist_chart = (
                            alt.Chart(abc_dist_df)
                            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                            .encode(
                                x=alt.X(
                                    "ABC Class:N",
                                    sort=["A", "B", "C"],
                                    title="ABC Class",
                                    axis=alt.Axis(labelAngle=0, labelFontSize=12, titleFontSize=13),
                                ),
                                y=alt.Y(
                                    "SKU Count:Q",
                                    title="Number of SKUs",
                                    axis=alt.Axis(labelFontSize=12, titleFontSize=13, tickMinStep=1),
                                ),
                                color=alt.Color("ABC Class:N", scale=abc_palette, legend=None),
                                tooltip=["ABC Class", "SKU Count"],
                            )
                            .properties(height=300)
                        )
                        st.altair_chart(dist_chart, width="stretch")
                    with vc2:
                        st.markdown("**Annual Dollar Usage ($) by ABC Class**")
                        adu_chart = (
                            alt.Chart(abc_dist_df)
                            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                            .encode(
                                x=alt.X(
                                    "ABC Class:N",
                                    sort=["A", "B", "C"],
                                    title="ABC Class",
                                    axis=alt.Axis(labelAngle=0, labelFontSize=12, titleFontSize=13),
                                ),
                                y=alt.Y(
                                    "Annual Dollar Usage ($):Q",
                                    title="Annual Dollar Usage ($)",
                                    axis=alt.Axis(labelFontSize=12, titleFontSize=13, format="$,.0f"),
                                ),
                                color=alt.Color("ABC Class:N", scale=abc_palette, legend=None),
                                tooltip=["ABC Class", alt.Tooltip("Annual Dollar Usage ($):Q", format="$,.2f")],
                            )
                            .properties(height=300)
                        )
                        st.altair_chart(adu_chart, width="stretch")

                    st.markdown("**Weighted Inventory Score by SKU (Ascending Numerical Rank Order & ABC Cutoffs)**")
                    agent_score_chart = build_weighted_score_chart(mc_raw)
                    st.altair_chart(agent_score_chart, width="stretch")
                else:
                    st.code(response.explanation.mathematical_derivation, language="text")

                # Verification, Managerial Insights & Downloadable Complete Decision Report
                tab_v, tab_i, tab_r = st.tabs([
                    "✅ Verification Audit",
                    "💡 Managerial Insights & SKU Risk Assessments",
                    "📄 Complete Decision Report",
                ])
                with tab_v:
                    for v_line in response.explanation.verification_audit:
                        st.markdown(f"- {v_line}")
                with tab_i:
                    st.caption(
                        "Note: Suggested cycle service-level ranges below are **Management Recommendations** (policy guidelines), "
                        "not mathematically optimized service levels. Use the Safety Stock & Reorder Point module for formal optimization."
                    )
                    for ins in response.explanation.managerial_insights:
                        st.markdown(f"- {ins}")
                with tab_r:
                    st.download_button(
                        label="📥 Download Complete Decision Report (Markdown .md)",
                        data=response.explanation.formatted_report.encode("utf-8"),
                        file_name="supply_chain_decision_report.md",
                        mime="text/markdown",
                        width="stretch",
                    )
                    st.markdown(response.explanation.formatted_report)

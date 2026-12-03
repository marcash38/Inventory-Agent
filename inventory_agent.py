"""
Supply Chain Analytics - Inventory Decision Agent
Architecture:
Customer Question → Identify Model → Extract Inputs → Select Python Tool → Calculate → Verify → Explain

Recognizes extensive inventory terminology, synonyms, and domain specifications.
Examines the entire question thoroughly before declaring any information missing.
"""

import re
import math
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Callable

from inventory_tools import (
    calculate_eoq,
    calculate_quantity_discount,
    calculate_rop,
    calculate_periodic_review,
    calculate_safety_stock_rop,
    calculate_fixed_period_review,
    calculate_newsvendor,
    calculate_multicriteria_abc,
    calculate_sales_hits_abcd,
    get_sample_multicriteria_data,
    MCIC_CRITERIA_METADATA,
    EOQResult,
    QuantityDiscountResult,
    SafetyStockROPResult,
    FixedPeriodReviewResult,
    NewsvendorResult,
    MulticriteriaABCResult,
    SalesHitsABCDResult,
    VerificationCheck
)


class InventoryModelType(str, Enum):
    EOQ = "Economic Order Quantity (EOQ)"
    QUANTITY_DISCOUNT = "Quantity Discount Model"
    SAFETY_STOCK_ROP = "Safety Stock & Reorder Point (Continuous Review)"
    FIXED_PERIOD_REVIEW = "Fixed-Period Review (Periodic Review Order-Up-To)"
    NEWSVENDOR = "Newsvendor Model (Single-Period Decision)"
    MULTICRITERIA_CLASSIFICATION = "Multicriteria Inventory Classification (ABC)"
    SALES_HITS_ABCD = "Multicriteria Inventory Classification (Sales & Hits ABCD)"


@dataclass
class ModelIdentificationResult:
    selected_model: InventoryModelType
    confidence: float
    reasoning: str
    scores: Dict[str, float]


@dataclass
class InputExtractionResult:
    model_type: InventoryModelType
    extracted_params: Dict[str, Any]
    missing_required_params: List[str]
    assumptions_applied: List[str]
    raw_matches: Dict[str, Any]


@dataclass
class ToolExecutionResult:
    model_type: InventoryModelType
    tool_name: str
    raw_result: Any
    is_success: bool
    error_message: Optional[str] = None


@dataclass
class VerificationSummary:
    model_type: InventoryModelType
    all_passed: bool
    checks: List[VerificationCheck]
    audit_notes: List[str]


@dataclass
class AgentExplanation:
    headline_recommendation: str
    mathematical_derivation: str
    numeric_breakdown: Dict[str, Any]
    managerial_insights: List[str]
    verification_audit: List[str]
    formatted_report: str


@dataclass
class AgentResponse:
    customer_question: str
    model_identification: ModelIdentificationResult
    input_extraction: InputExtractionResult
    tool_execution: ToolExecutionResult
    verification: VerificationSummary
    explanation: AgentExplanation
    execution_pipeline_trace: List[str]


def build_top_sku_step_by_step_derivation(res: MulticriteriaABCResult) -> Dict[str, Any]:
    """
    Dynamically constructs a transparent, step-by-step numerical calculation for the
    highest-priority (Rank #1) SKU using the actual calculated dataset values (never hardcoded).
    Returns structured criterion rows, plain-text derivation, LaTeX equations, and Markdown text.
    """
    top = res.items[0]
    raw_value_map = {
        "annual_dollar_usage": top.annual_dollar_usage,
        "lead_time": top.lead_time,
        "item_criticality": top.item_criticality,
        "demand_variability": top.demand_variability,
        "annual_demand": top.annual_demand,
        "unit_cost": top.unit_cost,
    }

    steps_rows: List[Dict[str, Any]] = []
    plain_norm_lines: List[str] = []
    plain_weight_lines: List[str] = []
    latex_norm_lines: List[str] = []
    sum_terms_latex: List[str] = []
    sum_terms_plain: List[str] = []

    def _fmt_num(val: float) -> str:
        if abs(val) >= 100.0:
            return f"{val:,.0f}" if float(val).is_integer() else f"{val:,.2f}"
        return f"{val:g}"

    def _escape_latex_text(text: str) -> str:
        """Escapes LaTeX/KaTeX special characters inside \\text{...} blocks."""
        out = str(text)
        for ch, repl in (
            ("\\", r"\textbackslash "),
            ("$", r"\$"),
            ("%", r"\%"),
            ("&", r"\&"),
            ("#", r"\#"),
            ("_", r"\_"),
            ("{", r"\{"),
            ("}", r"\}"),
        ):
            out = out.replace(ch, repl)
        return out

    sku_tex = _escape_latex_text(top.sku)

    for c_key in res.selected_criteria:
        st_c = res.normalization_stats[c_key]
        label = st_c["label"]
        label_tex = _escape_latex_text(label)
        direction = st_c["direction"]
        raw_val = raw_value_map[c_key]
        min_v = st_c["min"]
        max_v = st_c["max"]
        rng = st_c["range"]
        n_val = top.normalized_values[c_key]
        w_dec = res.weights[c_key]
        w_pct = res.weights_pct[c_key]
        w_contrib = top.weighted_contributions[c_key]

        raw_s, min_s, max_s, rng_s = _fmt_num(raw_val), _fmt_num(min_v), _fmt_num(max_v), _fmt_num(rng)
        if st_c["zero_range"]:
            formula_str = f"Range = 0 (min = max = {min_s}) -> 0.000000"
            latex_line = rf"\text{{{label_tex}}}: \quad \max = \min = {min_s} \implies x' = 0.000000"
        elif direction == "benefit":
            num_s = _fmt_num(raw_val - min_v)
            formula_str = f"({raw_s} - {min_s}) / ({max_s} - {min_s}) = {num_s} / {rng_s} = {n_val:.6f}"
            latex_line = rf"\text{{{label_tex}}} \; (\text{{Benefit}}): \quad \frac{{{raw_s} - {min_s}}}{{{max_s} - {min_s}}} = \frac{{{num_s}}}{{{rng_s}}} = {n_val:.6f}"
        else:
            num_s = _fmt_num(max_v - raw_val)
            formula_str = f"({max_s} - {raw_s}) / ({max_s} - {min_s}) = {num_s} / {rng_s} = {n_val:.6f}"
            latex_line = rf"\text{{{label_tex}}} \; (\text{{Cost}}): \quad \frac{{{max_s} - {raw_s}}}{{{max_s} - {min_s}}} = \frac{{{num_s}}}{{{rng_s}}} = {n_val:.6f}"

        steps_rows.append({
            "Criterion": label,
            "Direction": direction.title(),
            "SKU Raw Value": raw_val,
            "Dataset Min": min_v,
            "Dataset Max": max_v,
            "Normalization Calculation": formula_str,
            "Normalized Value (x')": round(n_val, 6),
            "Weight (w)": f"{w_pct:.1f}% ({w_dec:.2f})",
            "Weighted Contribution (w × x')": round(w_contrib, 6),
        })
        plain_norm_lines.append(f"    - {label} ({direction}): {formula_str}")
        plain_weight_lines.append(f"    - {label}: {w_dec:.2f} * {n_val:.6f} = {w_contrib:.6f}")
        latex_norm_lines.append(latex_line)
        sum_terms_latex.append(f"({w_dec:.2f} \\times {n_val:.6f})")
        sum_terms_plain.append(f"{w_contrib:.6f}")

    if res.threshold_method == "score":
        threshold_explanation = (
            f"Since Weighted Score ({top.weighted_score:.6f}) >= Class A threshold ({res.class_a_threshold:.2f}), "
            f"{top.sku} is classified as Class {top.abc_class} (Rank #{top.rank} of {res.total_items})."
        )
    elif res.threshold_method == "cumulative_score_pct":
        threshold_explanation = (
            f"Cumulative weighted score share is {top.cumulative_score_pct:.2f}% (Class A cutoff <= {res.class_a_threshold:.1f}%), "
            f"assigning {top.sku} to Class {top.abc_class} (Rank #{top.rank} of {res.total_items})."
        )
    else:
        threshold_explanation = (
            f"Rank #{top.rank} of {res.total_items} falls within the top {res.class_a_threshold:.1f}% SKU percentile, "
            f"assigning {top.sku} to Class {top.abc_class}."
        )

    adu_latex = rf"\text{{ADU}}_{{\text{{{sku_tex}}}}} = {top.annual_demand:,.0f} \times \${top.unit_cost:,.2f} = \${top.annual_dollar_usage:,.2f}"
    weighted_sum_latex = (
        rf"S_{{\text{{{sku_tex}}}}} = "
        + " + ".join(sum_terms_latex)
        + f" = {top.weighted_score:.6f}"
    )

    plain_text = (
        f"Step-by-Step Worked Calculation for Highest-Priority SKU ({top.sku}, Rank #{top.rank}):\n"
        f"  Step 1 — Annual Dollar Usage:\n"
        f"    ADU = {top.annual_demand:,.0f} units/yr * ${top.unit_cost:,.2f}/unit = ${top.annual_dollar_usage:,.2f}\n"
        f"  Step 2 — Min-Max Normalization (Actual Dataset Min/Max):\n"
        + "\n".join(plain_norm_lines) + "\n"
        f"  Step 3 — Weighted Score Summation:\n"
        + "\n".join(plain_weight_lines) + "\n"
        f"    Total Weighted Score = {' + '.join(sum_terms_plain)} = {top.weighted_score:.6f}\n"
        f"  Step 4 — ABC Classification Assignment:\n"
        f"    {threshold_explanation}"
    )

    md_table_lines = [
        "| Criterion | Direction | Raw Value | Min | Max | Normalized (x') | Weight | Weighted Contribution |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in steps_rows:
        norm_val_num = r["Normalized Value (x')"]
        w_contrib_num = r["Weighted Contribution (w × x')"]
        md_table_lines.append(
            f"| {r['Criterion']} | {r['Direction']} | {_fmt_num(r['SKU Raw Value'])} | {_fmt_num(r['Dataset Min'])} | "
            f"{_fmt_num(r['Dataset Max'])} | {norm_val_num:.6f} | {r['Weight (w)']} | {w_contrib_num:.6f} |"
        )

    markdown_text = (
        f"## Step-by-Step Numerical Calculation for Highest-Priority SKU ({top.sku})\n\n"
        f"1. **Annual Dollar Usage:** `{top.annual_demand:,.0f} units × ${top.unit_cost:,.2f} = ${top.annual_dollar_usage:,.2f}`\n"
        f"2. **Min-Max Normalization & Weighted Score Breakdown:**\n\n"
        + "\n".join(md_table_lines) + "\n\n"
        f"3. **Total Weighted Score:** `{' + '.join(sum_terms_plain)} = {top.weighted_score:.6f}`\n"
        f"4. **Final Classification:** {threshold_explanation}"
    )

    return {
        "sku": top.sku,
        "rank": top.rank,
        "abc_class": top.abc_class,
        "annual_demand": top.annual_demand,
        "unit_cost": top.unit_cost,
        "annual_dollar_usage": top.annual_dollar_usage,
        "weighted_score": top.weighted_score,
        "rows": steps_rows,
        "adu_latex": adu_latex,
        "norm_latex_list": latex_norm_lines,
        "weighted_sum_latex": weighted_sum_latex,
        "threshold_explanation": threshold_explanation,
        "plain_text": plain_text,
        "markdown": markdown_text,
    }


def generate_multicriteria_managerial_insights(res: MulticriteriaABCResult) -> List[str]:
    """
    Generates SKU-specific risk assessments, business justifications, and clearly labeled
    inventory management recommendations (explicitly distinguishing heuristic service-level
    management recommendations from mathematically optimized service levels).
    """
    items = res.items
    cnt_a = res.class_summary["A"]["count"]
    cnt_b = res.class_summary["B"]["count"]
    cnt_c = res.class_summary["C"]["count"]
    pct_adu_a = res.class_summary["A"]["pct_dollar_usage"]
    pct_adu_b = res.class_summary["B"]["pct_dollar_usage"]
    pct_adu_c = res.class_summary["C"]["pct_dollar_usage"]

    class_a_skus = ", ".join([it.sku for it in items if it.abc_class == "A"]) or "None"
    class_b_skus = ", ".join([it.sku for it in items if it.abc_class == "B"]) or "None"
    class_c_skus = ", ".join([it.sku for it in items if it.abc_class == "C"]) or "None"

    # Identify key SKU-specific operational & financial risk drivers dynamically
    top_adu_sku = max(items, key=lambda x: x.annual_dollar_usage)
    top_lt_sku = max(items, key=lambda x: x.lead_time)
    top_crit_sku = max(items, key=lambda x: x.item_criticality)
    top_var_sku = max(items, key=lambda x: x.demand_variability)

    adu_share_top = (top_adu_sku.annual_dollar_usage / res.total_annual_dollar_usage * 100.0) if res.total_annual_dollar_usage > 0 else 0.0

    insights: List[str] = [
        (
            f"**Portfolio Financial Concentration & Business Justification:** Class A represents {cnt_a} of {res.total_items} SKUs "
            f"({res.class_summary['A']['pct_items']:.1f}%) while driving **${res.class_summary['A']['total_dollar_usage']:,.2f} ({pct_adu_a:.1f}%)** "
            f"of Total Annual Dollar Usage (${res.total_annual_dollar_usage:,.2f}). Concentrating planning labor and working-capital controls "
            f"on Class A ({class_a_skus}) maximizes ROI while preventing over-management of the {cnt_c} Class C items ({pct_adu_c:.1f}% ADU)."
        ),
        (
            f"**SKU-Specific Financial Exposure Risk — `{top_adu_sku.sku}` (Rank #{top_adu_sku.rank}, Class {top_adu_sku.abc_class}):** "
            f"Generates the highest Annual Dollar Usage at **${top_adu_sku.annual_dollar_usage:,.2f} ({adu_share_top:.1f}% of portfolio spend; "
            f"{top_adu_sku.annual_demand:,.0f} units × ${top_adu_sku.unit_cost:,.2f})** with Lead Time {top_adu_sku.lead_time:g} days and Criticality {top_adu_sku.item_criticality:g}. "
            f"Stockouts directly threaten revenue, while excess inventory ties up disproportionate working capital; prioritize tight EOQ lot sizing and weekly cycle audits."
        ),
        (
            f"**SKU-Specific Supply & Volatility Risk — `{top_lt_sku.sku}` (Class {top_lt_sku.abc_class}) & `{top_var_sku.sku}` (Class {top_var_sku.abc_class}):** "
            f"`{top_lt_sku.sku}` carries the longest supplier lead time (**{top_lt_sku.lead_time:g} days**, Criticality {top_lt_sku.item_criticality:g}), "
            f"while `{top_var_sku.sku}` exhibits the highest demand variability (**{top_var_sku.demand_variability:.2f}**). "
            f"Because lead-time uncertainty and demand volatility compound stockout exposure, negotiate supplier lead-time SLAs, dual-sourcing options, or safety-stock buffers using the Safety Stock & Reorder Point module."
        ),
        (
            f"**SKU-Specific Operational Criticality Risk — `{top_crit_sku.sku}` (Rank #{top_crit_sku.rank}, Class {top_crit_sku.abc_class}):** "
            f"Holds the highest criticality rating (**{top_crit_sku.item_criticality:g}**, ADU ${top_crit_sku.annual_dollar_usage:,.2f}, Lead Time {top_crit_sku.lead_time:g} days). "
            f"A stockout on a high-criticality component risks downstream production stoppages or customer SLA penalties beyond direct unit margin loss."
        ),
        (
            f"**Class A Control Policy ({cnt_a} SKUs — {class_a_skus}):** Implement continuous review `(s, Q)`, weekly cycle counting (target >=99.5% inventory record accuracy), "
            f"and active supplier OTIF tracking. *Suggested Cycle Service Level: 95%–99% (Management Recommendation — policy guideline, not a mathematically optimized service level; "
            f"run the Safety Stock & Reorder Point model for formal SKU-level optimization).*"
        ),
        (
            f"**Class B Control Policy ({cnt_b} SKUs — {class_b_skus}; {pct_adu_b:.1f}% ADU):** Use periodic review `(R, S)` or automated reorder-point replenishment with monthly/quarterly cycle counts. "
            f"Monitor elevated-risk Class B SKUs (such as high-lead-time or high-variability items) for potential reclassification. "
            f"*Suggested Cycle Service Level: 90%–95% (Management Recommendation — heuristic guideline, not an optimized service level).*"
        ),
        (
            f"**Class C Control Policy ({cnt_c} SKUs — {class_c_skus}; {pct_adu_c:.1f}% ADU):** Streamline replenishment via two-bin, min-max, or bulk ordering with semi-annual audits to minimize administrative ordering overhead. "
            f"*Suggested Cycle Service Level: 85%–90% (Management Recommendation — heuristic guideline, not an optimized service level).*"
        ),
    ]
    return insights


class InventoryDecisionAgent:
    """
    Intelligent Supply Chain Inventory Decision Agent.
    Orchestrates the end-to-end pipeline:
    Customer Question → Identify Model → Extract Inputs → Select Python Tool → Calculate → Verify → Explain
    """

    def __init__(self):
        # Keyword and heuristic profiles for model classification
        self.model_keywords = {
            InventoryModelType.QUANTITY_DISCOUNT: [
                r"discount", r"price\s*tiers?", r"pricing\s*tiers?", r"tiered\s*pric(?:ing|es?)",
                r"volume\s*(?:discount|pric(?:ing|es?))", r"bulk\s*(?:discount|pric(?:ing|es?))?",
                r"price\s*breaks?", r"quantity\s*breaks?", r"break\s*points?",
                r"tiers?", r"price\s*schedule", r"pricing\s*schedule", r"schedule",
                r"all[\s-]units", r"brackets?"
            ],
            InventoryModelType.FIXED_PERIOD_REVIEW: [
                r"fixed[\s-]period", r"periodic\s*review", r"review\s*period", r"order-up-to",
                r"base[\s-]stock", r"every\s*\d+\s*(?:day|week|month)", r"protection\s*interval",
                r"periodic", r"on[\s-]order", r"on[\s-]hand", r"inventory\s*position"
            ],
            InventoryModelType.NEWSVENDOR: [
                r"newsvendor", r"newsboy", r"single[\s-]period", r"salvage", r"leftover",
                r"perishable", r"seasonal", r"critical\s*fractile", r"critical\s*ratio",
                r"cost\s*of\s*underage", r"cost\s*of\s*overage", r"underage\s*cost", r"overage\s*cost",
                r"excess\s*cost", r"clearance", r"scrap\s*value", r"unmet\s*demand\s*penalty", r"holiday"
            ],
            InventoryModelType.SAFETY_STOCK_ROP: [
                r"safety\s*stock", r"reorder\s*point", r"rop", r"service\s*level", r"lead\s*time\s*demand",
                r"std\s*dev", r"standard\s*deviation", r"stockout", r"continuous\s*review", r"csl",
                r"lead\s*time\s*uncertainty", r"cycle\s*service\s*level"
            ],
            InventoryModelType.EOQ: [
                r"\beoq\b", r"economic\s*order\s*quantity", r"holding\s*cost", r"ordering\s*cost",
                r"order\s*cost", r"setup\s*cost", r"setup\s*expense", r"cost\s*per\s*order",
                r"cost\s*of\s*placing\s*an\s*order", r"ordering/setup\s*cost", r"batch\s*size",
                r"optimal\s*order\s*(?:quantity|size)", r"annual\s*demand"
            ],
            InventoryModelType.MULTICRITERIA_CLASSIFICATION: [
                r"multicriteria", r"multi[\s-]criteria", r"\babc\b", r"abc\s*classification",
                r"abc\s*(?:analysis|categories|classes|tiers)",
                r"inventory\s*classification", r"classify\s*(?:the\s*|my\s*)?(?:uploaded\s*)?(?:skus?|items?|inventory|dataset|data|csv|file)",
                r"rank\s*(?:the\s*|my\s*)?(?:uploaded\s*)?(?:skus?|items?|inventory)",
                r"uploaded\s*(?:csv|file|data|dataset|inventory|skus?|items?)",
                r"annual\s*dollar\s*usage", r"item\s*criticality", r"demand\s*variability",
                r"min[\s-]max", r"weighted\s*(?:inventory\s*)?score", r"prioritize\s*(?:the\s*|my\s*)?(?:uploaded\s*)?(?:skus?|items?|inventory)",
                r"\bsku[\s-]*[a-z0-9]+"
            ],
            InventoryModelType.SALES_HITS_ABCD: [
                r"\babcd\b", r"sales\s*(?:and|&|/)\s*hits", r"hits\s*class", r"sales\s*class",
                r"class\s*d\b", r"composite\s*score", r"composite\s*rank", r"205[\s-]*item",
                r"top\s*5\s*(?:items|by\s*sales)", r"item\s*(?:number\s*)?#?\d{3,6}"
            ]
        }

    # =================================================================
    # Step 1: Identify Model
    # =================================================================

    def identify_model(
        self,
        question: str,
        has_uploaded_items: bool = False,
        has_sales_hits_data: bool = False,
    ) -> ModelIdentificationResult:
        """
        Classifies the user question into one of the 7 inventory models.
        Uses multi-pattern semantic scoring and context disambiguation.
        """
        q_clean = self._clean_text(question)
        q_lower = q_clean.lower()
        scores: Dict[InventoryModelType, float] = {m: 0.0 for m in InventoryModelType}

        for model, patterns in self.model_keywords.items():
            for pat in patterns:
                matches = re.findall(pat, q_lower)
                if matches:
                    scores[model] += len(matches) * 2.0

        # Structural multi-tier pricing detection (works even when the phrase "quantity discount" is absent)
        detected_pricing_tiers = self._parse_pricing_tiers(q_clean)
        has_tiered_pricing_structure = len(detected_pricing_tiers) >= 2

        # Explicit non-classification model markers (prevent hijacking EOQ/ROP/Discount/Periodic/Newsvendor)
        has_other_model_marker = bool(
            has_tiered_pricing_structure
            or re.search(
                r"\beoq\b|economic\s*order|quantity\s*discount|price\s*break|tiered\s*pric|newsvendor|salvage|review\s*period|reorder\s*point|safety\s*stock",
                q_lower,
            )
        )
        has_mcic_6col_marker = bool(re.search(
            r"annual\s*dollar\s*usage|item\s*criticality|demand\s*variability|min[\s-]max|\bsku[\s-]*[a-z0-9]+",
            q_lower,
        ))

        # Disambiguation logic:
        # 1. Sales & Hits ABCD classification (when explicitly referenced OR when Sales/Hits CSV is active in session)
        if re.search(r"\babcd\b|sales\s*(?:and|&|/)\s*hits|hits\s*class|sales\s*class|class\s*d\b|205[\s-]*item|top\s*5\s*(?:items|by\s*sales)", q_lower) and not has_mcic_6col_marker and not has_tiered_pricing_structure:
            scores[InventoryModelType.SALES_HITS_ABCD] += 14.0

        if has_sales_hits_data and not has_other_model_marker and not has_mcic_6col_marker:
            if re.search(r"uploaded|my\s*(?:csv|file|data|dataset|inventory|items?)|this\s*(?:csv|file|data|dataset|inventory)|classify|classification|multicriteria|multi[\s-]criteria|class\s*[abcd]\b|top\s*\d+|sales|hits|item\s*#?\d+|rank|summary|portfolio|recommendations?", q_lower):
                scores[InventoryModelType.SALES_HITS_ABCD] += 16.0

        # 2. 6-column Multicriteria ABC / criticality / annual dollar usage / SKU classification
        if re.search(r"multicriteria|multi[\s-]criteria|abc\s*(?:classification|analysis|classes|tiers)|\babc\b|item\s*criticality|annual\s*dollar\s*usage|classify\s*(?:the\s*|my\s*)?(?:uploaded\s*)?(?:skus?|items?|inventory|dataset|csv)|weighted\s*(?:inventory\s*)?score|rank\s*(?:the\s*|my\s*)?(?:uploaded\s*)?(?:skus?|items?|inventory)", q_lower) and not has_tiered_pricing_structure:
            if not (has_sales_hits_data and not has_mcic_6col_marker):
                scores[InventoryModelType.MULTICRITERIA_CLASSIFICATION] += 10.0

        # If an uploaded 6-column Multicriteria ABC dataset is active and user asks to analyze/classify/recommend on it
        if has_uploaded_items and not has_sales_hits_data and re.search(r"uploaded|my\s*(?:csv|file|data|dataset|inventory|skus?|items?)|this\s*(?:csv|file|data|dataset|inventory)|which\s*skus?|class\s*a\b|inventory\s*management\s*recommendations?", q_lower):
            if not has_other_model_marker:
                scores[InventoryModelType.MULTICRITERIA_CLASSIFICATION] += 10.0

        # 3. Quantity Discount prioritization (explicit phrases OR detected multiple unit prices + quantity breakpoints)
        if has_tiered_pricing_structure:
            scores[InventoryModelType.QUANTITY_DISCOUNT] += 25.0
        if re.search(r"discount|price\s*tiers?|pricing\s*tiers?|tiered\s*pric|price\s*breaks?|quantity\s*breaks?|\btiers?\b|\bbreak\s*points?\b|price\s*schedule|pricing\s*schedule|\bschedule\b|\bbrackets?\b", q_lower):
            scores[InventoryModelType.QUANTITY_DISCOUNT] += 7.0

        # If periodic review / review period appears, prioritize Fixed Period Review
        if re.search(r"review\s*period|review\s*interval|every\s*\d+\s*(?:weeks?|days?|months?)|order-up-to|base[\s-]stock", q_lower):
            scores[InventoryModelType.FIXED_PERIOD_REVIEW] += 6.0

        # If salvage / critical fractile / single period / leftover / underage / overage appears, prioritize Newsvendor
        if re.search(r"salvage|leftover|newsvendor|single[\s-]period|critical\s*fractile|perishable|underage|overage|excess\s*cost|shortage\s*cost", q_lower):
            scores[InventoryModelType.NEWSVENDOR] += 6.0

        # Safety stock vs EOQ
        if re.search(r"safety\s*stock|reorder\s*point|\brop\b", q_lower) and not re.search(r"review\s*period|review\s*interval|every\s*\d+\s*week", q_lower):
            scores[InventoryModelType.SAFETY_STOCK_ROP] += 6.0
        elif re.search(r"lead[\s-]time", q_lower) and not re.search(r"ordering\s*cost|order\s*cost|setup\s*cost|setup\s*expense|holding\s*cost|carrying\s*cost", q_lower):
            scores[InventoryModelType.SAFETY_STOCK_ROP] += 4.0

        # Select highest scoring model
        best_model = max(scores, key=scores.get)
        highest_score = scores[best_model]

        # Calculate confidence
        total_score = sum(scores.values())
        if total_score > 0:
            confidence = min(0.99, round(highest_score / (total_score + 1.0) + 0.35, 2))
        else:
            best_model = InventoryModelType.EOQ
            confidence = 0.50

        if best_model == InventoryModelType.QUANTITY_DISCOUNT and has_tiered_pricing_structure:
            tier_prices_str = ", ".join(f"${t['unit_price']:,.2f}" for t in detected_pricing_tiers)
            reasoning = (
                f"Detected {len(detected_pricing_tiers)} pricing tiers / quantity breakpoints "
                f"(unit prices: {tier_prices_str}); prioritized Quantity Discount Model over standard EOQ. "
                f"(Score: {highest_score:.1f}, Relative weight: {confidence*100:.0f}%)"
            )
        else:
            reasoning = (
                f"Question matched primary indicators for {best_model.value}. "
                f"(Score: {highest_score:.1f}, Relative weight: {confidence*100:.0f}%)"
            )

        return ModelIdentificationResult(
            selected_model=best_model,
            confidence=confidence,
            reasoning=reasoning,
            scores={k.value: round(v, 2) for k, v in scores.items()}
        )

    # =================================================================
    # Text Extraction Helpers
    # =================================================================

    @staticmethod
    def _clean_text(text: str) -> str:
        """Standardizes text formatting, commas, Unicode dashes/operators, and currency markers."""
        t = text
        # Normalize Unicode dashes/minus to ASCII hyphen
        t = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]", "-", t)
        # Normalize Unicode inequality symbols
        t = t.replace("\u2264", "<=").replace("\u2265", ">=")
        # Normalize commas inside numbers (e.g., 10,000 -> 10000, 1,000,000 -> 1000000)
        t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
        # Normalize slashed terminology so regex can match cleanly
        t = re.sub(r"ordering\s*/\s*setup\s*cost", "ordering/setup cost", t, flags=re.I)
        # Normalize dollar spacing: "$ 50" -> "$50"
        t = re.sub(r"\$\s+(\d+)", r"$\1", t)
        return t

    @classmethod
    def _extract_qty_bound(cls, clause: str) -> Optional[Tuple[float, Optional[float], Tuple[int, int]]]:
        """
        Extracts a quantity tier interval (min_qty, max_qty, span) from a single clause.
        Supports:
          - Explicit ranges: 1-499, 500 to 999, 500 through 999
          - Upper-bounded: < 500, <= 499, less than 500, fewer than 500, under 500, below 500, up to 499, at most 499
          - Lower-bounded: 1000+, 1000 or more, 1000 units or more, 1000 and above, >= 1000, at least 1000, > 999, over 999, more than 999, above 999
        """
        # 1. Explicit range: e.g., 1-499, 500 to 999, 500-999 units
        m_range = re.search(
            r"(?<![\$\d.])(\d+)\s*(?:-|to|through|thru)\s*(\d+)(?!\s*%)",
            clause,
            re.I,
        )
        if m_range:
            low = float(m_range.group(1))
            high = float(m_range.group(2))
            # Avoid matching currency ranges like "$11-$12" (handled by lookbehind) or invalid descending ranges
            if low <= high and high >= 2:
                return (max(1.0, low), high, m_range.span())

        # 2. Strict upper bound: < 500, less than 500, fewer than 500, under 500, below 500
        m_lt = re.search(
            r"(?:less\s+than|fewer\s+than|under|below|<(?!=))\s*(\d+)(?!\s*%)",
            clause,
            re.I,
        )
        if m_lt:
            bound = float(m_lt.group(1))
            if bound >= 2:
                return (1.0, max(1.0, bound - 1.0), m_lt.span())

        # 3. Inclusive upper bound: <= 499, up to 499, at most 499
        m_le = re.search(
            r"(?:up\s+to|at\s+most|<=)\s*(\d+)(?!\s*%)",
            clause,
            re.I,
        )
        if m_le:
            bound = float(m_le.group(1))
            if bound >= 1:
                return (1.0, bound, m_le.span())

        # 4. Inclusive lower bound (suffix): 1000+, 1000 or more, 1000 units or more, 1000 and above, 1000+ units
        m_ge_suf = re.search(
            r"(?<![\$\d.])(\d+)\s*(?:(?:units?|items?)\s*)?(?:\+|or\s+more|or\s+above|or\s+higher|and\s+above|and\s+over|and\s+up)",
            clause,
            re.I,
        )
        if m_ge_suf:
            low = float(m_ge_suf.group(1))
            if low >= 1:
                return (low, None, m_ge_suf.span())

        # 5. Inclusive lower bound (prefix): >= 1000, at least 1000, minimum of 1000
        m_ge_pre = re.search(
            r"(?:>=|at\s+least|minimum\s+of)\s*(\d+)(?!\s*%)",
            clause,
            re.I,
        )
        if m_ge_pre:
            low = float(m_ge_pre.group(1))
            if low >= 1:
                return (low, None, m_ge_pre.span())

        # 6. Strict lower bound: > 999, more than 999, greater than 999, over 999, above 999
        m_gt = re.search(
            r"(?:more\s+than|greater\s+than|over|above|>(?!=))\s*(\d+)(?!\s*%)",
            clause,
            re.I,
        )
        if m_gt:
            low = float(m_gt.group(1)) + 1.0
            if low >= 2:
                return (low, None, m_gt.span())

        return None

    @classmethod
    def _extract_clause_unit_price(cls, clause: str, qty_span: Optional[Tuple[int, int]] = None) -> Optional[float]:
        """
        Extracts a unit price from a single tier clause while ignoring non-tier cost parameters
        (ordering/setup/holding cost, demand) and the matched quantity range span.
        """
        work = clause
        if qty_span is not None:
            s, e = qty_span
            work = work[:s] + (" " * (e - s)) + work[e:]

        # Mask out non-tier financial terms if they appeared in the same clause
        work = re.sub(
            r"(?:ordering(?:/setup)?\s*cost|order\s*cost|setup\s*(?:cost|expense|fee)|cost\s*per\s*order|cost\s*of\s*placing\s*an?\s*order|holding\s*(?:cost|rate)|carrying\s*(?:cost|rate)|annual\s*demand)\s*(?:is|are|of|=|:)?\s*\$?\s*\d+(?:\.\d+)?%?",
            " ",
            work,
            flags=re.I,
        )

        # 1. Prefer explicit currency price ($12, $11.50, $11/unit)
        dollar_matches = list(re.finditer(r"\$\s*(\d+(?:\.\d+)?)", work))
        if dollar_matches:
            if qty_span is not None:
                # Choose the $ price closest to the quantity bound in the clause
                q_mid = (qty_span[0] + qty_span[1]) / 2.0
                best_m = min(dollar_matches, key=lambda m: abs(((m.start() + m.end()) / 2.0) - q_mid))
                return float(best_m.group(1))
            return float(dollar_matches[-1].group(1))

        # 2. Fallback when '$' is omitted inside a clause that already has a quantity bound
        if qty_span is not None:
            m_no_dollar = re.search(
                r"(?:unit\s*price|price\s*per\s*unit|price|cost|at|for|is|=|:)\s*(?:of\s*|is\s*)?(\d+(?:\.\d+)?)(?!\s*%|\s*units?\b)",
                work,
                re.I,
            )
            if m_no_dollar:
                return float(m_no_dollar.group(1))

        return None

    @classmethod
    def _parse_pricing_tiers(cls, text: str) -> List[Dict[str, Any]]:
        """
        Deterministically detects and parses quantity-breakpoint pricing tiers from natural language,
        whether or not the phrase 'quantity discount' is mentioned.
        Handles both (quantity -> price) and (price -> quantity) phrasings, ranges, inequalities
        (<, <=, under, less than, fewer than, up to, +, >=, at least, or more), and multi-line schedules.
        """
        # Guard against inline Multicriteria ABC SKU records
        if re.search(r"\bsku[\s-]*[a-z0-9]+", text, re.I) and re.search(r"criticality|variability|annual\s*dollar\s*usage", text, re.I):
            return []

        non_tier_param_pat = re.compile(
            r"\b(?:ordering(?:/setup)?\s*cost|order\s*cost|setup\s*(?:cost|expense|fee)|cost\s*per\s*order|"
            r"annual\s*demand|monthly\s*demand|weekly\s*demand|daily\s*demand|holding\s*(?:cost|rate)|carrying\s*(?:cost|rate))\b",
            re.I,
        )

        # Step 1: Split on strong delimiters (semicolons, newlines, pipes, sentence-ending periods)
        strong_chunks = [c.strip() for c in re.split(r"[;\n|]+|\.(?!\d)", text) if c and c.strip()]

        # Step 2: Sub-split each strong chunk on commas / 'and' (preserving 'and above', 'and over', 'and up')
        raw_clauses: List[str] = []
        for sc in strong_chunks:
            parts = [
                p.strip()
                for p in re.split(r",\s*(?:and\s+)?|\band\b(?!\s*(?:above|over|more|up|higher)\b)", sc, flags=re.I)
                if p and p.strip()
            ]
            # Merge adjacent complementary halves (e.g., "for 500-999 units, $11.50/unit" or "if < 500 units, price is $12")
            idx = 0
            while idx < len(parts):
                cur = parts[idx]
                cur_qty = cls._extract_qty_bound(cur)
                cur_price = cls._extract_clause_unit_price(cur, cur_qty[2] if cur_qty else None)

                if idx + 1 < len(parts):
                    nxt = parts[idx + 1]
                    nxt_qty = cls._extract_qty_bound(nxt)
                    nxt_price = cls._extract_clause_unit_price(nxt, nxt_qty[2] if nxt_qty else None)

                    # Merge (qty-only) + (price-only without non-tier cost words)
                    if cur_qty is not None and cur_price is None and nxt_qty is None and nxt_price is not None and not non_tier_param_pat.search(nxt):
                        raw_clauses.append(f"{cur}, {nxt}")
                        idx += 2
                        continue
                    # Merge (price-only without non-tier cost words) + (qty-only)
                    if cur_qty is None and cur_price is not None and not non_tier_param_pat.search(cur) and nxt_qty is not None and nxt_price is None:
                        raw_clauses.append(f"{cur}, {nxt}")
                        idx += 2
                        continue

                raw_clauses.append(cur)
                idx += 1

        # Step 3: Extract (min_qty, max_qty, unit_price) from each clause
        schedule: List[Dict[str, Any]] = []
        seen_keys = set()
        for cl in raw_clauses:
            q_info = cls._extract_qty_bound(cl)
            if q_info is None:
                continue
            min_q, max_q, q_span = q_info
            price = cls._extract_clause_unit_price(cl, q_span)
            if price is None or price <= 0:
                continue
            key = (min_q, max_q)
            if key not in seen_keys:
                seen_keys.add(key)
                schedule.append({
                    "min_qty": min_q,
                    "max_qty": max_q,
                    "unit_price": price,
                })

        # Step 4: Fallback for "base unit purchase price of $20 with price breaks at 500 ($18) and 1000 ($16)"
        if len(schedule) < 2:
            m_base = re.search(
                r"(?:base\s*price|unit\s*purchase\s*price|regular\s*price|standard\s*price)[^\$\d\n]*?\$?\s*(\d+(?:\.\d+)?)",
                text,
                re.I,
            )
            breaks = re.findall(
                r"(?:break|tier|threshold|at\s*least)\s*(\d+)\s*(?:units?)?[^\$\d\n]*?\$\s*(\d+(?:\.\d+)?)",
                text,
                re.I,
            )
            if m_base and breaks:
                base_p = float(m_base.group(1))
                fb_schedule: List[Dict[str, Any]] = [
                    {"min_qty": 1.0, "max_qty": max(1.0, float(breaks[0][0]) - 1.0), "unit_price": base_p}
                ]
                for i in range(len(breaks)):
                    min_q = float(breaks[i][0])
                    max_q = float(breaks[i + 1][0]) - 1.0 if i + 1 < len(breaks) else None
                    fb_schedule.append({"min_qty": min_q, "max_qty": max_q, "unit_price": float(breaks[i][1])})
                schedule = fb_schedule

        # Sort ascending by min_qty
        schedule.sort(key=lambda t: (t["min_qty"], t["max_qty"] if t["max_qty"] is not None else float("inf")))
        return schedule

    @classmethod
    def _extract_entity(
        cls,
        text: str,
        synonyms: List[str],
        is_percentage: bool = False,
        negative_lookahead: Optional[str] = None,
        forbidden_prefixes: Optional[List[str]] = None
    ) -> Optional[Tuple[float, str]]:
        """
        Searches the entire text in both forward and backward directions for any synonym pattern.
        Supports flexible linking words (averages, mean, stands at, etc.) and forbidden prefix checks.
        Returns (numeric_value, matched_synonym_text) or None.
        """
        t = text
        linking_words = r"(?:\b(?:is|are|of|averages?|amounting\s*to|totaling|total|equals?|at|average|mean|to|about|approx(?:imately)?|currently|stands\s*at)\b|[:=]|\s+)*"

        for syn in synonyms:
            # Pattern with negative lookahead if specified
            if negative_lookahead:
                guard = rf"(?!\s*{negative_lookahead})"
            else:
                guard = ""

            if is_percentage:
                # 1. Forward percentage: syn is 20%, syn of 0.20, syn are 20%
                fp = rf"(?:{syn}){guard}\s*{linking_words}\s*(\d+(?:\.\d+)?)\s*%"
                m = re.search(fp, t, re.I)
                if m:
                    if forbidden_prefixes:
                        prefix = t[max(0, m.start() - 25):m.start()].lower()
                        if any(bad in prefix for bad in forbidden_prefixes):
                            continue
                    return (float(m.group(1)) / 100.0, syn)

                fp_dec = rf"(?:{syn}){guard}\s*{linking_words}\s*(0\.\d+)"
                m_dec = re.search(fp_dec, t, re.I)
                if m_dec:
                    if forbidden_prefixes:
                        prefix = t[max(0, m_dec.start() - 25):m_dec.start()].lower()
                        if any(bad in prefix for bad in forbidden_prefixes):
                            continue
                    return (float(m_dec.group(1)), syn)

                # 2. Backward percentage: 20% syn
                bp = rf"(\d+(?:\.\d+)?)\s*%\s*(?:of\s*)?(?:{syn}){guard}"
                m_b = re.search(bp, t, re.I)
                if m_b:
                    if forbidden_prefixes:
                        prefix = t[max(0, m_b.start() - 25):m_b.start()].lower()
                        if any(bad in prefix for bad in forbidden_prefixes):
                            continue
                    return (float(m_b.group(1)) / 100.0, syn)

            else:
                # 1. Forward: syn is $50, syn are 5 units, syn of 50 units, syn = 50, syn: average 50
                fp = rf"(?:{syn}){guard}\s*{linking_words}\s*\$?\s*(\d+(?:\.\d+)?)"
                m = re.search(fp, t, re.I)
                if m:
                    if forbidden_prefixes:
                        prefix = t[max(0, m.start() - 25):m.start()].lower()
                        if any(bad in prefix for bad in forbidden_prefixes):
                            continue
                    return (float(m.group(1)), syn)

                # 2. Backward: $50 syn, 50 units syn, 5 days syn, 5 units on backorder
                bp = rf"\$?\s*(\d+(?:\.\d+)?)\s*(?:units?|items?|orders?|days?|weeks?|months?|dollars?|USD)?\s*(?:of|per|for|in|on)?\s*(?:{syn}){guard}"
                m_b = re.search(bp, t, re.I)
                if m_b:
                    if forbidden_prefixes:
                        prefix = t[max(0, m_b.start() - 25):m_b.start()].lower()
                        if any(bad in prefix for bad in forbidden_prefixes):
                            continue
                    return (float(m_b.group(1)), syn)

        return None

    # =================================================================
    # Step 2: Extract Inputs
    # =================================================================

    def extract_inputs(
        self,
        question: str,
        model_type: InventoryModelType,
        uploaded_items: Optional[List[Dict[str, Any]]] = None,
        uploaded_sales_hits_df: Optional[Any] = None,
    ) -> InputExtractionResult:
        """
        Examines the entire question before declaring any information missing.
        Recognizes common supply chain terminology, synonyms, and domain specifications.
        """
        q = self._clean_text(question)
        extracted: Dict[str, Any] = {}
        missing: List[str] = []
        assumptions: List[str] = []
        raw_matches: Dict[str, Any] = {}

        # -------------------------------------------------------------
        # 1. Economic Order Quantity (EOQ)
        # -------------------------------------------------------------
        if model_type == InventoryModelType.EOQ:
            # 1.1 Ordering Cost (treat all 7 user-specified synonyms + standard abbreviations as ordering cost)
            ordering_cost_synonyms = [
                r"ordering/setup\s*cost",
                r"ordering\s*cost",
                r"order\s*cost",
                r"setup\s*cost",
                r"setup\s*expense",
                r"cost\s*per\s*order",
                r"cost\s*of\s*placing\s*an\s*order",
                r"cost\s*of\s*placing\s*order",
                r"cost\s*to\s*place\s*an\s*order",
                r"cost\s*to\s*place\s*order",
                r"cost\s*of\s*an\s*order",
                r"order\s*placement\s*cost",
                r"setup\s*charge",
                r"order\s*charge",
                r"ordering\s*charge",
                r"setup\s*fee",
                r"order\s*fee",
                r"order\s*expense",
                r"\bS\b"
            ]
            ord_res = self._extract_entity(q, ordering_cost_synonyms)
            if ord_res:
                extracted["ordering_cost"] = ord_res[0]
                raw_matches["ordering_cost"] = ord_res[1]

            # 1.2 Demand (daily, weekly, monthly, or annual)
            demand_synonyms = [
                r"annual\s*demand",
                r"yearly\s*demand",
                r"monthly\s*demand",
                r"weekly\s*demand",
                r"daily\s*demand",
                r"annual\s*usage",
                r"monthly\s*usage",
                r"weekly\s*usage",
                r"daily\s*usage",
                r"annual\s*requirement",
                r"annual\s*sales",
                r"demand\s*per\s*(?:year|month|week|day)",
                r"demand\s*(?:is|of|averages|amounts\s*to)?",
                r"sells?\s*\d+\s*units",
                r"uses?\s*\d+\s*units",
                r"\bD\b"
            ]
            dem_res = self._extract_entity(q, demand_synonyms)
            if dem_res:
                extracted["annual_demand"] = dem_res[0]
                raw_matches["annual_demand"] = dem_res[1]
            else:
                # Direct regex for "sells 12000 units"
                m_sell = re.search(r"(?:sells?|uses?)\s*(\d+(?:\.\d+)?)\s*units", q, re.I)
                if m_sell:
                    extracted["annual_demand"] = float(m_sell.group(1))
                    raw_matches["annual_demand"] = "sells X units"

            # Detect demand time period (daily / weekly / monthly / annual)
            demand_period = "annual"
            if re.search(r"(?:\bdaily\s+(?:demand|usage|sales)|\bdemand\b[^.\n,;]*?\b(?:per\s+day|/\s*day|daily)\b|units\s*(?:per\s+day|/\s*day))", q, re.I):
                demand_period = "daily"
            elif re.search(r"(?:\bweekly\s+(?:demand|usage|sales)|\bdemand\b[^.\n,;]*?\b(?:per\s+week|/\s*week|weekly)\b|units\s*(?:per\s+week|/\s*week))", q, re.I):
                demand_period = "weekly"
            elif re.search(r"(?:\bmonthly\s+(?:demand|usage|sales)|\bdemand\b[^.\n,;]*?\b(?:per\s+month|/\s*month|monthly)\b|units\s*(?:per\s+month|/\s*month))", q, re.I):
                demand_period = "monthly"
            extracted["demand_period"] = demand_period
            if demand_period != "annual":
                assumptions.append(f"Detected {demand_period} demand; will convert to annual units for EOQ.")

            # 1.3 Percentage Holding Cost / Rate
            holding_rate_synonyms = [
                r"percentage\s*holding\s*cost",
                r"holding\s*cost\s*rate",
                r"holding\s*rate",
                r"carrying\s*cost\s*rate",
                r"carrying\s*rate",
                r"annual\s*holding\s*rate",
                r"cost\s*of\s*capital\s*rate",
                r"cost\s*of\s*capital",
                r"holding\s*percentage",
                r"carrying\s*percentage",
                r"\bh\b"
            ]
            hr_res = self._extract_entity(q, holding_rate_synonyms, is_percentage=True)
            if hr_res:
                extracted["holding_cost_rate"] = hr_res[0]
                raw_matches["holding_cost_rate"] = hr_res[1]
            else:
                # Generic pattern: "holding cost is 20%" or "20% holding cost"
                m_generic_pct = re.search(r"(?:holding|carrying)[^\d\n]*?(\d+(?:\.\d+)?)\s*%", q, re.I)
                if not m_generic_pct:
                    m_generic_pct = re.search(r"(\d+(?:\.\d+)?)\s*%[^\d\n]*?(?:holding|carrying)", q, re.I)
                if m_generic_pct:
                    extracted["holding_cost_rate"] = float(m_generic_pct.group(1)) / 100.0
                    raw_matches["holding_cost_rate"] = "holding cost percentage"

            # 1.4 Fixed Holding Cost ($/unit/year)
            holding_cost_synonyms = [
                r"fixed\s*holding\s*cost",
                r"holding\s*cost\s*per\s*unit",
                r"carrying\s*cost\s*per\s*unit",
                r"holding\s*cost",
                r"carrying\s*cost",
                r"storage\s*cost",
                r"holding\s*expense",
                r"carrying\s*expense",
                r"cost\s*of\s*holding",
                r"cost\s*to\s*carry",
                r"holding\s*charge",
                r"inventory\s*carrying\s*cost",
                r"\bH\b"
            ]
            # Guard against percentage
            hc_res = self._extract_entity(q, holding_cost_synonyms, is_percentage=False, negative_lookahead=r"[^\$0-9\n]*?\d+\s*%")
            if hc_res:
                # Check if it was actually a percentage mistakenly parsed
                m_chk_pct = re.search(rf"{hc_res[1]}[^\d\n]*?(\d+(?:\.\d+)?)\s*%", q, re.I)
                if not m_chk_pct:
                    extracted["holding_cost_per_unit"] = hc_res[0]
                    raw_matches["holding_cost_per_unit"] = hc_res[1]

            # 1.5 Unit Cost / Unit Purchase Price
            unit_cost_synonyms = [
                r"unit\s*purchase\s*price",
                r"unit\s*cost",
                r"purchase\s*price",
                r"purchase\s*cost",
                r"item\s*cost",
                r"item\s*price",
                r"cost\s*per\s*unit",
                r"price\s*per\s*unit",
                r"wholesale\s*price",
                r"acquisition\s*cost",
                r"\bC\b"
            ]
            uc_res = self._extract_entity(q, unit_cost_synonyms)
            if uc_res:
                extracted["unit_cost"] = uc_res[0]
                raw_matches["unit_cost"] = uc_res[1]

            # 1.6 Lead Time & Working Days
            lt_synonyms = [r"lead\s*time", r"delivery\s*lead\s*time", r"replenishment\s*lead\s*time", r"delivery\s*time", r"\bL\b"]
            lt_res = self._extract_entity(q, lt_synonyms)
            if lt_res:
                lt_val = lt_res[0]
                # Check if weeks mentioned
                if re.search(rf"{lt_res[1]}[^\d\n]*?{lt_val}\s*weeks?", q, re.I):
                    lt_val *= 7.0
                extracted["lead_time_days"] = lt_val

            m_wd = re.search(r"(?:working\s*days|days\s*per\s*year|work\s*days)\s*(?:is|of|:|=)?\s*(\d+)", q, re.I)
            extracted["work_days"] = float(m_wd.group(1)) if m_wd else 365.0

            # Detect holding cost time period (daily / weekly / monthly / annual)
            holding_period = "annual"
            if re.search(r"(?:\bdaily\s+(?:holding|carrying)|(?:holding|carrying)[^.\n,;]*?\b(?:per\s+day|/\s*day|daily)\b)", q, re.I):
                holding_period = "daily"
            elif re.search(r"(?:\bweekly\s+(?:holding|carrying)|(?:holding|carrying)[^.\n,;]*?\b(?:per\s+week|/\s*week|weekly)\b)", q, re.I):
                holding_period = "weekly"
            elif re.search(r"(?:\bmonthly\s+(?:holding|carrying)|(?:holding|carrying)[^.\n,;]*?\b(?:per\s+month|/\s*month|monthly)\b)", q, re.I):
                holding_period = "monthly"
            extracted["holding_cost_period"] = holding_period
            if holding_period != "annual":
                assumptions.append(f"Detected {holding_period} holding cost; will convert to annual $/unit/year for EOQ.")

            # Resolution of holding cost (fixed vs percentage * unit_cost)
            if "holding_cost_per_unit" not in extracted:
                if "holding_cost_rate" in extracted and "unit_cost" in extracted:
                    extracted["holding_cost_per_unit"] = extracted["holding_cost_rate"] * extracted["unit_cost"]
                    assumptions.append(
                        f"Calculated holding cost H = {extracted['holding_cost_rate']*100:.1f}% * ${extracted['unit_cost']:.2f} = ${extracted['holding_cost_per_unit']:.2f}/unit/yr"
                    )
                elif "holding_cost_rate" in extracted:
                    missing.append("unit_cost (required to convert percentage holding cost into $/unit/year)")
                else:
                    missing.append("holding_cost_per_unit (or percentage holding cost + unit purchase price)")

            if "annual_demand" not in extracted:
                missing.append("annual_demand")
            if "ordering_cost" not in extracted:
                missing.append("ordering_cost (or setup cost/expense, cost per order, cost of placing an order)")

        # -------------------------------------------------------------
        # 2. Quantity Discount Model
        # -------------------------------------------------------------
        elif model_type == InventoryModelType.QUANTITY_DISCOUNT:
            # 2.1 Demand (annual, monthly, weekly, or daily)
            dem_res = self._extract_entity(q, [
                r"annual\s*demand", r"yearly\s*demand", r"monthly\s*demand",
                r"weekly\s*demand", r"daily\s*demand", r"annual\s*usage",
                r"annual\s*requirement", r"annual\s*sales",
                r"demand\s*per\s*(?:year|month|week|day)",
                r"demand\s*(?:is|of|averages|amounts\s*to)?", r"\bD\b"
            ])
            raw_demand_val: Optional[float] = None
            if dem_res:
                raw_demand_val = dem_res[0]
                raw_matches["annual_demand"] = dem_res[1]
            else:
                m_sell = re.search(r"(?:sells?|uses?|needs?|requires?)\s*(\d+(?:\.\d+)?)\s*units", q, re.I)
                if m_sell:
                    raw_demand_val = float(m_sell.group(1))
                    raw_matches["annual_demand"] = "sells/uses X units"

            if raw_demand_val is not None:
                if re.search(r"(?:\bdaily\s+(?:demand|usage|sales)|\bdemand\b[^.\n,;]*?\b(?:per\s+day|/\s*day|daily)\b|units\s*(?:per\s+day|/\s*day))", q, re.I):
                    extracted["annual_demand"] = raw_demand_val * 365.0
                    assumptions.append(f"Converted daily demand ({raw_demand_val:,.2f} units/day) to annual demand D = {extracted['annual_demand']:,.2f} units/year.")
                elif re.search(r"(?:\bweekly\s+(?:demand|usage|sales)|\bdemand\b[^.\n,;]*?\b(?:per\s+week|/\s*week|weekly)\b|units\s*(?:per\s+week|/\s*week))", q, re.I):
                    extracted["annual_demand"] = raw_demand_val * 52.0
                    assumptions.append(f"Converted weekly demand ({raw_demand_val:,.2f} units/week) to annual demand D = {extracted['annual_demand']:,.2f} units/year.")
                elif re.search(r"(?:\bmonthly\s+(?:demand|usage|sales)|\bdemand\b[^.\n,;]*?\b(?:per\s+month|/\s*month|monthly)\b|units\s*(?:per\s+month|/\s*month))", q, re.I):
                    extracted["annual_demand"] = raw_demand_val * 12.0
                    assumptions.append(f"Converted monthly demand ({raw_demand_val:,.2f} units/month) to annual demand D = {extracted['annual_demand']:,.2f} units/year.")
                else:
                    extracted["annual_demand"] = raw_demand_val
            else:
                missing.append("annual_demand")

            # 2.2 Ordering Cost (all synonyms)
            ord_res = self._extract_entity(q, [
                r"ordering/setup\s*cost", r"ordering\s*cost", r"order\s*cost", r"setup\s*cost",
                r"setup\s*expense", r"cost\s*per\s*order", r"cost\s*of\s*placing\s*an\s*order",
                r"cost\s*of\s*placing\s*order", r"cost\s*to\s*place\s*an\s*order",
                r"order\s*placement\s*cost", r"ordering\s*charge", r"order\s*fee", r"\bS\b"
            ])
            if ord_res:
                extracted["ordering_cost"] = ord_res[0]
                raw_matches["ordering_cost"] = ord_res[1]
            else:
                missing.append("ordering_cost (or setup cost/expense, cost per order)")

            # 2.3 Percentage Holding Cost vs Fixed Holding Cost
            hr_res = self._extract_entity(q, [
                r"percentage\s*holding\s*cost", r"holding\s*cost\s*rate", r"holding\s*rate",
                r"carrying\s*cost\s*rate", r"carrying\s*rate", r"annual\s*holding\s*rate",
                r"annual\s*holding\s*cost", r"annual\s*carrying\s*cost",
                r"holding\s*cost", r"carrying\s*cost", r"holding\s*percentage",
                r"carrying\s*percentage", r"\bI\b", r"\bh\b"
            ], is_percentage=True)

            if hr_res:
                extracted["holding_cost_rate"] = hr_res[0]
                raw_matches["holding_cost_rate"] = hr_res[1]
            else:
                # Generic fallbacks: "holding cost is 20% of unit price", "20% of item price", "20% holding cost"
                m_pct_hc = re.search(r"(?:holding|carrying)[^.\n;]*?(\d+(?:\.\d+)?)\s*%", q, re.I)
                if not m_pct_hc:
                    m_pct_hc = re.search(
                        r"(\d+(?:\.\d+)?)\s*%\s*(?:of\s*(?:the\s*)?(?:unit\s*|item\s*|purchase\s*)?(?:price|cost)|(?:annual\s*)?(?:holding|carrying))",
                        q,
                        re.I,
                    )
                if m_pct_hc:
                    extracted["holding_cost_rate"] = float(m_pct_hc.group(1)) / 100.0
                    raw_matches["holding_cost_rate"] = "holding cost percentage"

            if "holding_cost_rate" not in extracted:
                hc_res = self._extract_entity(q, [
                    r"fixed\s*holding\s*cost", r"holding\s*cost\s*per\s*unit",
                    r"carrying\s*cost\s*per\s*unit", r"fixed\s*carrying\s*cost",
                    r"holding\s*cost", r"carrying\s*cost"
                ], is_percentage=False, negative_lookahead=r"[^\$0-9\n]*?\d+(?:\.\d+)?\s*%")
                if hc_res:
                    m_chk_pct = re.search(rf"{hc_res[1]}[^.\n;]*?(\d+(?:\.\d+)?)\s*%", q, re.I)
                    if not m_chk_pct:
                        extracted["fixed_holding_cost"] = hc_res[0]
                        raw_matches["fixed_holding_cost"] = hc_res[1]

            if "holding_cost_rate" not in extracted and "fixed_holding_cost" not in extracted:
                extracted["holding_cost_rate"] = 0.20
                assumptions.append("Percentage holding cost not explicitly specified; assumed 20% (0.20) of unit price.")

            # 2.4 Parse Pricing Tiers / Quantity Breakpoints (handles any ordering & phrasings)
            schedule = self._parse_pricing_tiers(q)
            if schedule:
                extracted["discount_schedule"] = schedule
                raw_matches["discount_schedule"] = f"Extracted {len(schedule)} pricing tiers"
            else:
                missing.append("discount_schedule (quantity breaks and unit prices for each tier)")

        # -------------------------------------------------------------
        # 3. Safety Stock & Reorder Point (Continuous Review)
        # -------------------------------------------------------------
        elif model_type == InventoryModelType.SAFETY_STOCK_ROP:
            # 3.1 Global direct search for explicit composite terms first
            lts_synonyms = [
                r"lead[\s-]time\s*standard\s*deviation",
                r"lead[\s-]time\s*std\s*dev",
                r"lead[\s-]time\s*sigma",
                r"standard\s*deviation\s*(?:of|in)\s*lead[\s-]time",
                r"std\s*dev\s*(?:of|in)\s*lead[\s-]time",
                r"variability\s*in\s*lead[\s-]time",
                r"lead[\s-]time\s*variability",
                r"sigma_L"
            ]
            lts_res = self._extract_entity(q, lts_synonyms)
            if lts_res:
                extracted["std_lead_time"] = lts_res[0]

            ds_synonyms = [
                r"demand\s*standard\s*deviation",
                r"demand\s*std\s*dev",
                r"demand\s*sigma",
                r"standard\s*deviation\s*(?:of|in)\s*demand",
                r"std\s*dev\s*(?:of|in)\s*demand",
                r"variability\s*in\s*demand",
                r"demand\s*variability",
                r"sigma_d"
            ]
            ds_res = self._extract_entity(q, ds_synonyms)
            if ds_res:
                extracted["std_demand"] = ds_res[0]

            # 3.2 Service Level
            sl_synonyms = [
                r"cycle\s*service\s*level",
                r"service\s*level",
                r"csl",
                r"target\s*service\s*level",
                r"desired\s*service\s*level",
                r"in[\s-]stock\s*probability",
                r"non[\s-]stockout\s*probability",
                r"type\s*1\s*service\s*level"
            ]
            sl_res = self._extract_entity(q, sl_synonyms, is_percentage=True)
            if sl_res:
                extracted["service_level"] = sl_res[0]
            else:
                extracted["service_level"] = 0.95
                assumptions.append("Target service level not specified; assumed standard 95% (0.95).")

            # 3.3 Clause-aware chunking for proximity and disambiguation
            pattern = r"\.(?!\d)|;|\n|,\s*(?=(?:average\s+|mean\s+)?(?:lead[\s-]time|delivery|supplier|demand|daily|weekly|annual|service))\b|\band\s+(?=(?:average\s+|mean\s+)?(?:lead[\s-]time|delivery|supplier|demand|daily|weekly|annual))\b"
            chunks = [c.strip() for c in re.split(pattern, q, flags=re.I) if c and c.strip()]

            for c in chunks:
                has_lead = bool(re.search(r"lead[\s-]time|delivery|supplier", c, re.I))
                has_demand = bool(re.search(r"demand|sales|usage", c, re.I))

                # Lead-time specific clause
                if has_lead and not has_demand:
                    if "lead_time" not in extracted:
                        m_lt = re.search(r"(?:average\s+|mean\s+)?(?:lead[\s-]time|delivery\s*time|supplier)(?!\s*(?:standard\s*deviation|std\s*dev|sigma|variance|variability))[^\d\n]*?(?:average|mean|averages|is|are|of|to|equals?|at|:|=)?\s*(\d+(?:\.\d+)?)", c, re.I)
                        if not m_lt:
                            m_lt = re.search(r"(\d+(?:\.\d+)?)\s*(?:days?|weeks?|months?)\s*(?:lead[\s-]time|delivery)(?!\s*(?:standard\s*deviation|std\s*dev|sigma))", c, re.I)
                        if m_lt:
                            extracted["lead_time"] = float(m_lt.group(1))

                    if "std_lead_time" not in extracted:
                        m_sd = re.search(r"(?:standard\s*deviation|std\s*dev|sigma)[^\d\n]*?(\d+(?:\.\d+)?)", c, re.I)
                        if m_sd:
                            extracted["std_lead_time"] = float(m_sd.group(1))

                # Demand specific clause
                elif has_demand and not has_lead:
                    if "mean_demand" not in extracted:
                        m_dm = re.search(r"(?:average|mean|expected|daily|weekly|annual)?\s*demand(?!\s*(?:standard\s*deviation|std\s*dev|sigma|variance|variability))[^\d\n]*?(?:average|mean|averages|is|are|of|to|equals?|at|:|=)?\s*(\d+(?:\.\d+)?)", c, re.I)
                        if not m_dm:
                            m_dm = re.search(r"(\d+(?:\.\d+)?)\s*(?:units?|items?)[^\d\n]*?(?:demand|sales)(?!\s*(?:standard\s*deviation|std\s*dev|sigma))", c, re.I)
                        if m_dm:
                            extracted["mean_demand"] = float(m_dm.group(1))

                    if "std_demand" not in extracted:
                        m_sd = re.search(r"(?:standard\s*deviation|std\s*dev|sigma)[^\d\n]*?(\d+(?:\.\d+)?)", c, re.I)
                        if m_sd:
                            extracted["std_demand"] = float(m_sd.group(1))

            # 3.4 Fallbacks across full question text
            if "lead_time" not in extracted:
                lt_synonyms = [
                    r"average\s*lead[\s-]time",
                    r"mean\s*lead[\s-]time",
                    r"expected\s*lead[\s-]time",
                    r"average\s*delivery\s*time",
                    r"lead[\s-]time\s*averages",
                    r"lead[\s-]time(?!\s*(?:standard\s*deviation|std\s*dev|sigma|variance|variability))",
                    r"delivery\s*time(?!\s*(?:standard\s*deviation|std\s*dev|sigma|variance|variability))",
                    r"supplier\s*lead[\s-]time",
                    r"replenishment\s*lead[\s-]time",
                    r"\bmu_L\b",
                    r"\bL\b"
                ]
                lt_res = self._extract_entity(q, lt_synonyms, negative_lookahead=r"(?:standard\s*deviation|std\s*dev|sigma|variance|variability)")
                if lt_res:
                    extracted["lead_time"] = lt_res[0]
                else:
                    missing.append("average lead time (replenishment delivery time)")

            if "mean_demand" not in extracted:
                dm_synonyms = [
                    r"average\s*demand",
                    r"mean\s*demand",
                    r"expected\s*demand",
                    r"average\s*daily\s*demand",
                    r"average\s*weekly\s*demand",
                    r"mean\s*daily\s*demand",
                    r"mean\s*weekly\s*demand",
                    r"daily\s*demand",
                    r"weekly\s*demand",
                    r"demand\s*averages",
                    r"with\s*mean",
                    r"mean\s*of",
                    r"\bmean\b",
                    r"demand(?!\s*(?:standard\s*deviation|std\s*dev|sigma|variance|variability))",
                    r"\bmu_d\b",
                    r"\bd\b"
                ]
                dm_res = self._extract_entity(q, dm_synonyms, negative_lookahead=r"(?:standard\s*deviation|std\s*dev|sigma|variance|variability)")
                if dm_res:
                    extracted["mean_demand"] = dm_res[0]
                else:
                    missing.append("average demand (mean demand per period)")

            # 3.5 Default standard deviations to 0.0 if deterministic / constant
            if "std_lead_time" not in extracted:
                extracted["std_lead_time"] = 0.0
            if "std_demand" not in extracted:
                extracted["std_demand"] = 0.0

            # 3.6 Time units (detect demand and lead-time units separately to avoid unit mismatches)
            demand_unit: Optional[str] = None
            lead_unit: Optional[str] = None

            if re.search(r"(?:\bdaily\s+(?:demand|standard\s*deviation|std\s*dev)|\bdemand\b[^.\n,;]*?(?:per\s*day|/\s*day|daily)\b|units\s*(?:per\s*day|/\s*day))", q, re.I):
                demand_unit = "days"
            elif re.search(r"(?:\bweekly\s+(?:demand|standard\s*deviation|std\s*dev)|\bdemand\b[^.\n,;]*?(?:per\s*week|/\s*week|weekly)\b|units\s*(?:per\s*week|/\s*week))", q, re.I):
                demand_unit = "weeks"
            elif re.search(r"(?:\bmonthly\s+(?:demand|standard\s*deviation|std\s*dev)|\bdemand\b[^.\n,;]*?(?:per\s*month|/\s*month|monthly)\b|units\s*(?:per\s*month|/\s*month))", q, re.I):
                demand_unit = "months"

            if re.search(r"(?:lead[\s-]time|delivery)[^.\n,;]*?\bdays?\b|\bdays?\s*(?:lead[\s-]time|delivery)", q, re.I):
                lead_unit = "days"
            elif re.search(r"(?:lead[\s-]time|delivery)[^.\n,;]*?\bweeks?\b|\bweeks?\s*(?:lead[\s-]time|delivery)", q, re.I):
                lead_unit = "weeks"
            elif re.search(r"(?:lead[\s-]time|delivery)[^.\n,;]*?\bmonths?\b|\bmonths?\s*(?:lead[\s-]time|delivery)", q, re.I):
                lead_unit = "months"

            # Fallback if only one unit was explicitly mentioned
            fallback_unit = "days"
            if re.search(r"\bweeks?\b", q, re.I):
                fallback_unit = "weeks"
            elif re.search(r"\bmonths?\b", q, re.I):
                fallback_unit = "months"

            resolved_demand_unit = demand_unit or lead_unit or fallback_unit
            resolved_lead_unit = lead_unit or demand_unit or fallback_unit
            extracted["time_unit"] = resolved_demand_unit
            extracted["demand_time_unit"] = resolved_demand_unit
            extracted["lead_time_unit"] = resolved_lead_unit

            m_dpw = re.search(r"(\d+)\s*[- ]?day\s*(?:work\s*|business\s*|operating\s*)?week", q, re.I)
            if m_dpw:
                extracted["days_per_week"] = float(m_dpw.group(1))

            if resolved_demand_unit != resolved_lead_unit:
                dpw = extracted.get("days_per_week", 7.0)
                assumptions.append(
                    f"Detected mixed time units (demand in {resolved_demand_unit}, lead time in {resolved_lead_unit}); "
                    f"converting lead time to {resolved_demand_unit} using {dpw:g} days/week."
                )

            oq_res = self._extract_entity(q, [r"order\s*quantity", r"batch\s*size", r"lot\s*size", r"\bQ\b"])
            if oq_res:
                extracted["order_quantity"] = oq_res[0]

        # -------------------------------------------------------------
        # 4. Fixed-Period Review Model
        # -------------------------------------------------------------
        elif model_type == InventoryModelType.FIXED_PERIOD_REVIEW:
            # 4.1 Review Period (R or P)
            rp_synonyms = [
                r"review\s*period",
                r"review\s*interval",
                r"review\s*cycle",
                r"periodic\s*review\s*interval",
                r"reviewed\s*every",
                r"order\s*cycle",
                r"order\s*interval",
                r"inventory\s*review\s*period",
                r"re[\s-]order\s*interval",
                r"\bP\b",
                r"\bR\b"
            ]
            rp_res = self._extract_entity(q, rp_synonyms)
            if rp_res:
                extracted["review_period"] = rp_res[0]
            else:
                missing.append("review_period (interval between periodic reviews, e.g. every 2 weeks)")

            # 4.2 Lead Time (L)
            lt_res = self._extract_entity(q, [
                r"supplier\s*lead[\s-]time", r"delivery\s*lead[\s-]time", r"replenishment\s*lead[\s-]time",
                r"lead[\s-]time", r"delivery\s*time", r"\bL\b"
            ])
            extracted["lead_time"] = lt_res[0] if lt_res else 0.0

            # 4.3 Demand Mean & Std Dev
            dm_res = self._extract_entity(q, [
                r"average\s*demand", r"mean\s*demand", r"expected\s*demand",
                r"weekly\s*demand", r"daily\s*demand", r"periodic\s*demand",
                r"with\s*mean", r"mean\s*of", r"\bmean\b",
                r"demand(?!\s*(?:standard\s*deviation|std\s*dev|sigma))"
            ])
            if dm_res:
                extracted["mean_demand_per_period"] = dm_res[0]
            else:
                missing.append("mean_demand_per_period (average demand per period)")

            ds_res = self._extract_entity(q, [
                r"demand\s*standard\s*deviation", r"demand\s*std\s*dev",
                r"standard\s*deviation\s*of\s*demand", r"std\s*dev\s*of\s*demand",
                r"standard\s*deviation", r"std\s*dev", r"\bsigma\b"
            ])
            extracted["std_demand_per_period"] = ds_res[0] if ds_res else 0.0

            # 4.4 Service Level or Directly Given Safety Stock
            ss_res = self._extract_entity(q, [r"safety\s*stock", r"safety\s*buffer", r"buffer\s*stock", r"\bSS\b"])
            if ss_res:
                extracted["safety_stock"] = ss_res[0]
                assumptions.append(f"Using directly specified safety stock SS = {ss_res[0]:,.1f} units.")

            sl_res = self._extract_entity(q, [
                r"service\s*level", r"cycle\s*service\s*level", r"csl", r"target\s*service\s*level"
            ], is_percentage=True)
            if sl_res:
                extracted["service_level"] = sl_res[0]
            elif "safety_stock" not in extracted:
                extracted["service_level"] = 0.95
                assumptions.append("Target service level not specified; assumed 95% (0.95).")

            # 4.5 Inventory Position vs Component Stock (On-Hand, On-Order, Backorders)
            ip_res = self._extract_entity(q, [
                r"current\s*inventory\s*position", r"inventory\s*position",
                r"net\s*inventory\s*position", r"\bIP\b"
            ])
            if ip_res:
                extracted["inventory_position"] = ip_res[0]
                assumptions.append(f"Using directly specified Inventory Position IP = {ip_res[0]:,.0f} units.")
            else:
                oh_res = self._extract_entity(q, [
                    r"on[\s-]hand\s*inventory", r"on[\s-]hand\s*stock", r"inventory\s*on[\s-]hand",
                    r"stock\s*on[\s-]hand", r"current\s*on[\s-]hand", r"on[\s-]hand", r"physical\s*stock"
                ])
                oo_res = self._extract_entity(q, [
                    r"on[\s-]order\s*inventory", r"on[\s-]order\s*stock", r"open\s*orders?",
                    r"pipeline\s*inventory", r"pipeline\s*stock", r"inbound\s*orders?",
                    r"units\s*on[\s-]order", r"on[\s-]order"
                ])
                bo_res = self._extract_entity(q, [
                    r"backorders?", r"backordered\s*units", r"unfilled\s*orders?", r"backlog"
                ])
                extracted["on_hand"] = oh_res[0] if oh_res else 0.0
                extracted["on_order"] = oo_res[0] if oo_res else 0.0
                extracted["backorders"] = bo_res[0] if bo_res else 0.0

            time_unit = "weeks"
            if re.search(r"\bdays?\b", q, re.I):
                time_unit = "days"
            elif re.search(r"\bmonths?\b", q, re.I):
                time_unit = "months"
            extracted["time_unit"] = time_unit

        # -------------------------------------------------------------
        # 5. Newsvendor Model (Single-Period Decision)
        # -------------------------------------------------------------
        elif model_type == InventoryModelType.NEWSVENDOR:
            # 5.1 Selling Price (P)
            sp_synonyms = [
                r"selling\s*price", r"retail\s*price", r"sales\s*price", r"regular\s*price",
                r"price\s*per\s*unit", r"revenue\s*per\s*unit", r"sells?\s*for", r"sold\s*for", r"\bP\b"
            ]
            sp_res = self._extract_entity(q, sp_synonyms)
            if sp_res:
                extracted["selling_price"] = sp_res[0]

            # 5.2 Purchase Cost (C) (guarded against 'cost of underage' / 'cost of overage' / 'shortage cost')
            pc_synonyms = [
                r"purchase\s*cost", r"wholesale\s*cost", r"acquisition\s*cost", r"production\s*cost",
                r"procurement\s*cost", r"unit\s*purchase\s*price", r"unit\s*cost", r"cost\s*to\s*buy",
                r"cost\s*per\s*unit", r"cost\s*per\s*item", r"item\s*cost", r"product\s*cost",
                r"costs?", r"\bC\b"
            ]
            pc_res = self._extract_entity(
                q,
                pc_synonyms,
                negative_lookahead=r"of\s*(?:underage|overage|shortage|excess|ordering|holding)",
                forbidden_prefixes=["shortage", "excess", "underage", "overage", "ordering", "setup", "holding", "carrying"]
            )
            if pc_res:
                extracted["purchase_cost"] = pc_res[0]

            # 5.3 Salvage Value (V)
            sv_synonyms = [
                r"salvage\s*value", r"salvage\s*price", r"clearance\s*price", r"scrap\s*value",
                r"liquidation\s*value", r"residual\s*value", r"leftover\s*value", r"salvages?\s*for",
                r"clearance", r"\bV\b"
            ]
            sv_res = self._extract_entity(q, sv_synonyms)
            extracted["salvage_value"] = sv_res[0] if sv_res else 0.0

            # 5.4 Underage / Shortage Cost (Cu or penalty g)
            cu_synonyms = [
                r"cost\s*of\s*underage", r"underage\s*cost", r"cost\s*of\s*shortage", r"shortage\s*cost",
                r"lost\s*profit\s*per\s*unit", r"lost\s*profit", r"shortage\s*penalty",
                r"unmet\s*demand\s*penalty", r"penalty\s*per\s*unmet\s*demand", r"lost\s*goodwill",
                r"stockout\s*penalty", r"stockout\s*cost", r"\bCu\b"
            ]
            cu_res = self._extract_entity(q, cu_synonyms)
            if cu_res:
                extracted["cost_of_underage"] = cu_res[0]

            # 5.5 Overage / Excess Cost (Co)
            co_synonyms = [
                r"cost\s*of\s*overage", r"overage\s*cost", r"cost\s*of\s*excess", r"excess\s*cost",
                r"loss\s*per\s*unsold\s*unit", r"loss\s*on\s*leftover\s*unit", r"overstock\s*cost",
                r"overstock\s*penalty", r"\bCo\b"
            ]
            co_res = self._extract_entity(q, co_synonyms)
            if co_res:
                extracted["cost_of_overage"] = co_res[0]

            # Shortage penalty (if separate from Cu)
            pen_res = self._extract_entity(q, [r"shortage\s*penalty", r"unmet\s*demand\s*penalty", r"lost\s*goodwill"])
            extracted["shortage_penalty"] = pen_res[0] if pen_res else 0.0

            # Check if we have either (P and C) OR (Cu and Co)
            has_price_cost = ("selling_price" in extracted and "purchase_cost" in extracted)
            has_underage_overage = ("cost_of_underage" in extracted and "cost_of_overage" in extracted)

            if not has_price_cost and not has_underage_overage:
                if "selling_price" not in extracted and "cost_of_underage" not in extracted:
                    missing.append("selling_price (or cost_of_underage)")
                if "purchase_cost" not in extracted and "cost_of_overage" not in extracted:
                    missing.append("purchase_cost (or cost_of_overage)")

            # 5.6 Demand Mean & Standard Deviation
            dm_res = self._extract_entity(q, [
                r"mean\s*demand", r"average\s*demand", r"expected\s*demand",
                r"forecast\s*demand", r"demand\s*mean", r"mean\s*of\s*demand",
                r"with\s*mean", r"mean\s*of", r"\bmean\b",
                r"demand(?!\s*(?:standard\s*deviation|std\s*dev|sigma))", r"\bmu\b"
            ], negative_lookahead=r"(?:standard\s*deviation|std\s*dev|sigma)")
            if dm_res:
                extracted["mean_demand"] = dm_res[0]
            else:
                missing.append("mean_demand (expected average single-period demand)")

            ds_res = self._extract_entity(q, [
                r"demand\s*standard\s*deviation", r"standard\s*deviation\s*of\s*demand",
                r"standard\s*deviation\s*in\s*demand", r"demand\s*std\s*dev",
                r"std\s*dev\s*of\s*demand", r"demand\s*sigma", r"standard\s*deviation",
                r"std\s*dev", r"\bsigma\b"
            ])
            if ds_res:
                extracted["std_demand"] = ds_res[0]
            else:
                missing.append("std_demand (standard deviation of demand)")

            extracted["demand_distribution"] = "normal"

        # -------------------------------------------------------------
        # 6. Multicriteria Inventory Classification (ABC)
        # -------------------------------------------------------------
        elif model_type == InventoryModelType.MULTICRITERIA_CLASSIFICATION:
            # 6.1 Parse inline SKU records (separated by ';' or newlines or 'SKU-...' blocks)
            parsed_items: List[Dict[str, Any]] = []
            sku_segments = re.split(r";|\n+", q)
            # Also handle inline SKU definitions separated without semicolons
            expanded_segments: List[str] = []
            for seg in sku_segments:
                sub_parts = re.split(r"(?=\bSKU[\s:-]*[A-Za-z0-9_-]+)", seg, flags=re.I)
                for sp in sub_parts:
                    if sp and sp.strip():
                        expanded_segments.append(sp.strip())

            for seg in expanded_segments:
                m_sku = re.search(r"\b(SKU[\s-]*[A-Za-z0-9_-]+)\b", seg, re.I)
                if not m_sku:
                    continue
                sku_label = re.sub(r"\s+", "-", m_sku.group(1).strip()).upper()
                seg_body = seg[m_sku.end():]

                m_dem = re.search(r"(?:annual\s*)?demand\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)", seg_body, re.I)
                m_uc = re.search(r"(?:unit\s*)?cost\s*(?:is|of|:|=)?\s*\$?\s*(\d+(?:\.\d+)?)", seg_body, re.I)
                m_lt = re.search(r"lead[\s-]*time\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)", seg_body, re.I)
                m_crit = re.search(r"(?:item\s*)?criticality\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)", seg_body, re.I)
                m_var = re.search(r"(?:demand\s*)?(?:variability|cv)\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)", seg_body, re.I)

                if all([m_dem, m_uc, m_lt, m_crit, m_var]):
                    parsed_items.append({
                        "sku": sku_label,
                        "annual_demand": float(m_dem.group(1)),
                        "unit_cost": float(m_uc.group(1)),
                        "lead_time": float(m_lt.group(1)),
                        "item_criticality": float(m_crit.group(1)),
                        "demand_variability": float(m_var.group(1)),
                    })

            if parsed_items:
                extracted["items"] = parsed_items
                raw_matches["items"] = f"Extracted {len(parsed_items)} SKU records"
            elif uploaded_items and len(uploaded_items) > 0:
                extracted["items"] = uploaded_items
                raw_matches["items"] = f"Uploaded inventory dataset ({len(uploaded_items)} SKUs)"
                assumptions.append(
                    f"Using uploaded Multicriteria ABC inventory dataset ({len(uploaded_items)} SKUs) preserved in session state."
                )
            elif re.search(r"\bsample\s*(?:data|dataset|skus?|inventory|template)\b", q, re.I):
                extracted["items"] = get_sample_multicriteria_data()
                assumptions.append("Loaded built-in 12-SKU sample inventory dataset as explicitly requested.")
            else:
                missing.append(
                    "items (upload a Multicriteria ABC CSV, provide inline SKU records, or mention 'sample dataset')"
                )

            # 6.2 Extract custom criteria weights if provided
            weight_patterns = {
                "annual_dollar_usage": [r"annual\s*dollar\s*usage", r"dollar\s*usage", r"\badu\b"],
                "lead_time": [r"lead[\s-]*time"],
                "item_criticality": [r"item\s*criticality", r"criticality"],
                "demand_variability": [r"demand\s*variability", r"variability"],
                "annual_demand": [r"annual\s*demand"],
                "unit_cost": [r"unit\s*cost"],
            }
            extracted_weights: Dict[str, float] = {}
            for crit_key, pats in weight_patterns.items():
                for pat in pats:
                    mw = re.search(rf"(?:{pat})\s*(?:weight\s*)?(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)\s*%", q, re.I)
                    if not mw:
                        mw = re.search(rf"(\d+(?:\.\d+)?)\s*%\s*(?:for\s*|on\s*|to\s*)?(?:{pat})", q, re.I)
                    if mw:
                        extracted_weights[crit_key] = float(mw.group(1))
                        break

            if extracted_weights:
                extracted["weights"] = extracted_weights
                raw_matches["weights"] = extracted_weights
            else:
                extracted["weights"] = {
                    "annual_dollar_usage": 40.0,
                    "lead_time": 20.0,
                    "item_criticality": 25.0,
                    "demand_variability": 15.0,
                }
                assumptions.append(
                    "Criteria weights not explicitly specified; applied default weights (Annual Dollar Usage 40%, Lead Time 20%, Item Criticality 25%, Demand Variability 15%)."
                )

            # 6.3 Optional cost-direction overrides
            directions: Dict[str, str] = {}
            for crit_key, pats in weight_patterns.items():
                for pat in pats:
                    if re.search(rf"(?:{pat})[^.;\n]*?\b(?:as\s*cost|cost\s*criterion|lower\s*is\s*better)\b", q, re.I):
                        directions[crit_key] = "cost"
                        break
            if directions:
                extracted["criteria_directions"] = directions

            # 6.4 Optional adjustable ABC thresholds
            if re.search(r"cumulative\s*(?:weighted\s*)?score", q, re.I):
                extracted["threshold_method"] = "cumulative_score_pct"
            elif re.search(r"top\s*sku|percentile", q, re.I):
                extracted["threshold_method"] = "top_sku_pct"
            else:
                extracted["threshold_method"] = "score"

            m_thr_a = re.search(r"class\s*A\s*(?:>=|>=|threshold\s*(?:of|is|=)?|cutoff\s*(?:of|is|=)?)\s*(\d+(?:\.\d+)?)", q, re.I)
            m_thr_b = re.search(r"class\s*B\s*(?:>=|>=|threshold\s*(?:of|is|=)?|cutoff\s*(?:of|is|=)?)\s*(\d+(?:\.\d+)?)", q, re.I)
            if m_thr_a:
                extracted["class_a_threshold"] = float(m_thr_a.group(1))
            if m_thr_b:
                extracted["class_b_threshold"] = float(m_thr_b.group(1))

        # -------------------------------------------------------------
        # 7. Sales & Hits ABCD Multicriteria Classification (Provisional 50/50)
        # -------------------------------------------------------------
        elif model_type == InventoryModelType.SALES_HITS_ABCD:
            if uploaded_sales_hits_df is not None and len(uploaded_sales_hits_df) > 0:
                extracted["items"] = uploaded_sales_hits_df
                raw_matches["items"] = f"Uploaded Sales & Hits dataset ({len(uploaded_sales_hits_df)} items)"
                assumptions.append(
                    f"Using uploaded Sales & Hits inventory dataset ({len(uploaded_sales_hits_df)} items) preserved in session state."
                )
            else:
                missing.append(
                    "items (upload a Sales & Hits inventory CSV containing Item Number, Item Name, UoM, Sales ($), and Hits in the sidebar)"
                )

            # Temporarily preserve provisional 50/50 weights & 70/90/98% cutoffs
            extracted["w_sales"] = 0.5
            extracted["w_hits"] = 0.5
            extracted["cutoffs"] = (0.70, 0.90, 0.98)
            assumptions.append(
                "PROVISIONAL METHODOLOGY: Preserving equal 50% Sales / 50% Hits composite weights and 70%/90%/98% cumulative cutoffs pending BAN 517 lecture methodology."
            )

            # Detect optional specific item lookup (e.g., "Item 1170" or "item #1090")
            m_item = re.search(r"\bitem\s*(?:number\s*)?#?\s*([A-Za-z0-9_-]*\d+[A-Za-z0-9_-]*)\b", q, re.I)
            if m_item:
                extracted["queried_item_number"] = m_item.group(1).strip()
                raw_matches["queried_item_number"] = m_item.group(1).strip()

        return InputExtractionResult(
            model_type=model_type,
            extracted_params=extracted,
            missing_required_params=missing,
            assumptions_applied=assumptions,
            raw_matches=raw_matches
        )

    # =================================================================
    # Step 3: Select Python Tool
    # =================================================================

    def select_tool(self, model_type: InventoryModelType) -> Tuple[Callable, str]:
        """
        Maps the identified model to the appropriate numerical calculation tool in inventory_tools.
        """
        mapping = {
            InventoryModelType.EOQ: (calculate_eoq, "calculate_eoq"),
            InventoryModelType.QUANTITY_DISCOUNT: (calculate_quantity_discount, "calculate_quantity_discount"),
            InventoryModelType.SAFETY_STOCK_ROP: (calculate_rop, "calculate_rop"),
            InventoryModelType.FIXED_PERIOD_REVIEW: (calculate_periodic_review, "calculate_periodic_review"),
            InventoryModelType.NEWSVENDOR: (calculate_newsvendor, "calculate_newsvendor"),
            InventoryModelType.MULTICRITERIA_CLASSIFICATION: (calculate_multicriteria_abc, "calculate_multicriteria_abc"),
            InventoryModelType.SALES_HITS_ABCD: (calculate_sales_hits_abcd, "calculate_sales_hits_abcd"),
        }
        return mapping[model_type]

    # =================================================================
    # Step 4: Calculate
    # =================================================================

    def calculate(self, tool_fn: Callable, tool_name: str, model_type: InventoryModelType, params: Dict[str, Any]) -> ToolExecutionResult:
        """
        Executes the pure Python numerical calculation with extracted inputs.
        """
        try:
            result = tool_fn(**params)
            return ToolExecutionResult(
                model_type=model_type,
                tool_name=tool_name,
                raw_result=result,
                is_success=True
            )
        except Exception as e:
            return ToolExecutionResult(
                model_type=model_type,
                tool_name=tool_name,
                raw_result=None,
                is_success=False,
                error_message=str(e)
            )

    # =================================================================
    # Step 5: Verify
    # =================================================================

    def verify(self, model_type: InventoryModelType, inputs: Dict[str, Any], tool_result: ToolExecutionResult) -> VerificationSummary:
        """
        Audits mathematical integrity, non-negativity, and supply chain domain constraints.
        """
        if not tool_result.is_success:
            return VerificationSummary(
                model_type=model_type,
                all_passed=False,
                checks=[VerificationCheck("Execution Success", False, f"Calculation failed: {tool_result.error_message}", "ERROR")],
                audit_notes=["Calculation encountered a fatal numerical or parameter error."]
            )

        res = tool_result.raw_result
        checks = list(res.checks) if hasattr(res, "checks") else []
        notes = []

        if model_type == InventoryModelType.EOQ:
            assert isinstance(res, EOQResult)
            if res.optimal_order_quantity <= 0:
                checks.append(VerificationCheck("Optimal Q Validity", False, "EOQ must be strictly positive", "ERROR"))
            if res.cycle_time_days > 365:
                notes.append(f"Cycle time is {res.cycle_time_days:.1f} days (> 1 year). Consider smaller batch sizes or checking demand units.")

        elif model_type == InventoryModelType.QUANTITY_DISCOUNT:
            assert isinstance(res, QuantityDiscountResult)
            if res.optimal_order_quantity <= 0:
                checks.append(VerificationCheck("Optimal Q Validity", False, "Discount Q* must be strictly positive", "ERROR"))
            if res.annual_savings < 0:
                checks.append(VerificationCheck("Economic Justification", False, "Discounted total cost exceeds baseline cost", "WARNING"))

        elif model_type == InventoryModelType.SAFETY_STOCK_ROP:
            assert isinstance(res, SafetyStockROPResult)
            if res.service_level >= 0.5 and res.safety_stock < 0:
                checks.append(VerificationCheck("Safety Stock Sign", False, "Safety stock cannot be negative for CSL >= 50%", "ERROR"))

        elif model_type == InventoryModelType.FIXED_PERIOD_REVIEW:
            assert isinstance(res, FixedPeriodReviewResult)
            if res.target_inventory_level < res.protection_demand_mean:
                checks.append(VerificationCheck("Order-up-to Adequacy", False, "Target inventory is below expected protection demand", "ERROR"))

        elif model_type == InventoryModelType.NEWSVENDOR:
            assert isinstance(res, NewsvendorResult)
            if res.critical_fractile <= 0 or res.critical_fractile >= 1:
                checks.append(VerificationCheck("Critical Ratio Bounds", False, "Critical fractile must be strictly in (0, 1)", "ERROR"))

        elif model_type == InventoryModelType.MULTICRITERIA_CLASSIFICATION:
            assert isinstance(res, MulticriteriaABCResult)
            if res.total_items <= 0:
                checks.append(VerificationCheck("Non-Empty Portfolio", False, "At least one SKU is required", "ERROR"))
            if abs(sum(res.weights_pct.values()) - 100.0) > 0.01:
                checks.append(VerificationCheck("Weight Sum Check", False, "Criteria weights must sum to 100%", "ERROR"))

        elif model_type == InventoryModelType.SALES_HITS_ABCD:
            assert isinstance(res, SalesHitsABCDResult)
            if res.total_items <= 0:
                checks.append(VerificationCheck("Non-Empty Portfolio", False, "At least one inventory item is required", "ERROR"))

        all_passed = all(c.passed for c in checks if c.severity == "ERROR")
        return VerificationSummary(
            model_type=model_type,
            all_passed=all_passed,
            checks=checks,
            audit_notes=notes
        )

    # =================================================================
    # Step 6: Explain
    # =================================================================

    def explain(
        self,
        question: str,
        model_id: ModelIdentificationResult,
        input_ext: InputExtractionResult,
        tool_res: ToolExecutionResult,
        verification: VerificationSummary
    ) -> AgentExplanation:
        """
        Synthesizes a structured, executive Supply Chain Decision Report.
        """
        if not tool_res.is_success:
            err_msg = tool_res.error_message or "Unknown calculation error."
            return AgentExplanation(
                headline_recommendation="ERROR: Calculation could not be completed.",
                mathematical_derivation="N/A",
                numeric_breakdown={"error": err_msg},
                managerial_insights=["Please provide the missing inputs or check numerical values."],
                verification_audit=["Calculation failed."],
                formatted_report=f"### Supply Chain Decision Agent Error\n\nCould not process the query due to: {err_msg}"
            )

        res = tool_res.raw_result
        model_type = model_id.selected_model

        headline = ""
        derivation = ""
        numeric_dict: Dict[str, Any] = {}
        insights: List[str] = []

        if model_type == InventoryModelType.EOQ:
            assert isinstance(res, EOQResult)
            headline = f"Order {res.optimal_order_quantity:,.0f} units per replenishment order ({res.orders_per_year:.1f} orders/year)."
            conv_lines = ""
            if res.demand_period != "annual" or res.holding_cost_period != "annual":
                orig_d = res.original_demand if res.original_demand is not None else res.annual_demand
                orig_h = res.original_holding_cost if res.original_holding_cost is not None else res.holding_cost_per_unit
                conv_lines = (
                    f"Unit Conversion to Consistent Annual Units:\n"
                    f"  Original Demand       = {orig_d:,.2f} units ({res.demand_period}) -> Annual D = {res.annual_demand:,.2f} units/year\n"
                    f"  Original Holding Cost = ${orig_h:,.4f}/unit ({res.holding_cost_period}) -> Annual H = ${res.holding_cost_per_unit:,.4f}/unit/year\n\n"
                )
            derivation = (
                f"{conv_lines}"
                f"EOQ Equation:\n"
                f"  Q* = sqrt((2 * D * S) / H)\n"
                f"     = sqrt((2 * {res.annual_demand:,.2f} * ${res.ordering_cost:,.2f}) / ${res.holding_cost_per_unit:,.4f})\n"
                f"     = {res.optimal_order_quantity:,.2f} units (approx. {round(res.optimal_order_quantity)} units)\n"
                f"Annual Ordering Cost = (D / Q*) * S = ({res.annual_demand:,.2f} / {res.optimal_order_quantity:,.2f}) * ${res.ordering_cost:,.2f} = ${res.annual_ordering_cost:,.2f}\n"
                f"Annual Holding Cost  = (Q* / 2) * H = ({res.optimal_order_quantity:,.2f} / 2) * ${res.holding_cost_per_unit:,.4f} = ${res.annual_holding_cost:,.2f}"
            )
            numeric_dict = {
                "Optimal Order Quantity (EOQ)": f"{res.optimal_order_quantity:,.2f} units",
                "Annual Ordering Cost": f"${res.annual_ordering_cost:,.2f}",
                "Annual Holding Cost": f"${res.annual_holding_cost:,.2f}",
                "Total Annual Inventory Cost": f"${res.total_inventory_cost:,.2f}",
                "Order Frequency": f"{res.orders_per_year:.2f} orders/year",
                "Cycle Time Between Orders": f"{res.cycle_time_days:.1f} days ({res.cycle_time_years*52:.1f} weeks)",
                "Average Cycle Inventory": f"{res.average_cycle_inventory:,.1f} units"
            }
            if res.reorder_point is not None:
                numeric_dict["Deterministic Reorder Point (ROP)"] = f"{res.reorder_point:,.1f} units"
            if res.total_acquisition_cost is not None:
                numeric_dict["Total Annual Acquisition Cost"] = f"${res.total_acquisition_cost:,.2f}"

            insights = [
                f"Optimality Balance: At EOQ, annual setup cost (${res.annual_ordering_cost:,.2f}) perfectly balances carrying cost (${res.annual_holding_cost:,.2f}).",
                f"Cadence: Place an order approximately every {res.cycle_time_days:.0f} calendar days.",
                "Sensitivity: EOQ exhibits high cost resilience (a 20% deviation in batch size only increases total inventory cost by ~1.6%)."
            ]

        elif model_type == InventoryModelType.QUANTITY_DISCOUNT:
            assert isinstance(res, QuantityDiscountResult)
            orders_per_yr = res.annual_demand / res.optimal_order_quantity
            cycle_days = (res.optimal_order_quantity / res.annual_demand) * 365.0
            avg_cycle_inv_units = res.optimal_order_quantity / 2.0
            avg_cycle_inv_dollars = avg_cycle_inv_units * res.optimal_unit_price

            headline = (
                f"Order {res.optimal_order_quantity:,.0f} units at ${res.optimal_unit_price:,.2f}/unit "
                f"(Tier {res.optimal_tier_id}) for a minimum Total Annual Cost of ${res.optimal_total_cost:,.2f} "
                f"(saving ${res.annual_savings:,.2f}/yr or {res.percentage_savings:.2f}% vs. Tier 1 baseline)."
            )

            h_desc = (
                f"I = {res.holding_cost_rate*100:.1f}% of unit price (H_i = I * P_i)"
                if res.holding_cost_rate is not None
                else f"Fixed H = ${res.fixed_holding_cost:,.4f}/unit/year"
            )
            tier_deriv_lines = [
                "All-Units Quantity Discount Optimization:",
                f"  Annual Demand (D)   = {res.annual_demand:,.2f} units/year",
                f"  Ordering Cost (S)   = ${res.ordering_cost:,.2f} per order",
                f"  Holding Cost Basis  = {h_desc}",
                "",
                "Step-by-Step Tier Evaluation (Holding Cost, Unconstrained EOQ, Feasibility & Total Annual Cost):",
            ]
            for t in res.tiers:
                rng_str = f"{t.min_qty:,.0f}-{t.max_qty:,.0f}" if t.max_qty is not None else f"{t.min_qty:,.0f}+"
                if t.eoq_unconstrained < t.min_qty:
                    feas_note = f"EOQ ({t.eoq_unconstrained:,.2f}) < min ({t.min_qty:,.0f}) -> Adjusted to breakpoint Q = {t.candidate_qty:,.0f}"
                elif t.max_qty is not None and t.eoq_unconstrained > t.max_qty:
                    feas_note = f"EOQ ({t.eoq_unconstrained:,.2f}) > max ({t.max_qty:,.0f}) -> Infeasible (baseline boundary Q = {t.candidate_qty:,.0f})"
                else:
                    feas_note = f"EOQ ({t.eoq_unconstrained:,.2f}) within [{rng_str}] -> Feasible EOQ"
                opt_tag = "  <-- OPTIMAL" if t.tier_id == res.optimal_tier_id else ""
                tier_deriv_lines.append(
                    f"  Tier {t.tier_id} ({rng_str} units @ ${t.unit_price:,.2f}): "
                    f"H_{t.tier_id} = ${t.holding_cost:,.2f}/unit/yr | EOQ_{t.tier_id} = {t.eoq_unconstrained:,.2f} ({feas_note})"
                )
                tier_deriv_lines.append(
                    f"    TAC_{t.tier_id}(Q={t.candidate_qty:,.2f}) = "
                    f"Purchase (${t.annual_purchase_cost:,.2f}) + Ordering (${t.annual_ordering_cost:,.2f}) + Holding (${t.annual_holding_cost:,.2f}) "
                    f"= ${t.total_annual_cost:,.2f}{opt_tag}"
                )
            tier_deriv_lines.append("")
            tier_deriv_lines.append(
                f"Optimal Decision: Tier {res.optimal_tier_id}, Q* = {res.optimal_order_quantity:,.2f} units "
                f"@ ${res.optimal_unit_price:,.2f}/unit -> Minimum Total Annual Cost = ${res.optimal_total_cost:,.2f}."
            )
            derivation = "\n".join(tier_deriv_lines)

            numeric_dict = {
                "Optimal Order Quantity (Q*)": f"{res.optimal_order_quantity:,.0f} units",
                "Total Annual Cost (TAC*)": f"${res.optimal_total_cost:,.2f}",
                "Recommended Pricing Tier": f"Tier {res.optimal_tier_id} (${res.optimal_unit_price:,.2f}/unit)",
                "Annual Purchasing Cost": f"${res.optimal_purchase_cost:,.2f}",
                "Annual Ordering Cost": f"${res.optimal_ordering_cost:,.2f}",
                "Annual Holding Cost": f"${res.optimal_holding_cost:,.2f}",
                "Baseline Total Cost (Tier 1)": f"${res.baseline_total_cost:,.2f}",
                "Annual Net Savings vs. Baseline": f"${res.annual_savings:,.2f} ({res.percentage_savings:.2f}%)",
                "Order Frequency & Cycle Time": f"{orders_per_yr:.2f} orders/yr (every {cycle_days:.1f} days)",
            }

            # Identify next-best feasible tier for trade-off insight
            other_feasible = [t for t in res.tiers if t.is_feasible and t.tier_id != res.optimal_tier_id]
            tradeoff_msg = (
                f"**Purchasing vs. Carrying Cost Trade-Off:** Ordering {res.optimal_order_quantity:,.0f} units at Tier {res.optimal_tier_id} "
                f"(${res.optimal_unit_price:,.2f}/unit) achieves a Total Annual Cost of **${res.optimal_total_cost:,.2f}**, "
                f"saving **${res.annual_savings:,.2f}/year ({res.percentage_savings:.2f}%)** versus the Tier 1 baseline (${res.baseline_total_cost:,.2f})."
            )
            if other_feasible:
                next_best = min(other_feasible, key=lambda t: t.total_annual_cost)
                diff_total = next_best.total_annual_cost - res.optimal_total_cost
                diff_hold = res.optimal_holding_cost - next_best.annual_holding_cost
                diff_purch = next_best.annual_purchase_cost - res.optimal_purchase_cost
                diff_ord = next_best.annual_ordering_cost - res.optimal_ordering_cost
                tradeoff_msg += (
                    f" Compared with the next-best feasible option (Tier {next_best.tier_id}, Q = {next_best.candidate_qty:,.2f} units, "
                    f"TAC = ${next_best.total_annual_cost:,.2f}), stepping up to Q* = {res.optimal_order_quantity:,.0f} units "
                    f"{'increases' if diff_hold >= 0 else 'reduces'} holding cost by ${abs(diff_hold):,.2f}/yr, "
                    f"which is outweighed by ${diff_purch:,.2f}/yr in purchase savings and ${diff_ord:,.2f}/yr in ordering cost savings "
                    f"(net gain: **${diff_total:,.2f}/yr**)."
                )

            insights = [
                tradeoff_msg,
                (
                    f"**Working Capital & Warehouse Capacity:** Ordering {res.optimal_order_quantity:,.0f} units per replenishment "
                    f"implies an average cycle inventory of **{avg_cycle_inv_units:,.0f} units** (**${avg_cycle_inv_dollars:,.2f}** tied up in working capital) "
                    f"and peak receipt storage of {res.optimal_order_quantity:,.0f} units. Confirm warehouse space, cash flow, and shelf-life constraints before committing."
                ),
                (
                    f"**Replenishment Cadence:** Place **{orders_per_yr:.2f} orders per year** (approximately once every **{cycle_days:.1f} days**). "
                    f"Fewer, larger orders reduce receiving/administrative workload while capturing supplier volume pricing."
                ),
            ]

        elif model_type == InventoryModelType.SAFETY_STOCK_ROP:
            assert isinstance(res, SafetyStockROPResult)
            headline = f"Set Reorder Point (ROP) to {res.reorder_point:,.1f} units (incorporating {res.safety_stock:,.1f} units of Safety Stock) for a {res.service_level*100:.1f}% Service Level."
            conv_block = ""
            if res.lead_time_unit != res.demand_time_unit:
                orig_lt = res.original_inputs.get("lead_time", res.mean_lead_time)
                orig_slt = res.original_inputs.get("std_lead_time", res.std_lead_time)
                conv_block = (
                    f"Time-Unit Harmonization (all aligned to {res.time_unit}):\n"
                    f"  Lead Time (L): {orig_lt:g} {res.lead_time_unit} -> {res.mean_lead_time:.4g} {res.time_unit}\n"
                    f"  Lead-Time Std Dev (sigma_L): {orig_slt:g} {res.lead_time_unit} -> {res.std_lead_time:.4g} {res.time_unit}\n\n"
                )
            derivation = (
                f"{conv_block}"
                f"Safety Stock & ROP Formulas ({res.uncertainty_type}):\n"
                f"  Formula: {res.formula_used}\n"
                f"  Expected Lead Time Demand (mu_LTD) = d * L = {res.mean_demand_per_period:,.2f} * {res.mean_lead_time:.4g} = {res.lead_time_demand_mean:,.2f} units\n"
                f"  Lead Time Demand Std Dev (sigma_LTD) = {res.lead_time_demand_std:,.4f} units\n"
                f"  Z-Score for {res.service_level*100:.1f}% Cycle Service Level = {res.z_score:.4f}\n"
                f"  Safety Stock (SS) = Z * sigma_LTD = {res.z_score:.4f} * {res.lead_time_demand_std:,.4f} = {res.safety_stock:,.2f} units\n"
                f"  Reorder Point (ROP) = mu_LTD + SS = {res.lead_time_demand_mean:,.2f} + {res.safety_stock:,.2f} = {res.reorder_point:,.2f} units"
            )
            numeric_dict = {
                "Reorder Point (ROP)": f"{res.reorder_point:,.1f} units (Order when inventory drops to this level)",
                "Safety Stock Buffer": f"{res.safety_stock:,.1f} units",
                "Service-Level Z-Score": f"{res.z_score:.4f}",
                "Expected Lead Time Demand": f"{res.lead_time_demand_mean:,.1f} units",
                "Cycle Service Level (CSL)": f"{res.service_level*100:.1f}%",
                "Stockout Probability per Replenishment Cycle": f"{res.stockout_risk:.1f}%",
                "Uncertainty Scenario": res.uncertainty_type
            }
            if res.fill_rate is not None:
                numeric_dict["Item Fill Rate (Type 2 Service Level)"] = f"{res.fill_rate*100:.2f}%"

            insights = [
                f"Service Protection: A safety stock of {res.safety_stock:.0f} units guarantees that only {res.stockout_risk:.1f}% of replenishment cycles risk a stockout.",
                f"Non-Linear Safety Cost: Increasing service level from 95% (Z=1.645) to 99% (Z=2.326) requires a 41% increase in safety stock."
            ]

        elif model_type == InventoryModelType.FIXED_PERIOD_REVIEW:
            assert isinstance(res, FixedPeriodReviewResult)
            headline = f"Set Target Order-Up-To Level (S) to {res.target_inventory_level:,.1f} units. Order {res.recommended_order_quantity:,.0f} units today."
            derivation = (
                f"Periodic Review (R, S) Formulation:\n"
                f"  Protection Interval = Review Period ({res.review_period}) + Lead Time ({res.lead_time}) = {res.protection_interval:.1f} {res.time_unit}\n"
                f"  Protection Demand Mean = {res.protection_demand_mean:,.1f} units\n"
                f"  Protection Demand Std Dev = {res.protection_demand_std:,.2f} units\n"
                f"  Safety Stock = {res.safety_stock:,.2f} units\n"
                f"  Target Level S = {res.protection_demand_mean:,.1f} + {res.safety_stock:,.2f} = {res.target_inventory_level:,.2f} units\n"
                f"  Inventory Position = {res.inventory_position:,.1f} units\n"
                f"  Order Quantity Q = max(0, S - IP) = {res.recommended_order_quantity:,.2f} units"
            )
            numeric_dict = {
                "Target Order-Up-To Level (S)": f"{res.target_inventory_level:,.1f} units",
                "Recommended Order Quantity Today": f"{res.recommended_order_quantity:,.0f} units",
                "Safety Stock Buffer": f"{res.safety_stock:,.1f} units",
                "Protection Interval Horizon": f"{res.protection_interval:.1f} {res.time_unit}",
                "Current Inventory Position": f"{res.inventory_position:,.1f} units"
            }
            insights = [
                f"Periodic Review vs Continuous Review: Periodic systems require {res.periodic_ss_multiplier:.2f}x higher safety stock ({res.safety_stock:.0f} vs {res.continuous_ss_equivalent:.0f} units) because uncertainty spans both the review interval and delivery lead time.",
                "Review Cadence: Schedule re-orders strictly every " + f"{res.review_period} {res.time_unit}."
            ]

        elif model_type == InventoryModelType.NEWSVENDOR:
            assert isinstance(res, NewsvendorResult)
            headline = f"Order {res.optimal_order_quantity:,.0f} units for an expected profit of ${res.expected_profit:,.2f} (Critical Fractile: {res.critical_fractile*100:.1f}%)."
            derivation = (
                f"Newsvendor Critical Fractile Formulation:\n"
                f"  Cost of Underage (Cu) = ${res.cost_of_underage:.2f}\n"
                f"  Cost of Overage  (Co) = ${res.cost_of_overage:.2f}\n"
                f"  Critical Fractile (CR) = Cu / (Cu + Co) = ${res.cost_of_underage:.2f} / (${res.cost_of_underage:.2f} + ${res.cost_of_overage:.2f}) = {res.critical_fractile:.4f}\n"
                f"  Z* = norm_ppf({res.critical_fractile:.4f}) = {res.z_score:.4f}\n"
                f"  Optimal Quantity Q* = Mean ({res.mean_demand:,.1f}) + Z* * StdDev ({res.std_demand:,.1f}) = {res.optimal_order_quantity:,.2f} units"
            )
            numeric_dict = {
                "Optimal Order Quantity (Q*)": f"{res.optimal_order_quantity:,.0f} units",
                "Critical Fractile (In-Stock Target)": f"{res.critical_fractile*100:.2f}%",
                "Cost of Underage (Lost Margin Cu)": f"${res.cost_of_underage:,.2f}",
                "Cost of Overage (Excess Loss Co)": f"${res.cost_of_overage:,.2f}",
                "Expected Total Profit": f"${res.expected_profit:,.2f}",
                "Expected Units Sold": f"{res.expected_sales:,.1f} units",
                "Expected Leftover Inventory": f"{res.expected_leftover:,.1f} units",
                "Expected Unmet Demand (Shortage)": f"{res.expected_shortage:,.1f} units",
                "Expected Value of Perfect Information (EVPI)": f"${res.evpi:,.2f}"
            }
            insights = [
                f"Risk Profile: Because Cu (${res.cost_of_underage:.2f}) {'exceeds' if res.cost_of_underage > res.cost_of_overage else 'is less than'} Co (${res.cost_of_overage:.2f}), optimal policy orders {'ABOVE' if res.optimal_order_quantity > (res.mean_demand or 0) else 'BELOW'} average demand to hedge against lost sales margin.",
                f"Value of Better Forecasting: Perfect demand information would yield up to an additional ${res.evpi:,.2f} in profit."
            ]

        elif model_type == InventoryModelType.MULTICRITERIA_CLASSIFICATION:
            assert isinstance(res, MulticriteriaABCResult)
            cnt_a = res.class_summary["A"]["count"]
            cnt_b = res.class_summary["B"]["count"]
            cnt_c = res.class_summary["C"]["count"]
            pct_adu_a = res.class_summary["A"]["pct_dollar_usage"]
            top_item = res.items[0]

            headline = (
                f"Classified {res.total_items} SKUs into Class A ({cnt_a}), Class B ({cnt_b}), and Class C ({cnt_c}). "
                f"Top-ranked priority item is {top_item.sku} (Weighted Score = {top_item.weighted_score:.6f}, Class {top_item.abc_class}); "
                f"Class A items represent {pct_adu_a:.1f}% of Total Annual Dollar Usage (${res.total_annual_dollar_usage:,.2f})."
            )
            weights_str = ", ".join([f"{k}: {v:.1f}% ({res.criteria_directions[k]})" for k, v in res.weights_pct.items()])
            ranked_lines = "\n".join([
                f"  #{it.rank:<2d} | {it.sku:<10s} | ADU=${it.annual_dollar_usage:>10,.2f} | Score={it.weighted_score:.6f} | Class {it.abc_class}"
                for it in res.items[:50]
            ])
            top_steps = build_top_sku_step_by_step_derivation(res)
            derivation = (
                f"Multicriteria ABC Classification (Min-Max Normalization + Weighted Scoring):\n"
                f"  1. Annual Dollar Usage = Annual Demand * Unit Cost\n"
                f"  2. Benefit Min-Max: x'_ij = (x_ij - min_j) / (max_j - min_j)  [0.0 if max_j == min_j]\n"
                f"     Cost Min-Max:    x'_ij = (max_j - x_ij) / (max_j - min_j)  [0.0 if max_j == min_j]\n"
                f"  3. Weighted Score:  S_i = sum_j (w_j * x'_ij)\n"
                f"     Active Weights (Sum = 100%): {weights_str}\n"
                f"  4. Threshold Rule ({res.threshold_method}): Class A = {res.class_a_threshold}, Class B = {res.class_b_threshold}\n\n"
                f"{top_steps['plain_text']}\n\n"
                f"Ranked SKU Results:\n{ranked_lines}"
            )
            numeric_dict = {
                "Total SKUs Classified": f"{res.total_items}",
                "Total Annual Dollar Usage": f"${res.total_annual_dollar_usage:,.2f}",
                "Top Priority SKU": f"{top_item.sku} (Score: {top_item.weighted_score:.6f})",
                "Class A Items": f"{cnt_a} ({res.class_summary['A']['pct_items']:.1f}% SKUs, {pct_adu_a:.1f}% ADU)",
                "Class B Items": f"{cnt_b} ({res.class_summary['B']['pct_items']:.1f}% SKUs, {res.class_summary['B']['pct_dollar_usage']:.1f}% ADU)",
                "Class C Items": f"{cnt_c} ({res.class_summary['C']['pct_items']:.1f}% SKUs, {res.class_summary['C']['pct_dollar_usage']:.1f}% ADU)",
            }
            insights = generate_multicriteria_managerial_insights(res)

        elif model_type == InventoryModelType.SALES_HITS_ABCD:
            assert isinstance(res, SalesHitsABCDResult)
            cs = res.class_summary
            if res.queried_item_record is not None:
                qr = res.queried_item_record
                headline = (
                    f"Item {qr['Item Number']} ({qr['Item Name']}) is classified as Final Multicriteria Class {qr['Multicriteria Class']} "
                    f"(Matrix {qr['Matrix Class']}: Sales Class {qr['Sales Class']}, Hits Class {qr['Hits Class']}) — "
                    f"Sales ${qr['Sales ($)']:,.2f} (Rank #{qr['Sales Rank']}), Hits {qr['Hits']:,.0f} (Rank #{qr['Hits Rank']}), "
                    f"Composite Score {qr['Composite Score']:.6f} (Rank #{qr['Composite Rank']} of {res.total_items}). "
                    f"[Provisional 50/50 Methodology]"
                )
            else:
                headline = (
                    f"Classified all {res.total_items} inventory items (${res.total_sales:,.2f} total sales, {res.total_hits:,.0f} total hits) "
                    f"into Class A ({cs['A']['count']} items, {cs['A']['pct_sales']:.2f}% sales), "
                    f"Class B ({cs['B']['count']} items, {cs['B']['pct_sales']:.2f}% sales), "
                    f"Class C ({cs['C']['count']} items, {cs['C']['pct_sales']:.2f}% sales), and "
                    f"Class D ({cs['D']['count']} items, {cs['D']['pct_sales']:.2f}% sales). "
                    f"[Provisional 50/50 Composite Methodology]"
                )

            item_detail_block = ""
            if res.queried_item_record is not None:
                qr = res.queried_item_record
                item_detail_block = (
                    f"\nQueried Item Verification (Item {qr['Item Number']} — {qr['Item Name']}):\n"
                    f"  Sales ($): ${qr['Sales ($)']:,.2f} | Sales Rank: #{qr['Sales Rank']} | Sales Share: {qr['Sales Share %']:.4f}% | Cum Sales: {qr['Cumulative Sales %']:.2f}% | Sales Class: {qr['Sales Class']}\n"
                    f"  Hits: {qr['Hits']:,.0f} | Hits Rank: #{qr['Hits Rank']} | Hits Share: {qr['Hits Share %']:.4f}% | Cum Hits: {qr['Cumulative Hits %']:.2f}% | Hits Class: {qr['Hits Class']}\n"
                    f"  Composite Score: {qr['Composite Score']:.6f} | Composite Rank: #{qr['Composite Rank']} | Cum Composite: {qr['Cumulative Composite %']:.2f}% | Multicriteria Class: {qr['Multicriteria Class']} (Matrix: {qr['Matrix Class']})\n"
                )

            summary_lines = "\n".join([
                f"  Class {c}: {cs[c]['count']:>3d} items ({cs[c]['pct_items']:>5.2f}%) | Sales=${cs[c]['total_sales']:>13,.2f} ({cs[c]['pct_sales']:>5.2f}%) | Hits={cs[c]['total_hits']:>6,.0f} ({cs[c]['pct_hits']:>5.2f}%)"
                for c in ("A", "B", "C", "D")
            ])
            derivation = (
                f"Sales ($) & Hits ABCD Multicriteria Classification [PROVISIONAL METHODOLOGY]:\n"
                f"  1. Sales Share_i = Sales_i / sum(Sales)  |  Hits Share_i = Hits_i / sum(Hits)\n"
                f"  2. Composite Score_i = {res.w_sales:.2f} * Sales Share_i + {res.w_hits:.2f} * Hits Share_i\n"
                f"  3. Pareto Cutoffs (Provisional): A <= {res.cutoffs[0]*100:.0f}%, B <= {res.cutoffs[1]*100:.0f}%, C <= {res.cutoffs[2]*100:.0f}%, D > {res.cutoffs[2]*100:.0f}%\n"
                f"{item_detail_block}\n"
                f"Portfolio ABCD Summary ({res.total_items} items, Total Sales = ${res.total_sales:,.2f}, Total Hits = {res.total_hits:,.0f}):\n"
                f"{summary_lines}"
            )
            numeric_dict = {
                "Total Items Classified": f"{res.total_items:,}",
                "Total Portfolio Sales": f"${res.total_sales:,.2f}",
                "Total Pick Hits": f"{res.total_hits:,.0f}",
                "Class A Items": f"{cs['A']['count']} ({cs['A']['pct_items']:.2f}% items, {cs['A']['pct_sales']:.2f}% sales)",
                "Class B Items": f"{cs['B']['count']} ({cs['B']['pct_items']:.2f}% items, {cs['B']['pct_sales']:.2f}% sales)",
                "Class C Items": f"{cs['C']['count']} ({cs['C']['pct_items']:.2f}% items, {cs['C']['pct_sales']:.2f}% sales)",
                "Class D Items": f"{cs['D']['count']} ({cs['D']['pct_items']:.2f}% items, {cs['D']['pct_sales']:.2f}% sales)",
            }
            insights = [
                f"**Provisional Methodology Notice:** Current ABCD classifications use the preserved provisional 50/50 composite-score Pareto rules (70%/90%/98% cutoffs) pending final BAN 517 lecture specification.",
                f"**Class A Portfolio Concentration ({cs['A']['count']} items — {cs['A']['pct_items']:.2f}% of catalog):** Drives **${cs['A']['total_sales']:,.2f} ({cs['A']['pct_sales']:.2f}%)** of total sales and **{cs['A']['total_hits']:,.0f} ({cs['A']['pct_hits']:.2f}%)** of pick hits. Implement continuous review `(s, Q)`, weekly cycle counting (>=99.5% IRA), Golden Zone warehouse slotting, and suggested 95%–99% cycle service levels *(Management Recommendation — not a mathematically optimized service level)*.",
                f"**Class B Control Policy ({cs['B']['count']} items — ${cs['B']['total_sales']:,.2f}, {cs['B']['pct_sales']:.2f}% sales):** Manage via periodic review `(R, S)` or automated reorder-point controls with monthly cycle counts and suggested 90%–95% service levels *(Management Recommendation)*.",
                f"**Class C & D Long Tail ({cs['C']['count']} Class C + {cs['D']['count']} Class D = {cs['C']['count'] + cs['D']['count']} items, {cs['C']['pct_sales'] + cs['D']['pct_sales']:.2f}% sales):** Simplify replenishment using min-max / two-bin bulk ordering for Class C and review the {cs['D']['count']} Class D items (${cs['D']['total_sales']:,.2f}, {cs['D']['pct_sales']:.2f}% sales) for SKU rationalization, make-to-order conversion, or clearance.",
            ]

        # Audit formatting
        audit_lines = [f"[{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.message}" for c in verification.checks]

        # Assemble markdown report
        extra_md_sections = []
        if model_type == InventoryModelType.QUANTITY_DISCOUNT and isinstance(res, QuantityDiscountResult):
            qd_rows = [
                "| Tier | Quantity Range | Unit Price | Tier Holding Cost (H) | Unconstrained EOQ | EOQ Feasible? | Candidate Qty (Q) | Purchasing Cost | Ordering Cost | Holding Cost | Total Annual Cost | Status |",
                "|:---:|:---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|",
            ]
            for t in res.tiers:
                rng_str = f"{t.min_qty:,.0f} – {t.max_qty:,.0f}" if t.max_qty is not None else f"{t.min_qty:,.0f}+"
                eoq_in_range = (t.eoq_unconstrained >= t.min_qty) and (t.max_qty is None or t.eoq_unconstrained <= t.max_qty)
                if eoq_in_range:
                    feas_lbl = "Yes (EOQ)"
                elif t.eoq_unconstrained < t.min_qty:
                    feas_lbl = "No (Breakpoint)"
                else:
                    feas_lbl = "No (> Max)"
                status_lbl = "**OPTIMAL**" if t.tier_id == res.optimal_tier_id else ("Feasible" if t.is_feasible else "Infeasible")
                qd_rows.append(
                    f"| Tier {t.tier_id} | {rng_str} | ${t.unit_price:,.2f} | ${t.holding_cost:,.2f} | "
                    f"{t.eoq_unconstrained:,.2f} | {feas_lbl} | {t.candidate_qty:,.2f} | "
                    f"${t.annual_purchase_cost:,.2f} | ${t.annual_ordering_cost:,.2f} | ${t.annual_holding_cost:,.2f} | "
                    f"**${t.total_annual_cost:,.2f}** | {status_lbl} |"
                )
            extra_md_sections.append("## Pricing Tier Comparison Table\n\n" + "\n".join(qd_rows))

        if model_type == InventoryModelType.MULTICRITERIA_CLASSIFICATION and isinstance(res, MulticriteriaABCResult):
            top_steps_md = build_top_sku_step_by_step_derivation(res)["markdown"]
            md_table_rows = [
                "| Rank | SKU | Annual Demand | Unit Cost ($) | Annual Dollar Usage ($) | Lead Time | Criticality | Variability | Weighted Score | ABC Class |",
                "|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---:|",
            ]
            for it in res.items:
                md_table_rows.append(
                    f"| {it.rank} | {it.sku} | {it.annual_demand:,.0f} | ${it.unit_cost:,.2f} | ${it.annual_dollar_usage:,.2f} | "
                    f"{it.lead_time:g} | {it.item_criticality:g} | {it.demand_variability:.2f} | {it.weighted_score:.6f} | **{it.abc_class}** |"
                )
            extra_md_sections.append(top_steps_md)
            extra_md_sections.append("## Ranked Multicriteria ABC Classification Table\n\n" + "\n".join(md_table_rows))

        if model_type == InventoryModelType.SALES_HITS_ABCD and isinstance(res, SalesHitsABCDResult):
            sh_rows = [
                "| Class | Item Count | % of Items | Total Sales ($) | % of Sales | Total Hits | % of Hits |",
                "|:---:|---:|---:|---:|---:|---:|---:|",
            ]
            for _, sr in res.summary_df.iterrows():
                sh_rows.append(
                    f"| **{sr['Class']}** | {sr['Item Count']} | {sr['% of Items']} | {sr['Total Sales ($)']} | {sr['% of Sales']} | {sr['Total Hits']} | {sr['% of Hits']} |"
                )
            extra_md_sections.append("## Sales & Hits ABCD Portfolio Summary (Provisional 50/50 Methodology)\n\n" + "\n".join(sh_rows))

        report_sections = [
            f"# Supply Chain Inventory Decision Report",
            f"**Customer Query:** \"{question}\"\n",
            f"## 1. Executive Recommendation",
            f"> **{headline}**\n",
            f"## 2. Decision Model & Pipeline",
            f"- **Model Selected:** {model_type.value}",
            f"- **Model Identification Confidence (Routing Heuristic):** {model_id.confidence*100:.0f}% *(Note: Model identification confidence reflects keyword/intent routing certainty only — it is NOT a measure of mathematical calculation accuracy. All calculations are deterministic and audited below.)*",
            f"- **Identification Logic:** {model_id.reasoning}\n",
            f"## 3. Mathematical Formulation & Calculation",
            f"```text\n{derivation}\n```\n",
            *extra_md_sections,
            f"## 4. Key Supply Chain Performance Indicators",
            "\n".join([f"- **{k}:** {v}" for k, v in numeric_dict.items()]),
            f"\n## 5. Verification & Mathematical Sanity Audit",
            "\n".join([f"- {line}" for line in audit_lines]),
            f"\n## 6. Managerial Insights, SKU Risk Assessments & Policy Recommendations",
            "\n".join([f"- {insight}" for insight in insights])
        ]
        formatted_report = "\n\n".join(report_sections)

        return AgentExplanation(
            headline_recommendation=headline,
            mathematical_derivation=derivation,
            numeric_breakdown=numeric_dict,
            managerial_insights=insights,
            verification_audit=audit_lines,
            formatted_report=formatted_report
        )

    # =================================================================
    # Complete Pipeline Runner
    # =================================================================

    def process_question(
        self,
        question: str,
        uploaded_items: Optional[List[Dict[str, Any]]] = None,
        uploaded_sales_hits_df: Optional[Any] = None,
    ) -> AgentResponse:
        """
        Executes the entire 7-stage architecture:
        Customer Question → Identify Model → Extract Inputs → Select Python Tool → Calculate → Verify → Explain
        """
        pipeline_trace = []
        pipeline_trace.append(f"[Stage 1 - Input]: Received question: '{question}'")
        if uploaded_items:
            pipeline_trace.append(f"[Stage 1b - Session Context]: {len(uploaded_items)} uploaded 6-column SKU records available.")
        if uploaded_sales_hits_df is not None and len(uploaded_sales_hits_df) > 0:
            pipeline_trace.append(f"[Stage 1b - Session Context]: {len(uploaded_sales_hits_df)} uploaded Sales & Hits ABCD records available.")

        # 1. Identify Model
        model_id = self.identify_model(
            question,
            has_uploaded_items=bool(uploaded_items),
            has_sales_hits_data=bool(uploaded_sales_hits_df is not None and len(uploaded_sales_hits_df) > 0),
        )
        pipeline_trace.append(f"[Stage 2 - Identify Model]: Classified as '{model_id.selected_model.value}' (Confidence: {model_id.confidence*100:.0f}%)")

        # 2. Extract Inputs
        input_ext = self.extract_inputs(
            question,
            model_id.selected_model,
            uploaded_items=uploaded_items,
            uploaded_sales_hits_df=uploaded_sales_hits_df,
        )
        pipeline_trace.append(f"[Stage 3 - Extract Inputs]: Extracted {len(input_ext.extracted_params)} parameters. Missing: {input_ext.missing_required_params or 'None'}")

        # If critical required parameters are missing, handle gracefully
        if input_ext.missing_required_params:
            missing_str = ", ".join(input_ext.missing_required_params)
            err_msg = f"Cannot calculate {model_id.selected_model.value} because required input(s) are missing: {missing_str}."
            tool_res = ToolExecutionResult(
                model_type=model_id.selected_model,
                tool_name="N/A",
                raw_result=None,
                is_success=False,
                error_message=err_msg
            )
            verification = VerificationSummary(
                model_type=model_id.selected_model,
                all_passed=False,
                checks=[VerificationCheck("Required Inputs", False, f"Missing: {missing_str}", "ERROR")],
                audit_notes=["Query lacked essential numerical parameters."]
            )
            explanation = self.explain(question, model_id, input_ext, tool_res, verification)
            return AgentResponse(
                customer_question=question,
                model_identification=model_id,
                input_extraction=input_ext,
                tool_execution=tool_res,
                verification=verification,
                explanation=explanation,
                execution_pipeline_trace=pipeline_trace
            )

        # 3. Select Tool
        tool_fn, tool_name = self.select_tool(model_id.selected_model)
        pipeline_trace.append(f"[Stage 4 - Select Tool]: Selected Python tool '{tool_name}' in inventory_tools")

        # 4. Calculate
        tool_res = self.calculate(tool_fn, tool_name, model_id.selected_model, input_ext.extracted_params)
        pipeline_trace.append(f"[Stage 5 - Calculate]: Calculation executed ({'Success' if tool_res.is_success else 'Failed'})")

        # 5. Verify
        verification = self.verify(model_id.selected_model, input_ext.extracted_params, tool_res)
        pipeline_trace.append(f"[Stage 6 - Verify]: Audit complete ({len(verification.checks)} checks, All Passed: {verification.all_passed})")

        # 6. Explain
        explanation = self.explain(question, model_id, input_ext, tool_res, verification)
        pipeline_trace.append(f"[Stage 7 - Explain]: Decision report synthesized.")

        return AgentResponse(
            customer_question=question,
            model_identification=model_id,
            input_extraction=input_ext,
            tool_execution=tool_res,
            verification=verification,
            explanation=explanation,
            execution_pipeline_trace=pipeline_trace
        )

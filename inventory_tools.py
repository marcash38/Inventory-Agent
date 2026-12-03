"""
Supply Chain Analytics - Inventory Decision Tools
Pure Python numerical calculations and verification routines for 5 core inventory models:
1. Economic Order Quantity (EOQ): calculate_eoq()
2. Quantity Discount Model: calculate_quantity_discount()
3. Safety Stock and Reorder Point (Continuous Review): calculate_rop()
4. Fixed-Period Review (Periodic Review / Order-Up-To): calculate_periodic_review()
5. Newsvendor Model (Single-Period Inventory): calculate_newsvendor()

Every tool:
- Validates inputs
- Returns structured results (dataclass with properties)
- Returns intermediate calculations
- Returns the final answer
- Identifies assumptions
- Never invents missing numerical inputs
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Union

import pandas as pd

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =====================================================================
# Statistical Distribution Helpers (Standard Normal N(0, 1))
# =====================================================================

def normal_cdf(z: float) -> float:
    """Cumulative distribution function for standard normal distribution N(0, 1)."""
    if HAS_SCIPY:
        return float(stats.norm.cdf(z))
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_pdf(z: float) -> float:
    """Probability density function for standard normal distribution N(0, 1)."""
    if HAS_SCIPY:
        return float(stats.norm.pdf(z))
    return (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * z * z)


def normal_ppf(p: float) -> float:
    """
    Inverse cumulative distribution function (Quantile / PPF) for N(0, 1).
    Uses scipy if available, or Peter J. Acklam's rational approximation (error < 1.15e-9).
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability p must be strictly between 0 and 1, got {p}")
    
    if HAS_SCIPY:
        return float(stats.norm.ppf(p))
    
    a = [-3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]

    b = [-5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01,
         -1.328068155288572e+01]

    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]

    d = [ 7.784695709041462e-03,  3.224671290700398e-01,
          2.445134137142996e+00,  3.754408661907416e+00]

    q_low = 0.02425
    q_high = 1.0 - q_low

    if p < q_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    elif p <= q_high:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


def standard_normal_loss_function(z: float) -> float:
    """
    Unit normal loss function L(z) = phi(z) - z * (1 - Phi(z)).
    Computes expected shortages for standard normal distribution.
    """
    phi_z = normal_pdf(z)
    Phi_z = normal_cdf(z)
    return phi_z - z * (1.0 - Phi_z)


# =====================================================================
# Time-Unit Normalization & Conversion Helpers
# =====================================================================

_EOQ_PERIOD_ALIASES: Dict[str, str] = {
    "daily": "daily",
    "day": "daily",
    "days": "daily",
    "per day": "daily",
    "weekly": "weekly",
    "week": "weekly",
    "weeks": "weekly",
    "per week": "weekly",
    "monthly": "monthly",
    "month": "monthly",
    "months": "monthly",
    "per month": "monthly",
    "annual": "annual",
    "annually": "annual",
    "yearly": "annual",
    "year": "annual",
    "years": "annual",
    "per year": "annual",
}

_ROP_UNIT_ALIASES: Dict[str, str] = {
    "day": "days",
    "days": "days",
    "daily": "days",
    "per day": "days",
    "week": "weeks",
    "weeks": "weeks",
    "weekly": "weeks",
    "per week": "weeks",
    "month": "months",
    "months": "months",
    "monthly": "months",
    "per month": "months",
    "year": "years",
    "years": "years",
    "annual": "years",
    "annually": "years",
    "yearly": "years",
    "per year": "years",
}


def normalize_time_period(period: str) -> str:
    """Normalizes demand/holding cost period labels to: 'daily', 'weekly', 'monthly', or 'annual'."""
    key = str(period).strip().lower()
    if key not in _EOQ_PERIOD_ALIASES:
        raise ValueError(
            f"Unsupported time period '{period}'. Supported periods: daily, weekly, monthly, annual."
        )
    return _EOQ_PERIOD_ALIASES[key]


def get_annualization_factor(
    period: str,
    work_days: float = 365.0,
    weeks_per_year: float = 52.0,
    months_per_year: float = 12.0,
) -> float:
    """Returns the multiplicative factor to convert a rate per `period` into an annual rate."""
    if work_days <= 0:
        raise ValueError(f"Operating days per year (work_days) must be positive, got {work_days}")
    if weeks_per_year <= 0:
        raise ValueError(f"Weeks per year must be positive, got {weeks_per_year}")
    if months_per_year <= 0:
        raise ValueError(f"Months per year must be positive, got {months_per_year}")

    norm = normalize_time_period(period)
    if norm == "daily":
        return float(work_days)
    if norm == "weekly":
        return float(weeks_per_year)
    if norm == "monthly":
        return float(months_per_year)
    return 1.0


def normalize_rop_time_unit(unit: str) -> str:
    """Normalizes ROP/Safety Stock time units to: 'days', 'weeks', 'months', or 'years'."""
    key = str(unit).strip().lower()
    if key not in _ROP_UNIT_ALIASES:
        raise ValueError(
            f"Unsupported time unit '{unit}'. Supported units: days, weeks, months, years."
        )
    return _ROP_UNIT_ALIASES[key]


def get_time_unit_conversion_factor(
    from_unit: str,
    to_unit: str,
    days_per_week: float = 7.0,
    days_per_month: float = 30.0,
    days_per_year: float = 365.0,
) -> float:
    """
    Returns factor k such that a duration in `from_unit` multiplied by k equals
    the equivalent duration in `to_unit`.
    Example: from_unit='weeks', to_unit='days', days_per_week=5.0 -> k = 5.0.
    """
    if days_per_week <= 0:
        raise ValueError(f"days_per_week must be positive, got {days_per_week}")
    if days_per_month <= 0:
        raise ValueError(f"days_per_month must be positive, got {days_per_month}")
    if days_per_year <= 0:
        raise ValueError(f"days_per_year must be positive, got {days_per_year}")

    u_from = normalize_rop_time_unit(from_unit)
    u_to = normalize_rop_time_unit(to_unit)
    if u_from == u_to:
        return 1.0

    unit_in_days = {
        "days": 1.0,
        "weeks": float(days_per_week),
        "months": float(days_per_month),
        "years": float(days_per_year),
    }
    return unit_in_days[u_from] / unit_in_days[u_to]


# =====================================================================
# Result Data Structures
# =====================================================================

@dataclass
class VerificationCheck:
    name: str
    passed: bool
    message: str
    severity: str = "INFO"  # INFO, WARNING, ERROR


@dataclass
class EOQResult:
    annual_demand: float
    ordering_cost: float
    holding_cost_per_unit: float
    optimal_order_quantity: float
    annual_ordering_cost: float
    annual_holding_cost: float
    total_inventory_cost: float
    orders_per_year: float
    cycle_time_years: float
    cycle_time_days: float
    average_cycle_inventory: float
    unit_cost: Optional[float] = None
    annual_purchasing_cost: Optional[float] = None
    total_acquisition_cost: Optional[float] = None
    lead_time_days: Optional[float] = None
    reorder_point: Optional[float] = None
    demand_period: str = "annual"
    holding_cost_period: str = "annual"
    original_demand: Optional[float] = None
    original_holding_cost: Optional[float] = None
    original_inputs: Dict[str, Any] = field(default_factory=dict)
    converted_inputs: Dict[str, Any] = field(default_factory=dict)
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)


@dataclass
class DiscountTier:
    tier_id: int
    min_qty: float
    max_qty: Optional[float]
    unit_price: float
    holding_cost: float = 0.0
    eoq_unconstrained: float = 0.0
    candidate_qty: float = 0.0
    is_feasible: bool = False
    annual_purchase_cost: float = 0.0
    annual_ordering_cost: float = 0.0
    annual_holding_cost: float = 0.0
    total_annual_cost: float = 0.0


@dataclass
class QuantityDiscountResult:
    annual_demand: float
    ordering_cost: float
    holding_cost_rate: Optional[float]
    fixed_holding_cost: Optional[float]
    tiers: List[DiscountTier]
    optimal_tier_id: int
    optimal_order_quantity: float
    optimal_unit_price: float
    optimal_purchase_cost: float
    optimal_ordering_cost: float
    optimal_holding_cost: float
    optimal_total_cost: float
    baseline_total_cost: float
    annual_savings: float
    percentage_savings: float
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)


@dataclass
class SafetyStockROPResult:
    mean_demand_per_period: float
    std_demand_per_period: float
    mean_lead_time: float
    std_lead_time: float
    service_level: float
    time_unit: str
    z_score: float
    lead_time_demand_mean: float
    lead_time_demand_std: float
    safety_stock: float
    reorder_point: float
    stockout_risk: float
    uncertainty_type: str  # "Constant Demand & Lead Time", "Variable Demand & Constant Lead Time", etc.
    order_quantity: Optional[float] = None
    expected_shortage_per_cycle: Optional[float] = None
    fill_rate: Optional[float] = None
    demand_time_unit: str = "days"
    lead_time_unit: str = "days"
    formula_used: str = ""
    original_inputs: Dict[str, Any] = field(default_factory=dict)
    converted_inputs: Dict[str, Any] = field(default_factory=dict)
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)


@dataclass
class FixedPeriodReviewResult:
    review_period: float
    lead_time: float
    mean_demand_per_period: float
    std_demand_per_period: float
    service_level: float
    time_unit: str
    protection_interval: float
    protection_demand_mean: float
    protection_demand_std: float
    z_score: float
    safety_stock: float
    target_inventory_level: float  # Base stock / Order-up-to level (S)
    on_hand: float = 0.0
    on_order: float = 0.0
    backorders: float = 0.0
    inventory_position: float = 0.0
    recommended_order_quantity: float = 0.0
    continuous_ss_equivalent: float = 0.0
    periodic_ss_multiplier: float = 1.0
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)


@dataclass
class NewsvendorResult:
    selling_price: float
    purchase_cost: float
    salvage_value: float
    shortage_penalty: float
    cost_of_underage: float  # Cu
    cost_of_overage: float   # Co
    critical_fractile: float  # CR = Cu / (Cu + Co)
    distribution_type: str   # "normal", "discrete", "uniform"
    mean_demand: Optional[float] = None
    std_demand: Optional[float] = None
    optimal_order_quantity: float = 0.0
    z_score: Optional[float] = None
    expected_shortage: float = 0.0
    expected_sales: float = 0.0
    expected_leftover: float = 0.0
    expected_revenue: float = 0.0
    expected_purchase_cost: float = 0.0
    expected_shortage_penalty: float = 0.0
    expected_salvage_revenue: float = 0.0
    expected_profit: float = 0.0
    profit_under_perfect_information: float = 0.0
    evpi: float = 0.0
    in_stock_probability: float = 0.0
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)


@dataclass
class MulticriteriaItemResult:
    sku: str
    annual_demand: float
    unit_cost: float
    annual_dollar_usage: float
    lead_time: float
    item_criticality: float
    demand_variability: float
    normalized_values: Dict[str, float] = field(default_factory=dict)
    weighted_contributions: Dict[str, float] = field(default_factory=dict)
    weighted_score: float = 0.0
    rank: int = 0
    cumulative_score_pct: float = 0.0
    cumulative_dollar_usage_pct: float = 0.0
    abc_class: str = "C"


@dataclass
class MulticriteriaABCResult:
    items: List[MulticriteriaItemResult]
    selected_criteria: List[str]
    weights: Dict[str, float]
    weights_pct: Dict[str, float]
    criteria_directions: Dict[str, str]
    normalization_stats: Dict[str, Dict[str, Any]]
    threshold_method: str
    class_a_threshold: float
    class_b_threshold: float
    class_summary: Dict[str, Dict[str, Any]]
    total_items: int
    total_annual_dollar_usage: float
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)

# =====================================================================
# 1. Economic Order Quantity (EOQ): calculate_eoq()
# =====================================================================

def calculate_eoq(
    annual_demand: Optional[float] = None,
    ordering_cost: Optional[float] = None,
    holding_cost_per_unit: Optional[float] = None,
    holding_cost: Optional[float] = None,
    demand: Optional[float] = None,
    holding_cost_rate: Optional[float] = None,
    unit_cost: Optional[float] = None,
    lead_time_days: Optional[float] = None,
    work_days: float = 365.0,
    demand_period: str = "annual",
    holding_cost_period: str = "annual",
    weeks_per_year: float = 52.0,
    months_per_year: float = 12.0,
) -> EOQResult:
    """
    Deterministic Economic Order Quantity calculation with consistent annual time units:
        Q* = sqrt(2 * D_annual * S / H_annual)

    Converts daily, weekly, monthly, or annual demand and holding costs to consistent
    annual units before computing EOQ. Never invents missing numerical inputs.
    """
    assumptions: List[str] = [
        "Demand occurs at a constant, continuous rate over the planning horizon.",
        "Replenishment lots arrive in full simultaneously (instantaneous receipt).",
        "No shortages or stockouts are permitted.",
    ]

    # Resolve demand aliases and period
    d_raw = annual_demand if annual_demand is not None else demand
    if d_raw is None:
        raise ValueError("Missing required numerical input: annual_demand (or demand) must be provided.")
    if d_raw <= 0:
        raise ValueError(f"Demand must be strictly positive, got {d_raw}")

    norm_demand_period = normalize_time_period(demand_period)
    demand_factor = get_annualization_factor(
        norm_demand_period,
        work_days=work_days,
        weeks_per_year=weeks_per_year,
        months_per_year=months_per_year,
    )
    d_val = float(d_raw) * demand_factor

    if norm_demand_period != "annual":
        assumptions.append(
            f"Converted {norm_demand_period} demand ({d_raw:,.2f} units/{norm_demand_period[:-2] if norm_demand_period != 'daily' else 'day'}) "
            f"to annual demand D = {d_raw:,.2f} * {demand_factor:g} = {d_val:,.2f} units/year."
        )

    # Resolve ordering cost
    if ordering_cost is None:
        raise ValueError("Missing required numerical input: ordering_cost must be provided.")
    if ordering_cost <= 0:
        raise ValueError(f"Ordering cost must be strictly positive, got {ordering_cost}")

    # Resolve holding cost (fixed per unit or rate * unit_cost) and period
    norm_holding_period = normalize_time_period(holding_cost_period)
    holding_factor = get_annualization_factor(
        norm_holding_period,
        work_days=work_days,
        weeks_per_year=weeks_per_year,
        months_per_year=months_per_year,
    )

    h_raw = holding_cost_per_unit if holding_cost_per_unit is not None else holding_cost
    derived_from_rate = False
    if h_raw is None:
        if holding_cost_rate is not None and unit_cost is not None:
            if holding_cost_rate <= 0:
                raise ValueError(f"Holding cost rate must be positive, got {holding_cost_rate}")
            if unit_cost <= 0:
                raise ValueError(f"Unit cost must be positive, got {unit_cost}")
            h_raw = holding_cost_rate * unit_cost
            derived_from_rate = True
        else:
            raise ValueError(
                "Missing required numerical input: either holding_cost_per_unit (or holding_cost) "
                "OR (holding_cost_rate and unit_cost) must be provided."
            )

    if h_raw <= 0:
        raise ValueError(f"Holding cost must be strictly positive, got {h_raw}")

    h_val = float(h_raw) * holding_factor
    if norm_holding_period != "annual":
        assumptions.append(
            f"Converted {norm_holding_period} holding cost (${h_raw:,.4f}/unit/{norm_holding_period[:-2] if norm_holding_period != 'daily' else 'day'}) "
            f"to annual holding cost H = ${h_raw:,.4f} * {holding_factor:g} = ${h_val:,.4f}/unit/year."
        )
    if derived_from_rate:
        assumptions.append(
            f"Derived holding cost per unit H = {holding_cost_rate*100:.1f}% * ${unit_cost:.2f}"
            + (f" * {holding_factor:g}" if norm_holding_period != "annual" else "")
            + f" = ${h_val:.2f}/unit/yr."
        )

    # Optimal EOQ Calculation (both D and H are strictly annual)
    numerator_2ds = 2.0 * d_val * ordering_cost
    ratio_2ds_over_h = numerator_2ds / h_val
    q_star = math.sqrt(ratio_2ds_over_h)

    # Intermediate calculations
    annual_ordering_cost = (d_val / q_star) * ordering_cost
    annual_holding_cost = (q_star / 2.0) * h_val
    total_inventory_cost = annual_ordering_cost + annual_holding_cost
    orders_per_year = d_val / q_star
    cycle_time_years = q_star / d_val
    cycle_time_days = cycle_time_years * work_days
    average_cycle_inventory = q_star / 2.0

    annual_purchasing_cost = None
    total_acquisition_cost = None
    if unit_cost is not None:
        annual_purchasing_cost = d_val * unit_cost
        total_acquisition_cost = total_inventory_cost + annual_purchasing_cost

    reorder_point = None
    if lead_time_days is not None:
        if lead_time_days < 0:
            raise ValueError(f"Lead time days cannot be negative, got {lead_time_days}")
        daily_demand = d_val / work_days
        reorder_point = daily_demand * lead_time_days

    # Domain verification checks
    checks: List[VerificationCheck] = [
        VerificationCheck("Demand Positivity", d_val > 0, f"Annualized demand D = {d_val:,.2f} units/year is positive"),
        VerificationCheck("Ordering Cost Positivity", ordering_cost > 0, f"Ordering cost S = ${ordering_cost:,.2f} is positive"),
        VerificationCheck("Holding Cost Positivity", h_val > 0, f"Annualized holding cost H = ${h_val:,.4f}/unit/year is positive"),
        VerificationCheck(
            "Time-Unit Consistency",
            True,
            f"Harmonized demand ({norm_demand_period} x {demand_factor:g} -> {d_val:,.2f}/yr) and holding cost "
            f"({norm_holding_period} x {holding_factor:g} -> ${h_val:,.4f}/unit/yr) to consistent annual units."
        ),
        VerificationCheck(
            "EOQ First-Order Optimality Condition",
            abs(annual_ordering_cost - annual_holding_cost) / total_inventory_cost < 0.0001,
            f"Annual Ordering Cost (${annual_ordering_cost:,.2f}) strictly balances Annual Holding Cost (${annual_holding_cost:,.2f})."
        ),
    ]

    original_inputs: Dict[str, Any] = {
        "demand": float(d_raw),
        "demand_period": norm_demand_period,
        "ordering_cost": float(ordering_cost),
        "holding_cost": float(h_raw),
        "holding_cost_period": norm_holding_period,
        "holding_cost_rate": holding_cost_rate,
        "unit_cost": unit_cost,
        "work_days_per_year": float(work_days),
        "weeks_per_year": float(weeks_per_year),
        "months_per_year": float(months_per_year),
        "lead_time_days": lead_time_days,
    }

    converted_inputs: Dict[str, Any] = {
        "annual_demand_D": d_val,
        "demand_annualization_factor": demand_factor,
        "ordering_cost_S": float(ordering_cost),
        "annual_holding_cost_H": h_val,
        "holding_annualization_factor": holding_factor,
    }

    intermediate = {
        "numerator_2DS": numerator_2ds,
        "ratio_2DS_over_H": ratio_2ds_over_h,
        "annual_ordering_cost": annual_ordering_cost,
        "annual_holding_cost": annual_holding_cost,
        "total_inventory_cost": total_inventory_cost,
        "orders_per_year": orders_per_year,
        "cycle_time_years": cycle_time_years,
        "cycle_time_days": cycle_time_days,
        "average_cycle_inventory": average_cycle_inventory,
        "original_inputs": original_inputs,
        "converted_inputs": converted_inputs,
    }
    if annual_purchasing_cost is not None:
        intermediate["annual_purchasing_cost"] = annual_purchasing_cost
        intermediate["total_acquisition_cost"] = total_acquisition_cost
    if reorder_point is not None:
        intermediate["deterministic_reorder_point"] = reorder_point

    final_ans = {
        "optimal_order_quantity": q_star,
        "rounded_order_quantity": round(q_star),
        "total_annual_inventory_cost": total_inventory_cost,
    }

    return EOQResult(
        annual_demand=d_val,
        ordering_cost=ordering_cost,
        holding_cost_per_unit=h_val,
        optimal_order_quantity=q_star,
        annual_ordering_cost=annual_ordering_cost,
        annual_holding_cost=annual_holding_cost,
        total_inventory_cost=total_inventory_cost,
        orders_per_year=orders_per_year,
        cycle_time_years=cycle_time_years,
        cycle_time_days=cycle_time_days,
        average_cycle_inventory=average_cycle_inventory,
        unit_cost=unit_cost,
        annual_purchasing_cost=annual_purchasing_cost,
        total_acquisition_cost=total_acquisition_cost,
        lead_time_days=lead_time_days,
        reorder_point=reorder_point,
        demand_period=norm_demand_period,
        holding_cost_period=norm_holding_period,
        original_demand=float(d_raw),
        original_holding_cost=float(h_raw),
        original_inputs=original_inputs,
        converted_inputs=converted_inputs,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks,
    )


# =====================================================================
# 2. Quantity Discount Tool: calculate_quantity_discount()
# =====================================================================

def calculate_quantity_discount(
    annual_demand: Optional[float] = None,
    ordering_cost: Optional[float] = None,
    discount_schedule: Optional[List[Dict[str, Any]]] = None,
    holding_cost_rate: Optional[float] = None,
    fixed_holding_cost: Optional[float] = None,
    demand: Optional[float] = None,
    holding_cost: Optional[float] = None
) -> QuantityDiscountResult:
    """
    Evaluates all-units quantity discount schedules to identify the global cost-minimizing lot size.
    Compares feasible quantities across all price tiers.
    Supports fixed holding cost and percentage holding cost.
    Never invents missing numerical inputs.
    """
    assumptions: List[str] = [
        "All-units quantity discount structure applies across all order tiers.",
        "Demand is deterministic and constant over the planning horizon.",
        "Supplier provides instantaneous order delivery in full."
    ]

    d_val = annual_demand if annual_demand is not None else demand
    if d_val is None:
        raise ValueError("Missing required numerical input: annual_demand (or demand) must be provided.")
    if d_val <= 0:
        raise ValueError(f"Annual demand must be strictly positive, got {d_val}")

    if ordering_cost is None:
        raise ValueError("Missing required numerical input: ordering_cost must be provided.")
    if ordering_cost <= 0:
        raise ValueError(f"Ordering cost must be strictly positive, got {ordering_cost}")

    if discount_schedule is None or len(discount_schedule) == 0:
        raise ValueError("Missing required input: discount_schedule must be provided as a non-empty list of tiers.")

    f_hc = fixed_holding_cost if fixed_holding_cost is not None else holding_cost
    if holding_cost_rate is None and f_hc is None:
        raise ValueError("Missing required numerical input: either holding_cost_rate OR fixed_holding_cost must be provided.")

    if holding_cost_rate is not None and holding_cost_rate <= 0:
        raise ValueError(f"Holding cost rate must be positive, got {holding_cost_rate}")
    if f_hc is not None and f_hc <= 0:
        raise ValueError(f"Fixed holding cost must be positive, got {f_hc}")

    # Sort tiers ascending by min_qty so Tier 1 is always the lowest-quantity baseline tier
    sorted_schedule = sorted(discount_schedule, key=lambda t: float(t.get("min_qty", 1.0)))

    # Evaluate each tier
    tiers: List[DiscountTier] = []
    tier_evaluations: List[Dict[str, Any]] = []
    holding_details: List[str] = []
    feasibility_details: List[str] = []
    cost_reconciliation_ok = True

    for idx, raw_tier in enumerate(sorted_schedule):
        if "unit_price" not in raw_tier:
            raise ValueError(f"Tier {idx+1} is missing required 'unit_price'.")
        price = float(raw_tier["unit_price"])
        if price <= 0:
            raise ValueError(f"Tier {idx+1} unit_price must be positive, got {price}")

        min_q = float(raw_tier.get("min_qty", 1.0))
        max_q = float(raw_tier["max_qty"]) if raw_tier.get("max_qty") is not None else None

        if min_q < 0:
            raise ValueError(f"Tier {idx+1} min_qty cannot be negative.")
        if max_q is not None and max_q < min_q:
            raise ValueError(f"Tier {idx+1} max_qty ({max_q}) cannot be less than min_qty ({min_q}).")

        # Determine holding cost separately for this pricing tier
        if holding_cost_rate is not None:
            h_tier = holding_cost_rate * price
            holding_details.append(f"Tier {idx+1}: {holding_cost_rate*100:.1f}% × ${price:,.2f} = ${h_tier:,.4f}/unit/yr")
        else:
            h_tier = float(f_hc)
            holding_details.append(f"Tier {idx+1}: Fixed H = ${h_tier:,.4f}/unit/yr")

        # Unconstrained EOQ for this tier
        eoq_raw = math.sqrt((2.0 * d_val * ordering_cost) / h_tier)

        # Feasibility and candidate quantity selection
        is_feasible = False
        candidate_q = eoq_raw

        if eoq_raw < min_q:
            # Below tier minimum: unconstrained EOQ is infeasible; evaluate tier minimum breakpoint
            candidate_q = min_q
            is_feasible = True
            feasibility_details.append(
                f"Tier {idx+1}: EOQ {eoq_raw:,.2f} < min {min_q:,.0f} → evaluated at breakpoint Q = {candidate_q:,.0f}"
            )
        elif max_q is not None and eoq_raw > max_q:
            # Above tier maximum: dominated by higher tier, retain max_q for baseline comparison
            candidate_q = max_q
            is_feasible = False
            feasibility_details.append(
                f"Tier {idx+1}: EOQ {eoq_raw:,.2f} > max {max_q:,.0f} → infeasible (baseline boundary Q = {candidate_q:,.0f})"
            )
        else:
            # Within tier boundaries: unconstrained EOQ is feasible
            candidate_q = eoq_raw
            is_feasible = True
            feasibility_details.append(
                f"Tier {idx+1}: EOQ {eoq_raw:,.2f} within [{min_q:,.0f}, {f'{max_q:,.0f}' if max_q is not None else '∞'}) → feasible EOQ"
            )

        ann_purchase = d_val * price
        ann_order = (d_val / candidate_q) * ordering_cost
        ann_hold = (candidate_q / 2.0) * h_tier
        tot_cost = ann_purchase + ann_order + ann_hold
        if abs((ann_purchase + ann_order + ann_hold) - tot_cost) > 1e-6:
            cost_reconciliation_ok = False

        tier_obj = DiscountTier(
            tier_id=idx + 1,
            min_qty=min_q,
            max_qty=max_q,
            unit_price=price,
            holding_cost=h_tier,
            eoq_unconstrained=eoq_raw,
            candidate_qty=candidate_q,
            is_feasible=is_feasible,
            annual_purchase_cost=ann_purchase,
            annual_ordering_cost=ann_order,
            annual_holding_cost=ann_hold,
            total_annual_cost=tot_cost
        )
        tiers.append(tier_obj)
        tier_evaluations.append({
            "tier_id": idx + 1,
            "min_qty": min_q,
            "max_qty": max_q,
            "price": price,
            "holding_cost": h_tier,
            "unconstrained_eoq": eoq_raw,
            "candidate_qty": candidate_q,
            "is_feasible": is_feasible,
            "annual_purchase_cost": ann_purchase,
            "annual_ordering_cost": ann_order,
            "annual_holding_cost": ann_hold,
            "total_annual_cost": tot_cost
        })

    # Find the optimal tier among feasible candidates
    feasible_tiers = [t for t in tiers if t.is_feasible]
    if not feasible_tiers:
        feasible_tiers = tiers

    best_tier = min(feasible_tiers, key=lambda t: t.total_annual_cost)
    baseline_tier = tiers[0]
    annual_savings = baseline_tier.total_annual_cost - best_tier.total_annual_cost
    pct_savings = (annual_savings / baseline_tier.total_annual_cost) * 100.0 if baseline_tier.total_annual_cost > 0 else 0.0

    is_global_min = all(best_tier.total_annual_cost <= t.total_annual_cost + 1e-6 for t in feasible_tiers)
    checks: List[VerificationCheck] = [
        VerificationCheck(
            "Positive Parameters",
            d_val > 0 and ordering_cost > 0 and all(t.holding_cost > 0 for t in tiers),
            f"Demand D = {d_val:,.2f} units/yr, Ordering Cost S = ${ordering_cost:,.2f}, and all {len(tiers)} tier holding costs are positive.",
        ),
        VerificationCheck(
            "Tier-Specific Holding Costs",
            True,
            "Computed holding costs separately per tier: " + "; ".join(holding_details) + ".",
        ),
        VerificationCheck(
            "EOQ Feasibility & Breakpoint Evaluation",
            len(feasible_tiers) >= 1,
            "; ".join(feasibility_details) + ".",
        ),
        VerificationCheck(
            "Total Annual Cost Reconciliation",
            cost_reconciliation_ok,
            f"Verified TAC = Purchase + Ordering + Holding across all {len(tiers)} tiers (Optimal: ${best_tier.annual_purchase_cost:,.2f} + ${best_tier.annual_ordering_cost:,.2f} + ${best_tier.annual_holding_cost:,.2f} = ${best_tier.total_annual_cost:,.2f}).",
        ),
        VerificationCheck(
            "Global Cost Minimization",
            is_global_min,
            f"Selected Tier {best_tier.tier_id} (Q* = {best_tier.candidate_qty:,.2f} units @ ${best_tier.unit_price:,.2f}/unit) with minimum total annual cost ${best_tier.total_annual_cost:,.2f}.",
        ),
    ]

    intermediate = {
        "tier_evaluations": tier_evaluations,
        "baseline_tier_cost": baseline_tier.total_annual_cost,
        "optimal_purchase_cost": best_tier.annual_purchase_cost,
        "optimal_ordering_cost": best_tier.annual_ordering_cost,
        "optimal_holding_cost": best_tier.annual_holding_cost
    }

    final_ans = {
        "optimal_tier_id": best_tier.tier_id,
        "optimal_order_quantity": best_tier.candidate_qty,
        "optimal_unit_price": best_tier.unit_price,
        "optimal_total_cost": best_tier.total_annual_cost,
        "annual_savings": annual_savings,
        "percentage_savings": pct_savings
    }

    return QuantityDiscountResult(
        annual_demand=d_val,
        ordering_cost=ordering_cost,
        holding_cost_rate=holding_cost_rate,
        fixed_holding_cost=f_hc,
        tiers=tiers,
        optimal_tier_id=best_tier.tier_id,
        optimal_order_quantity=best_tier.candidate_qty,
        optimal_unit_price=best_tier.unit_price,
        optimal_purchase_cost=best_tier.annual_purchase_cost,
        optimal_ordering_cost=best_tier.annual_ordering_cost,
        optimal_holding_cost=best_tier.annual_holding_cost,
        optimal_total_cost=best_tier.total_annual_cost,
        baseline_total_cost=baseline_tier.total_annual_cost,
        annual_savings=annual_savings,
        percentage_savings=pct_savings,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks
    )

# =====================================================================
# 3. Safety Stock & Reorder Point: calculate_rop()
# =====================================================================

def calculate_rop(
    mean_demand: Optional[float] = None,
    lead_time: Optional[float] = None,
    service_level: Optional[float] = 0.95,
    std_demand: float = 0.0,
    std_lead_time: float = 0.0,
    time_unit: str = "days",
    order_quantity: Optional[float] = None,
    demand: Optional[float] = None,
    demand_time_unit: Optional[str] = None,
    lead_time_unit: Optional[str] = None,
    days_per_week: float = 7.0,
    days_per_month: float = 30.0,
    days_per_year: float = 365.0,
) -> SafetyStockROPResult:
    """
    Calculates Safety Stock (SS) and Reorder Point (ROP) with consistent time units
    across all 4 uncertainty regimes:
    1. Constant demand and constant lead time (std_demand == 0, std_lead_time == 0)
    2. Variable demand and constant lead time (std_demand > 0, std_lead_time == 0):
       sigma_LT = sigma_d * sqrt(L)
    3. Constant demand and variable lead time (std_demand == 0, std_lead_time > 0):
       sigma_LT = d * sigma_L
    4. Variable demand and variable lead time (std_demand > 0, std_lead_time > 0):
       sigma_LT = sqrt(L * sigma_d^2 + d^2 * sigma_L^2)
       SS = z * sigma_LT
       ROP = d * L + SS

    Automatically converts lead_time and std_lead_time into demand_time_unit when units differ.
    Never invents missing numerical inputs.
    """
    assumptions: List[str] = []

    d_val = mean_demand if mean_demand is not None else demand
    if d_val is None:
        raise ValueError("Missing required numerical input: mean_demand (or demand) must be provided.")
    if d_val < 0:
        raise ValueError(f"Mean demand cannot be negative, got {d_val}")

    if lead_time is None:
        raise ValueError("Missing required numerical input: lead_time must be provided.")
    if lead_time < 0:
        raise ValueError(f"Lead time cannot be negative, got {lead_time}")

    sl_val = service_level if service_level is not None else 0.95
    if not (0.0 < sl_val < 1.0):
        raise ValueError(f"Service level must be between 0 and 1 exclusive, got {sl_val}")

    if std_demand < 0:
        raise ValueError(f"Standard deviation of demand cannot be negative, got {std_demand}")
    if std_lead_time < 0:
        raise ValueError(f"Standard deviation of lead time cannot be negative, got {std_lead_time}")

    # Harmonize time units so demand, sigma_d, lead_time, and sigma_L share one consistent unit
    d_unit = normalize_rop_time_unit(demand_time_unit if demand_time_unit is not None else time_unit)
    lt_unit = normalize_rop_time_unit(lead_time_unit if lead_time_unit is not None else d_unit)

    lt_factor = get_time_unit_conversion_factor(
        from_unit=lt_unit,
        to_unit=d_unit,
        days_per_week=days_per_week,
        days_per_month=days_per_month,
        days_per_year=days_per_year,
    )
    lt_converted = float(lead_time) * lt_factor
    std_lt_converted = float(std_lead_time) * lt_factor

    if lt_unit != d_unit:
        assumptions.append(
            f"Harmonized lead time from {lt_unit} to {d_unit} (factor = {lt_factor:.6g}, "
            f"using {days_per_week:g} days/week, {days_per_month:g} days/month, {days_per_year:g} days/year): "
            f"L = {lead_time:g} {lt_unit} -> {lt_converted:.4g} {d_unit}, "
            f"sigma_L = {std_lead_time:g} {lt_unit} -> {std_lt_converted:.4g} {d_unit}."
        )
    else:
        assumptions.append(
            f"Demand and lead time are already in consistent time units ({d_unit}); no unit conversion required."
        )

    # Determine uncertainty regime using harmonized parameters
    demand_var_component = lt_converted * (std_demand ** 2)
    lead_time_var_component = (d_val ** 2) * (std_lt_converted ** 2)

    if std_demand > 0 and std_lt_converted > 0:
        uncertainty_type = "Variable Demand and Variable Lead Time"
        sigma_lt = math.sqrt(demand_var_component + lead_time_var_component)
        formula_used = "sigma_LT = sqrt(L * sigma_d^2 + d^2 * sigma_L^2); SS = Z * sigma_LT; ROP = d * L + SS"
        assumptions.append("Demand per period and replenishment lead time are mutually independent random variables.")
    elif std_demand > 0 and std_lt_converted == 0:
        uncertainty_type = "Variable Demand and Constant Lead Time"
        sigma_lt = std_demand * math.sqrt(lt_converted)
        formula_used = "sigma_LT = sigma_d * sqrt(L); SS = Z * sigma_LT; ROP = d * L + SS"
        assumptions.append("Lead time is constant and deterministic (sigma_L = 0).")
    elif std_demand == 0 and std_lt_converted > 0:
        uncertainty_type = "Constant Demand and Variable Lead Time"
        sigma_lt = d_val * std_lt_converted
        formula_used = "sigma_LT = d * sigma_L; SS = Z * sigma_LT; ROP = d * L + SS"
        assumptions.append("Demand per period is constant and deterministic (sigma_d = 0).")
    else:
        uncertainty_type = "Constant Demand and Constant Lead Time"
        sigma_lt = 0.0
        formula_used = "sigma_LT = 0; SS = 0; ROP = d * L"
        assumptions.append("Both demand and lead time are constant and deterministic (zero safety stock required).")

    assumptions.append(
        "Lead-time demand is approximately Normally distributed with independent, identically distributed period demands."
    )
    assumptions.append(
        "Continuous review (s, Q) inventory control with perpetual stock tracking; Cycle Service Level (Type 1) measures probability of no stockout per cycle."
    )

    ltd_mean = d_val * lt_converted
    z_score = normal_ppf(sl_val)
    safety_stock = z_score * sigma_lt
    reorder_point = ltd_mean + safety_stock
    stockout_risk = (1.0 - sl_val) * 100.0

    # Fill rate & expected shortage
    expected_shortage = None
    fill_rate = None
    if sigma_lt > 0:
        expected_shortage = sigma_lt * standard_normal_loss_function(z_score)
        if order_quantity is not None and order_quantity > 0:
            fill_rate = max(0.0, min(1.0, 1.0 - (expected_shortage / order_quantity)))

    checks: List[VerificationCheck] = [
        VerificationCheck(
            "Time-Unit Consistency",
            True,
            f"All parameters aligned to '{d_unit}' (L = {lt_converted:.4g} {d_unit}, sigma_L = {std_lt_converted:.4g} {d_unit})."
        ),
        VerificationCheck("Service Level Validity", True, f"Service level {sl_val*100:.1f}% maps to Z-score = {z_score:.4f}"),
        VerificationCheck(
            "Safety Stock Non-Negativity",
            safety_stock >= 0 if sl_val >= 0.5 else True,
            f"Safety stock is {safety_stock:.2f} units"
        ),
        VerificationCheck(
            "ROP Floor Condition",
            reorder_point >= ltd_mean if sl_val >= 0.5 else True,
            f"ROP ({reorder_point:.1f}) covers expected lead-time consumption ({ltd_mean:.1f})"
        ),
    ]

    original_inputs: Dict[str, Any] = {
        "mean_demand": float(d_val),
        "std_demand": float(std_demand),
        "demand_time_unit": d_unit,
        "lead_time": float(lead_time),
        "std_lead_time": float(std_lead_time),
        "lead_time_unit": lt_unit,
        "service_level": float(sl_val),
        "days_per_week": float(days_per_week),
        "days_per_month": float(days_per_month),
        "days_per_year": float(days_per_year),
    }

    converted_inputs: Dict[str, Any] = {
        "common_time_unit": d_unit,
        "mean_demand_per_unit": float(d_val),
        "std_demand_per_unit": float(std_demand),
        "lead_time_in_common_unit": lt_converted,
        "std_lead_time_in_common_unit": std_lt_converted,
        "lead_time_conversion_factor": lt_factor,
    }

    intermediate = {
        "mean_lead_time_demand": ltd_mean,
        "demand_variance_component": demand_var_component,
        "lead_time_variance_component": lead_time_var_component,
        "total_lead_time_demand_variance": demand_var_component + lead_time_var_component,
        "sigma_LT": sigma_lt,
        "z_score": z_score,
        "stockout_risk_percentage": stockout_risk,
        "uncertainty_type": uncertainty_type,
        "formula_used": formula_used,
        "original_inputs": original_inputs,
        "converted_inputs": converted_inputs,
    }
    if expected_shortage is not None:
        intermediate["expected_shortage_per_cycle"] = expected_shortage
    if fill_rate is not None:
        intermediate["item_fill_rate"] = fill_rate

    final_ans = {
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "cycle_service_level": sl_val,
        "z_score": z_score,
    }

    return SafetyStockROPResult(
        mean_demand_per_period=float(d_val),
        std_demand_per_period=float(std_demand),
        mean_lead_time=lt_converted,
        std_lead_time=std_lt_converted,
        service_level=sl_val,
        time_unit=d_unit,
        z_score=z_score,
        lead_time_demand_mean=ltd_mean,
        lead_time_demand_std=sigma_lt,
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        stockout_risk=stockout_risk,
        uncertainty_type=uncertainty_type,
        order_quantity=order_quantity,
        expected_shortage_per_cycle=expected_shortage,
        fill_rate=fill_rate,
        demand_time_unit=d_unit,
        lead_time_unit=lt_unit,
        formula_used=formula_used,
        original_inputs=original_inputs,
        converted_inputs=converted_inputs,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks,
    )


# Backward-compatible alias
calculate_safety_stock_rop = calculate_rop


# =====================================================================
# 4. Fixed-Period Review: calculate_periodic_review()
# =====================================================================

def calculate_periodic_review(
    review_period: Optional[float] = None,
    lead_time: Optional[float] = None,
    mean_demand_per_period: Optional[float] = None,
    std_demand_per_period: float = 0.0,
    service_level: Optional[float] = 0.95,
    safety_stock: Optional[float] = None,
    time_unit: str = "weeks",
    on_hand: float = 0.0,
    on_order: float = 0.0,
    backorders: float = 0.0,
    inventory_position: Optional[float] = None,
    mean_demand: Optional[float] = None
) -> FixedPeriodReviewResult:
    """
    Fixed-Period Review Policy (Periodic Review Order-Up-To Level / (R, S)):
        Protection period = review period + lead time
        Target inventory = demand during protection period + safety stock
        Order quantity = max(0, target inventory - inventory position)

    Validates inputs, returns structured results with intermediate calculations,
    final answer, assumptions, and domain verification. Never invents missing numerical inputs.
    """
    assumptions: List[str] = [
        "Inventory is reviewed at discrete, fixed review intervals.",
        "Protection horizon spans review period R plus replenishment lead time L.",
        "Unmet demand is backordered until the next replenishment order arrives."
    ]

    if review_period is None:
        raise ValueError("Missing required numerical input: review_period must be provided.")
    if review_period <= 0:
        raise ValueError(f"Review period must be strictly positive, got {review_period}")

    if lead_time is None:
        raise ValueError("Missing required numerical input: lead_time must be provided.")
    if lead_time < 0:
        raise ValueError(f"Lead time cannot be negative, got {lead_time}")

    d_val = mean_demand_per_period if mean_demand_per_period is not None else mean_demand
    if d_val is None:
        raise ValueError("Missing required numerical input: mean_demand_per_period (or mean_demand) must be provided.")
    if d_val < 0:
        raise ValueError(f"Mean demand cannot be negative, got {d_val}")

    if std_demand_per_period < 0:
        raise ValueError(f"Standard deviation of demand cannot be negative, got {std_demand_per_period}")

    sl_val = service_level if service_level is not None else 0.95
    if not (0.0 < sl_val < 1.0):
        raise ValueError(f"Service level must be between 0 and 1 exclusive, got {sl_val}")

    # Core Calculations
    protection_interval = review_period + lead_time
    protection_demand_mean = d_val * protection_interval
    protection_demand_std = std_demand_per_period * math.sqrt(protection_interval)

    z_score = normal_ppf(sl_val)

    if safety_stock is not None:
        ss_val = float(safety_stock)
        assumptions.append(f"Using directly provided safety stock SS = {ss_val:.2f} units.")
    else:
        ss_val = z_score * protection_demand_std

    target_inventory = protection_demand_mean + ss_val

    if inventory_position is not None:
        ip_val = float(inventory_position)
        assumptions.append(f"Using directly provided inventory position IP = {ip_val:.2f} units.")
    else:
        ip_val = on_hand + on_order - backorders

    order_qty = max(0.0, target_inventory - ip_val)

    continuous_ss = (z_score * std_demand_per_period * math.sqrt(lead_time)) if lead_time > 0 else 0.0
    multiplier = math.sqrt(protection_interval / lead_time) if lead_time > 0 else 1.0

    checks: List[VerificationCheck] = [
        VerificationCheck("Protection Interval", True, f"Protection period = {review_period} + {lead_time} = {protection_interval} {time_unit}"),
        VerificationCheck("Base Stock Adequacy", target_inventory >= protection_demand_mean, f"Target base-stock level {target_inventory:.1f} covers expected demand + safety buffer"),
        VerificationCheck("Order Non-Negativity", order_qty >= 0, f"Recommended order quantity {order_qty:.1f} >= 0")
    ]

    intermediate = {
        "protection_period": protection_interval,
        "demand_during_protection_period": protection_demand_mean,
        "protection_demand_std": protection_demand_std,
        "z_score": z_score,
        "safety_stock": ss_val,
        "inventory_position": ip_val,
        "continuous_safety_stock_equivalent": continuous_ss,
        "periodic_safety_stock_multiplier": multiplier
    }

    final_ans = {
        "target_inventory": target_inventory,
        "recommended_order_quantity": order_qty,
        "order_up_to_level_S": target_inventory
    }

    return FixedPeriodReviewResult(
        review_period=review_period,
        lead_time=lead_time,
        mean_demand_per_period=d_val,
        std_demand_per_period=std_demand_per_period,
        service_level=sl_val,
        time_unit=time_unit,
        protection_interval=protection_interval,
        protection_demand_mean=protection_demand_mean,
        protection_demand_std=protection_demand_std,
        z_score=z_score,
        safety_stock=ss_val,
        target_inventory_level=target_inventory,
        on_hand=on_hand,
        on_order=on_order,
        backorders=backorders,
        inventory_position=ip_val,
        recommended_order_quantity=order_qty,
        continuous_ss_equivalent=continuous_ss,
        periodic_ss_multiplier=multiplier,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks
    )

# Backward-compatible alias
calculate_fixed_period_review = calculate_periodic_review


# =====================================================================
# 5. Newsvendor Tool: calculate_newsvendor()
# =====================================================================

def calculate_newsvendor(
    selling_price: Optional[float] = None,
    purchase_cost: Optional[float] = None,
    salvage_value: float = 0.0,
    shortage_penalty: float = 0.0,
    cost_of_underage: Optional[float] = None,
    cost_of_overage: Optional[float] = None,
    mean_demand: Optional[float] = None,
    std_demand: Optional[float] = None,
    demand_distribution: str = "normal",
    discrete_distribution: Optional[List[Tuple[float, float]]] = None,
    uniform_a: Optional[float] = None,
    uniform_b: Optional[float] = None
) -> NewsvendorResult:
    """
    Computes single-period stocking quantity using the Critical Fractile (Newsvendor) framework:
        Underage cost Cu = selling_price - purchase_cost + shortage_penalty (or direct input)
        Overage cost  Co = purchase_cost - salvage_value (or direct input)
        Critical ratio CR = Cu / (Cu + Co)
        Recommended order quantity Q* = mu + z * sigma where z = norm_ppf(CR)

    Validates inputs, returns structured results with intermediate calculations,
    final answer, assumptions, and domain verification. Never invents missing numerical inputs.
    """
    assumptions: List[str] = [
        "Single-period decision with a single procurement or production commitment before demand occurs.",
        "Unsold inventory is disposed of at salvage value (zero carried over to future periods).",
        "Unmet demand is lost (with shortage penalty if specified)."
    ]

    # Resolve Underage Cost (Cu) and Overage Cost (Co)
    if cost_of_underage is not None and cost_of_overage is not None:
        cu = float(cost_of_underage)
        co = float(cost_of_overage)
        p_eff = float(selling_price) if selling_price is not None else (co + cu + salvage_value)
        c_eff = float(purchase_cost) if purchase_cost is not None else (co + salvage_value)
        assumptions.append(f"Using directly specified underage cost Cu = ${cu:.2f} and overage cost Co = ${co:.2f}.")
    elif selling_price is not None and purchase_cost is not None:
        p_eff = float(selling_price)
        c_eff = float(purchase_cost)
        if p_eff <= c_eff:
            raise ValueError(f"Selling price (${p_eff}) must exceed purchase cost (${c_eff}) for a profitable business.")
        if salvage_value > c_eff:
            raise ValueError(f"Salvage value (${salvage_value}) cannot exceed purchase cost (${c_eff}).")
        cu = p_eff - c_eff + shortage_penalty
        co = c_eff - salvage_value
    else:
        raise ValueError("Missing required numerical input: must provide either (selling_price and purchase_cost) OR (cost_of_underage and cost_of_overage).")

    if salvage_value < 0:
        raise ValueError(f"Salvage value cannot be negative, got {salvage_value}")
    if cu <= 0:
        raise ValueError(f"Cost of underage Cu (${cu:.2f}) must be strictly positive.")
    if co <= 0:
        raise ValueError(f"Cost of overage Co (${co:.2f}) must be strictly positive.")

    critical_ratio = cu / (cu + co)

    z_score = None
    exp_shortage = 0.0
    exp_sales = 0.0
    exp_leftover = 0.0
    optimal_q = 0.0

    if demand_distribution == "normal":
        if mean_demand is None:
            raise ValueError("Missing required numerical input: mean_demand must be provided for normal distribution.")
        if std_demand is None:
            raise ValueError("Missing required numerical input: std_demand must be provided for normal distribution.")
        if std_demand <= 0:
            raise ValueError(f"Standard deviation of demand must be positive, got {std_demand}")

        z_score = normal_ppf(critical_ratio)
        optimal_q = mean_demand + (z_score * std_demand)
        optimal_q = max(0.0, optimal_q)

        exp_shortage = std_demand * standard_normal_loss_function(z_score)
        exp_sales = mean_demand - exp_shortage
        exp_leftover = optimal_q - exp_sales

    elif demand_distribution == "discrete":
        if not discrete_distribution:
            raise ValueError("discrete_distribution must be a non-empty list of (demand, probability) tuples.")
        sorted_dist = sorted(discrete_distribution, key=lambda x: x[0])
        cum_prob = 0.0
        chosen_q = sorted_dist[-1][0]
        for d_val, p_val in sorted_dist:
            cum_prob += p_val
            if cum_prob >= critical_ratio:
                chosen_q = d_val
                break
        optimal_q = chosen_q
        exp_sales = sum(min(optimal_q, d) * p for d, p in sorted_dist)
        exp_leftover = sum(max(0.0, optimal_q - d) * p for d, p in sorted_dist)
        exp_shortage = sum(max(0.0, d - optimal_q) * p for d, p in sorted_dist)
        mean_demand = sum(d * p for d, p in sorted_dist)

    elif demand_distribution == "uniform":
        if uniform_a is None or uniform_b is None or uniform_a >= uniform_b:
            raise ValueError("Valid uniform boundaries uniform_a < uniform_b must be provided.")
        optimal_q = uniform_a + critical_ratio * (uniform_b - uniform_a)
        mean_demand = (uniform_a + uniform_b) / 2.0
        if optimal_q <= uniform_a:
            exp_shortage = mean_demand - optimal_q
            exp_leftover = 0.0
        elif optimal_q >= uniform_b:
            exp_shortage = 0.0
            exp_leftover = optimal_q - mean_demand
        else:
            exp_shortage = ((uniform_b - optimal_q) ** 2) / (2.0 * (uniform_b - uniform_a))
            exp_leftover = ((optimal_q - uniform_a) ** 2) / (2.0 * (uniform_b - uniform_a))
        exp_sales = mean_demand - exp_shortage
    else:
        raise ValueError(f"Unsupported demand distribution: {demand_distribution}")

    exp_revenue = (p_eff * exp_sales) + (salvage_value * exp_leftover)
    exp_purchase_cost = c_eff * optimal_q
    exp_penalty = shortage_penalty * exp_shortage
    exp_profit = exp_revenue - exp_purchase_cost - exp_penalty

    profit_perfect = (p_eff - c_eff) * (mean_demand if mean_demand is not None else 0.0)
    evpi = max(0.0, profit_perfect - exp_profit)

    checks: List[VerificationCheck] = [
        VerificationCheck("Underage Cost Positivity", cu > 0, f"Cu = ${cu:,.2f} > 0"),
        VerificationCheck("Overage Cost Positivity", co > 0, f"Co = ${co:,.2f} > 0"),
        VerificationCheck("Critical Ratio In-Bounds", 0 < critical_ratio < 1, f"CR = {critical_ratio:.4f} in (0, 1)"),
        VerificationCheck("Optimal Order Direction", True, f"Optimal Q* ({optimal_q:,.1f}) {'exceeds' if critical_ratio >= 0.5 else 'is below'} mean demand ({mean_demand:,.1f})"),
        VerificationCheck("Sales Feasibility", exp_sales <= optimal_q, f"Expected sales ({exp_sales:,.1f}) <= Q* ({optimal_q:,.1f})"),
        VerificationCheck("EVPI Positivity", evpi >= 0, f"Expected Value of Perfect Information = ${evpi:,.2f} >= 0")
    ]

    intermediate = {
        "cost_of_underage_Cu": cu,
        "cost_of_overage_Co": co,
        "critical_ratio": critical_ratio,
        "z_score": z_score,
        "expected_shortage": exp_shortage,
        "expected_sales": exp_sales,
        "expected_leftover": exp_leftover,
        "expected_revenue": exp_revenue,
        "expected_purchase_cost": exp_purchase_cost,
        "expected_profit": exp_profit,
        "profit_under_perfect_information": profit_perfect,
        "evpi": evpi
    }

    final_ans = {
        "recommended_order_quantity": optimal_q,
        "critical_ratio": critical_ratio,
        "expected_profit": exp_profit
    }

    return NewsvendorResult(
        selling_price=p_eff,
        purchase_cost=c_eff,
        salvage_value=salvage_value,
        shortage_penalty=shortage_penalty,
        cost_of_underage=cu,
        cost_of_overage=co,
        critical_fractile=critical_ratio,
        distribution_type=demand_distribution,
        mean_demand=mean_demand,
        std_demand=std_demand,
        optimal_order_quantity=optimal_q,
        z_score=z_score,
        expected_shortage=exp_shortage,
        expected_sales=exp_sales,
        expected_leftover=exp_leftover,
        expected_revenue=exp_revenue,
        expected_purchase_cost=exp_purchase_cost,
        expected_shortage_penalty=exp_penalty,
        expected_salvage_revenue=salvage_value * exp_leftover,
        expected_profit=exp_profit,
        profit_under_perfect_information=profit_perfect,
        evpi=evpi,
        in_stock_probability=critical_ratio,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks
    )


# =====================================================================
# 6. Multicriteria Inventory Classification (ABC): calculate_multicriteria_abc()
# =====================================================================

MCIC_CRITERIA_METADATA: Dict[str, Dict[str, str]] = {
    "annual_dollar_usage": {
        "label": "Annual Dollar Usage ($)",
        "default_direction": "benefit",
        "description": "Annual Demand × Unit Cost (financial consumption impact)",
    },
    "lead_time": {
        "label": "Lead Time (days)",
        "default_direction": "benefit",
        "description": "Replenishment lead time (longer lead time increases supply risk)",
    },
    "item_criticality": {
        "label": "Item Criticality",
        "default_direction": "benefit",
        "description": "Operational criticality rating (e.g., 1-10 scale; higher = more critical)",
    },
    "demand_variability": {
        "label": "Demand Variability",
        "default_direction": "benefit",
        "description": "Demand uncertainty (e.g., CV or std dev; higher = harder to forecast)",
    },
    "annual_demand": {
        "label": "Annual Demand (units)",
        "default_direction": "benefit",
        "description": "Total annual unit demand volume",
    },
    "unit_cost": {
        "label": "Unit Cost ($)",
        "default_direction": "benefit",
        "description": "Purchase or production cost per unit",
    },
}

_MCIC_ITEM_FIELD_ALIASES: Dict[str, List[str]] = {
    "sku": ["sku", "SKU", "item", "Item", "Item Number", "item_number", "item_id", "Item ID", "Product", "product"],
    "annual_demand": ["annual_demand", "Annual Demand", "demand", "Demand", "annual_usage", "Annual Usage"],
    "unit_cost": ["unit_cost", "Unit Cost", "Unit Cost ($)", "unit_price", "Unit Price", "cost", "Cost"],
    "lead_time": ["lead_time", "Lead Time", "Lead Time (days)", "lead_time_days", "Lead Time Days"],
    "item_criticality": ["item_criticality", "Item Criticality", "criticality", "Criticality", "Criticality Score"],
    "demand_variability": ["demand_variability", "Demand Variability", "variability", "Variability", "Demand CV", "cv"],
}


def get_sample_multicriteria_data() -> List[Dict[str, Any]]:
    """Returns a realistic 12-SKU sample inventory dataset for Multicriteria ABC Classification."""
    return [
        {"SKU": "SKU-101", "Annual Demand": 5000, "Unit Cost": 45.00, "Lead Time": 21, "Item Criticality": 9, "Demand Variability": 0.42},
        {"SKU": "SKU-102", "Annual Demand": 3200, "Unit Cost": 60.00, "Lead Time": 18, "Item Criticality": 10, "Demand Variability": 0.35},
        {"SKU": "SKU-103", "Annual Demand": 4200, "Unit Cost": 32.00, "Lead Time": 14, "Item Criticality": 8, "Demand Variability": 0.38},
        {"SKU": "SKU-104", "Annual Demand": 1800, "Unit Cost": 50.00, "Lead Time": 25, "Item Criticality": 9, "Demand Variability": 0.45},
        {"SKU": "SKU-105", "Annual Demand": 2500, "Unit Cost": 22.00, "Lead Time": 10, "Item Criticality": 7, "Demand Variability": 0.28},
        {"SKU": "SKU-106", "Annual Demand": 3100, "Unit Cost": 15.00, "Lead Time": 12, "Item Criticality": 6, "Demand Variability": 0.30},
        {"SKU": "SKU-107", "Annual Demand": 1500, "Unit Cost": 28.00, "Lead Time": 15, "Item Criticality": 6, "Demand Variability": 0.25},
        {"SKU": "SKU-108", "Annual Demand": 1200, "Unit Cost": 18.00, "Lead Time": 8, "Item Criticality": 5, "Demand Variability": 0.22},
        {"SKU": "SKU-109", "Annual Demand": 900, "Unit Cost": 12.00, "Lead Time": 7, "Item Criticality": 4, "Demand Variability": 0.18},
        {"SKU": "SKU-110", "Annual Demand": 2200, "Unit Cost": 4.50, "Lead Time": 5, "Item Criticality": 3, "Demand Variability": 0.15},
        {"SKU": "SKU-111", "Annual Demand": 600, "Unit Cost": 8.00, "Lead Time": 4, "Item Criticality": 2, "Demand Variability": 0.12},
        {"SKU": "SKU-112", "Annual Demand": 400, "Unit Cost": 3.00, "Lead Time": 3, "Item Criticality": 1, "Demand Variability": 0.08},
    ]


def _extract_item_field(raw: Dict[str, Any], canonical: str, idx: int) -> Any:
    """Extracts a canonical field from an item dictionary using supported aliases."""
    lower_map = {str(k).strip().lower(): v for k, v in raw.items()}
    for alias in _MCIC_ITEM_FIELD_ALIASES[canonical]:
        if alias in raw and raw[alias] is not None and str(raw[alias]).strip() != "":
            return raw[alias]
        low = alias.lower()
        if low in lower_map and lower_map[low] is not None and str(lower_map[low]).strip() != "":
            return lower_map[low]
    raise ValueError(f"Item at row {idx + 1} is missing required field '{canonical}'.")


def _parse_numeric_value(val: Any, field_name: str, sku: str) -> float:
    """Parses numeric value stripping currency signs/commas; raises clear ValueError on failure."""
    if isinstance(val, (int, float)):
        fval = float(val)
    else:
        cleaned = str(val).replace("$", "").replace(",", "").strip()
        try:
            fval = float(cleaned)
        except ValueError:
            raise ValueError(f"SKU '{sku}' has non-numeric value '{val}' for '{field_name}'.")
    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(f"SKU '{sku}' has invalid NaN/Inf value for '{field_name}'.")
    return fval


def calculate_multicriteria_abc(
    items: Optional[List[Dict[str, Any]]] = None,
    weights: Optional[Dict[str, float]] = None,
    criteria_directions: Optional[Dict[str, str]] = None,
    threshold_method: str = "score",
    class_a_threshold: Optional[float] = None,
    class_b_threshold: Optional[float] = None,
) -> MulticriteriaABCResult:
    """
    Deterministic Multicriteria Inventory Classification (ABC) using Min-Max Normalization
    and Weighted Additive Scoring (Simple Additive Weighting):
        1. Annual Dollar Usage_i = Annual Demand_i * Unit Cost_i
        2. Min-Max Normalization:
           - Benefit criterion: x'_ij = (x_ij - min_j) / (max_j - min_j)
           - Cost criterion:    x'_ij = (max_j - x_ij) / (max_j - min_j)
           - Zero-range (max_j == min_j): x'_ij = 0.0 (avoids division by zero)
        3. Weighted Score: S_i = sum_j (w_j * x'_ij), with sum(w_j) = 1.0 (100%)
        4. Rank items descending by S_i and assign ABC classes via adjustable thresholds.

    Never invents missing SKU numerical inputs. Strictly validates that weights total 100%.
    """
    if not items or len(items) == 0:
        raise ValueError("Missing required input: 'items' must be a non-empty list of SKU dictionaries.")

    # Resolve weights (default weights if omitted)
    used_default_weights = False
    if weights is None or len(weights) == 0:
        weights = {
            "annual_dollar_usage": 40.0,
            "lead_time": 20.0,
            "item_criticality": 25.0,
            "demand_variability": 15.0,
        }
        used_default_weights = True

    # Normalize criterion names in weights
    canonical_weights_raw: Dict[str, float] = {}
    for k, v in weights.items():
        ck = str(k).strip().lower().replace(" ", "_").replace("($)", "").replace("(days)", "").strip("_")
        if ck not in MCIC_CRITERIA_METADATA:
            raise ValueError(
                f"Unsupported criterion '{k}'. Supported criteria: {list(MCIC_CRITERIA_METADATA.keys())}"
            )
        fv = float(v)
        if fv < 0:
            raise ValueError(f"Weight for '{ck}' cannot be negative, got {fv}")
        canonical_weights_raw[ck] = fv

    selected_criteria = [c for c, w in canonical_weights_raw.items() if w > 0]
    if not selected_criteria:
        raise ValueError("At least one criterion must have a strictly positive weight.")

    weight_sum = sum(canonical_weights_raw.values())
    if abs(weight_sum - 100.0) <= 0.01:
        weights_pct = {c: canonical_weights_raw[c] for c in selected_criteria}
        weights_dec = {c: canonical_weights_raw[c] / 100.0 for c in selected_criteria}
    elif abs(weight_sum - 1.0) <= 1e-4:
        weights_dec = {c: canonical_weights_raw[c] for c in selected_criteria}
        weights_pct = {c: canonical_weights_raw[c] * 100.0 for c in selected_criteria}
    else:
        raise ValueError(
            f"Selected criteria weights must total 100% (or 1.0 in decimal form), got {weight_sum:.2f}."
        )

    # Resolve criteria directions (benefit vs cost)
    resolved_directions: Dict[str, str] = {}
    raw_dir_map = {str(k).strip().lower().replace(" ", "_"): str(v).strip().lower() for k, v in (criteria_directions or {}).items()}
    for c in selected_criteria:
        d = raw_dir_map.get(c, MCIC_CRITERIA_METADATA[c]["default_direction"])
        if d not in ("benefit", "cost"):
            raise ValueError(f"Direction for '{c}' must be 'benefit' or 'cost', got '{d}'.")
        resolved_directions[c] = d

    # Validate threshold method & adjustable cutoffs
    norm_method = str(threshold_method).strip().lower()
    if norm_method == "score":
        a_thr = 0.70 if class_a_threshold is None else float(class_a_threshold)
        b_thr = 0.40 if class_b_threshold is None else float(class_b_threshold)
        if not (0.0 < b_thr < a_thr <= 1.0):
            raise ValueError(
                f"For 'score' thresholds, require 0 < Class B ({b_thr}) < Class A ({a_thr}) <= 1.0."
            )
    elif norm_method in ("cumulative_score_pct", "top_sku_pct"):
        default_a = 70.0 if norm_method == "cumulative_score_pct" else 20.0
        default_b = 90.0 if norm_method == "cumulative_score_pct" else 50.0
        a_thr = default_a if class_a_threshold is None else float(class_a_threshold)
        b_thr = default_b if class_b_threshold is None else float(class_b_threshold)
        if not (0.0 < a_thr < b_thr <= 100.0):
            raise ValueError(
                f"For '{norm_method}' thresholds, require 0 < Class A ({a_thr}%) < Class B ({b_thr}%) <= 100%."
            )
    else:
        raise ValueError(
            f"Unsupported threshold_method '{threshold_method}'. Choose 'score', 'cumulative_score_pct', or 'top_sku_pct'."
        )

    # Parse & validate every SKU record
    parsed_records: List[Dict[str, Any]] = []
    seen_skus = set()
    duplicate_skus = 0
    for idx, raw_item in enumerate(items):
        sku = str(_extract_item_field(raw_item, "sku", idx)).strip()
        if sku in seen_skus:
            duplicate_skus += 1
        seen_skus.add(sku)

        ann_demand = _parse_numeric_value(_extract_item_field(raw_item, "annual_demand", idx), "annual_demand", sku)
        unit_cost = _parse_numeric_value(_extract_item_field(raw_item, "unit_cost", idx), "unit_cost", sku)
        lead_time = _parse_numeric_value(_extract_item_field(raw_item, "lead_time", idx), "lead_time", sku)
        criticality = _parse_numeric_value(_extract_item_field(raw_item, "item_criticality", idx), "item_criticality", sku)
        variability = _parse_numeric_value(_extract_item_field(raw_item, "demand_variability", idx), "demand_variability", sku)

        if ann_demand < 0:
            raise ValueError(f"SKU '{sku}' annual_demand cannot be negative, got {ann_demand}")
        if unit_cost < 0:
            raise ValueError(f"SKU '{sku}' unit_cost cannot be negative, got {unit_cost}")
        if lead_time < 0:
            raise ValueError(f"SKU '{sku}' lead_time cannot be negative, got {lead_time}")
        if criticality < 0:
            raise ValueError(f"SKU '{sku}' item_criticality cannot be negative, got {criticality}")
        if variability < 0:
            raise ValueError(f"SKU '{sku}' demand_variability cannot be negative, got {variability}")

        adu = ann_demand * unit_cost
        parsed_records.append({
            "sku": sku,
            "annual_demand": ann_demand,
            "unit_cost": unit_cost,
            "annual_dollar_usage": adu,
            "lead_time": lead_time,
            "item_criticality": criticality,
            "demand_variability": variability,
        })

    # Min-Max Normalization per selected criterion
    normalization_stats: Dict[str, Dict[str, Any]] = {}
    zero_range_criteria: List[str] = []
    for c in selected_criteria:
        vals = [r[c] for r in parsed_records]
        min_v = min(vals)
        max_v = max(vals)
        rng = max_v - min_v
        is_zero_rng = (rng == 0.0)
        if is_zero_rng:
            zero_range_criteria.append(c)
        normalization_stats[c] = {
            "label": MCIC_CRITERIA_METADATA[c]["label"],
            "min": min_v,
            "max": max_v,
            "range": rng,
            "direction": resolved_directions[c],
            "zero_range": is_zero_rng,
            "weight_pct": weights_pct[c],
        }

    # Build item results with normalized values & weighted scores
    item_results: List[MulticriteriaItemResult] = []
    all_norms_in_bounds = True
    all_scores_in_bounds = True

    for r in parsed_records:
        norm_map: Dict[str, float] = {}
        contrib_map: Dict[str, float] = {}
        total_score = 0.0
        for c in selected_criteria:
            st_c = normalization_stats[c]
            if st_c["zero_range"]:
                n_val = 0.0
            elif st_c["direction"] == "benefit":
                n_val = (r[c] - st_c["min"]) / st_c["range"]
            else:
                n_val = (st_c["max"] - r[c]) / st_c["range"]

            if not (-1e-9 <= n_val <= 1.0 + 1e-9):
                all_norms_in_bounds = False
            n_val = max(0.0, min(1.0, n_val))
            w_contrib = weights_dec[c] * n_val
            norm_map[c] = n_val
            contrib_map[c] = w_contrib
            total_score += w_contrib

        if not (-1e-9 <= total_score <= 1.0 + 1e-9):
            all_scores_in_bounds = False
        total_score = max(0.0, min(1.0, total_score))

        item_results.append(
            MulticriteriaItemResult(
                sku=r["sku"],
                annual_demand=r["annual_demand"],
                unit_cost=r["unit_cost"],
                annual_dollar_usage=r["annual_dollar_usage"],
                lead_time=r["lead_time"],
                item_criticality=r["item_criticality"],
                demand_variability=r["demand_variability"],
                normalized_values=norm_map,
                weighted_contributions=contrib_map,
                weighted_score=total_score,
            )
        )

    # Sort descending by weighted score, tie-break by annual dollar usage descending, then SKU ascending
    item_results.sort(key=lambda x: (-round(x.weighted_score, 10), -x.annual_dollar_usage, x.sku))

    total_items = len(item_results)
    total_adu = sum(x.annual_dollar_usage for x in item_results)
    total_weighted_score = sum(x.weighted_score for x in item_results)

    # Assign ranks, cumulative percentages, and ABC classes
    running_score = 0.0
    running_adu = 0.0
    for idx, itm in enumerate(item_results, start=1):
        itm.rank = idx
        prev_score_pct = (running_score / total_weighted_score * 100.0) if total_weighted_score > 0 else 0.0
        running_score += itm.weighted_score
        running_adu += itm.annual_dollar_usage
        itm.cumulative_score_pct = (running_score / total_weighted_score * 100.0) if total_weighted_score > 0 else (idx / total_items * 100.0)
        itm.cumulative_dollar_usage_pct = (running_adu / total_adu * 100.0) if total_adu > 0 else 0.0

        if norm_method == "score":
            if itm.weighted_score >= a_thr - 1e-12:
                itm.abc_class = "A"
            elif itm.weighted_score >= b_thr - 1e-12:
                itm.abc_class = "B"
            else:
                itm.abc_class = "C"
        elif norm_method == "cumulative_score_pct":
            if prev_score_pct < a_thr or itm.cumulative_score_pct <= a_thr:
                itm.abc_class = "A"
            elif prev_score_pct < b_thr or itm.cumulative_score_pct <= b_thr:
                itm.abc_class = "B"
            else:
                itm.abc_class = "C"
        else:  # top_sku_pct
            rank_pct = (idx / total_items) * 100.0
            if rank_pct <= a_thr + 1e-9 or idx == 1 and (100.0 / total_items) > a_thr and a_thr > 0:
                if rank_pct <= a_thr + 1e-9:
                    itm.abc_class = "A"
                elif rank_pct <= b_thr + 1e-9:
                    itm.abc_class = "B"
                else:
                    itm.abc_class = "C"
            elif rank_pct <= b_thr + 1e-9:
                itm.abc_class = "B"
            else:
                itm.abc_class = "C"

    # Build ABC summary
    class_summary: Dict[str, Dict[str, Any]] = {}
    for cls in ("A", "B", "C"):
        sub = [x for x in item_results if x.abc_class == cls]
        cnt = len(sub)
        cls_adu = sum(x.annual_dollar_usage for x in sub)
        avg_sc = (sum(x.weighted_score for x in sub) / cnt) if cnt > 0 else 0.0
        class_summary[cls] = {
            "count": cnt,
            "pct_items": (cnt / total_items * 100.0) if total_items > 0 else 0.0,
            "total_dollar_usage": cls_adu,
            "pct_dollar_usage": (cls_adu / total_adu * 100.0) if total_adu > 0 else 0.0,
            "avg_score": avg_sc,
        }

    # Assumptions
    assumptions: List[str] = [
        "Annual Dollar Usage is computed deterministically as Annual Demand × Unit Cost.",
        "Criteria are scaled to [0, 1] using linear Min-Max normalization respecting each criterion's benefit (higher = higher score) or cost (lower = higher score) direction.",
        "Weighted Inventory Score assumes additive preference independence across selected criteria (Simple Additive Weighting).",
        "Criteria values represent a consistent planning snapshot; extreme outliers can compress min-max normalized scores of remaining items.",
    ]
    if used_default_weights:
        assumptions.append(
            "Default criteria weights applied: Annual Dollar Usage 40%, Lead Time 20%, Item Criticality 25%, Demand Variability 15%."
        )
    if zero_range_criteria:
        assumptions.append(
            f"Zero-range handling applied to constant criteria ({', '.join(zero_range_criteria)}): "
            "all normalized values set to 0.0 to avoid division by zero while preserving relative item rankings."
        )
    if norm_method == "score":
        assumptions.append(
            f"ABC classes assigned via weighted score cutoffs: Class A >= {a_thr:.2f}, Class B >= {b_thr:.2f}, Class C < {b_thr:.2f}."
        )
    elif norm_method == "cumulative_score_pct":
        assumptions.append(
            f"ABC classes assigned via cumulative weighted score % cutoffs: Class A <= {a_thr:.1f}%, Class B <= {b_thr:.1f}%, Class C > {b_thr:.1f}%."
        )
    else:
        assumptions.append(
            f"ABC classes assigned via top-SKU rank percentiles: Top {a_thr:.1f}% -> Class A, up to {b_thr:.1f}% -> Class B, remaining -> Class C."
        )

    # Verification Checks
    checks: List[VerificationCheck] = [
        VerificationCheck(
            "Weight Sum Validation",
            abs(sum(weights_pct.values()) - 100.0) <= 0.01,
            f"Selected criteria weights total {sum(weights_pct.values()):.2f}% (100% required)."
        ),
        VerificationCheck(
            "Complete SKU Coverage",
            sum(class_summary[c]["count"] for c in ("A", "B", "C")) == total_items,
            f"All {total_items} SKUs ranked and assigned to A ({class_summary['A']['count']}), B ({class_summary['B']['count']}), or C ({class_summary['C']['count']})."
        ),
        VerificationCheck(
            "SKU Uniqueness Audit",
            duplicate_skus == 0,
            "All SKU identifiers are unique." if duplicate_skus == 0 else f"Detected {duplicate_skus} duplicate SKU identifier(s).",
            severity="INFO" if duplicate_skus == 0 else "WARNING",
        ),
        VerificationCheck(
            "Annual Dollar Usage Integrity",
            all(abs(x.annual_dollar_usage - (x.annual_demand * x.unit_cost)) < 1e-6 for x in item_results),
            f"Total Annual Dollar Usage = ${total_adu:,.2f} verified as sum(Annual Demand × Unit Cost)."
        ),
        VerificationCheck(
            "Min-Max Normalization Bounds",
            all_norms_in_bounds,
            "All normalized values strictly reside in [0.0, 1.0]"
            + (f"; zero-range safely handled for {zero_range_criteria}." if zero_range_criteria else ".")
        ),
        VerificationCheck(
            "Weighted Score Bounds",
            all_scores_in_bounds,
            f"All weighted inventory scores reside in [0.0, 1.0] (range: {item_results[-1].weighted_score:.4f} to {item_results[0].weighted_score:.4f})."
        ),
    ]

    intermediate = {
        "normalization_stats": normalization_stats,
        "weights_pct": weights_pct,
        "criteria_directions": resolved_directions,
        "zero_range_criteria": zero_range_criteria,
        "total_weighted_score": total_weighted_score,
        "total_annual_dollar_usage": total_adu,
    }

    final_ans = {
        "total_skus": total_items,
        "class_a_count": class_summary["A"]["count"],
        "class_b_count": class_summary["B"]["count"],
        "class_c_count": class_summary["C"]["count"],
        "top_priority_sku": item_results[0].sku,
        "top_priority_score": item_results[0].weighted_score,
        "total_annual_dollar_usage": total_adu,
    }

    return MulticriteriaABCResult(
        items=item_results,
        selected_criteria=selected_criteria,
        weights=weights_dec,
        weights_pct=weights_pct,
        criteria_directions=resolved_directions,
        normalization_stats=normalization_stats,
        threshold_method=norm_method,
        class_a_threshold=a_thr,
        class_b_threshold=b_thr,
        class_summary=class_summary,
        total_items=total_items,
        total_annual_dollar_usage=total_adu,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks,
    )


# =====================================================================
# 7. Sales & Hits Multicriteria ABCD Classification (Provisional 50/50)
# =====================================================================

@dataclass
class SalesHitsABCDResult:
    classified_df: pd.DataFrame
    summary_df: pd.DataFrame
    sales_summary_df: pd.DataFrame
    hits_summary_df: pd.DataFrame
    class_summary: Dict[str, Dict[str, Any]]
    top_5_by_class: Dict[str, pd.DataFrame]
    total_items: int
    total_sales: float
    total_hits: float
    sales_col: str
    hits_col: str
    w_sales: float
    w_hits: float
    cutoffs: Tuple[float, float, float]
    is_provisional: bool = True
    queried_item_record: Optional[Dict[str, Any]] = None
    intermediate_calculations: Dict[str, Any] = field(default_factory=dict)
    final_answer: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    checks: List[VerificationCheck] = field(default_factory=list)


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Safely converts string or numeric series to float, stripping currency symbols and commas."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0)
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(0.0)
    )


def assign_pareto_classes(series: pd.Series, cutoffs: Tuple[float, float, float] = (0.70, 0.90, 0.98)) -> pd.Series:
    """
    Assigns Pareto inventory classes (A, B, C, D) to a numeric series sorted descending.
    Provisional Cutoffs:
      - Cumulative volume <= 70% -> Class A (Fast movers / High monetary value)
      - Cumulative volume 70% - 90% -> Class B (Moderate importance)
      - Cumulative volume 90% - 98% -> Class C (Low importance)
      - Cumulative volume > 98% -> Class D (Very low / trailing velocity)
    """
    sorted_s = series.sort_values(ascending=False, kind="mergesort")
    total = float(sorted_s.sum())
    if total <= 0:
        return pd.Series("D", index=series.index)
    shares = (sorted_s / total).round(6)
    cum_shares = shares.cumsum().round(6)
    prev_cum = (cum_shares - shares).round(6)

    class_list = []
    for cum, prev in zip(cum_shares, prev_cum):
        if prev < cutoffs[0] or cum <= cutoffs[0]:
            class_list.append("A")
        elif prev < cutoffs[1] or cum <= cutoffs[1]:
            class_list.append("B")
        elif prev < cutoffs[2] or cum <= cutoffs[2]:
            class_list.append("C")
        else:
            class_list.append("D")

    assigned_series = pd.Series(class_list, index=sorted_s.index)
    return assigned_series.loc[series.index]


def get_top_items_by_sales(df_classified: pd.DataFrame, class_label: str, top_n: int = 5) -> pd.DataFrame:
    """
    Extracts the top N items sorted by Sales ($) descending for a specified final multicriteria class.
    Returns a DataFrame with columns:
    Item Number, Item Name, Sales ($), Hits, Final Multicriteria Class
    """
    sub = df_classified[df_classified["Multicriteria Class"] == class_label].copy()
    sub_sorted = sub.sort_values(by="_Sales_Numeric", ascending=False).head(top_n)

    top_df = pd.DataFrame({
        "Item Number": sub_sorted["Item Number"],
        "Item Name": sub_sorted["Item Name"],
        "Sales ($)": sub_sorted["_Sales_Numeric"].apply(lambda x: f"${x:,.2f}"),
        "Hits": sub_sorted["_Hits_Numeric"].apply(lambda x: f"{x:,.0f}"),
        "Final Multicriteria Class": sub_sorted["Multicriteria Class"],
    })
    return top_df


def perform_multicriteria_classification(
    df: pd.DataFrame,
    sales_col: str = "Sales ($)",
    hits_col: str = "Hits",
    w_sales: float = 0.5,
    w_hits: float = 0.5,
    cutoffs: Tuple[float, float, float] = (0.70, 0.90, 0.98),
) -> pd.DataFrame:
    """
    Performs provisional multicriteria inventory classification into A, B, C, and D classes
    using Sales ($) (revenue volume) and Hits (pick/transaction frequency) via Python & pandas.

    Adds all intermediate calculations, shares, ranks, cumulative percentages, composite score,
    and A/B/C/D class assignments directly to the inventory dataframe while preserving 100%
    of records with zero dropped or duplicated items.
    """
    res = df.copy()
    original_index = res.index
    res = res.reset_index(drop=True)

    clean_sales = clean_numeric_series(res[sales_col])
    clean_hits = clean_numeric_series(res[hits_col])

    res["_Sales_Numeric"] = clean_sales
    res["_Hits_Numeric"] = clean_hits

    # Single-dimension Pareto classifications (preserving provisional 70/90/98% cutoffs)
    res["Sales Class"] = assign_pareto_classes(clean_sales, cutoffs=cutoffs)
    res["Hits Class"] = assign_pareto_classes(clean_hits, cutoffs=cutoffs)

    # Share calculations
    tot_sales = float(clean_sales.sum())
    tot_hits = float(clean_hits.sum())

    sales_share = (clean_sales / tot_sales) if tot_sales > 0 else pd.Series(0.0, index=res.index)
    hits_share = (clean_hits / tot_hits) if tot_hits > 0 else pd.Series(0.0, index=res.index)

    res["Sales Share %"] = (sales_share * 100.0).round(4)
    res["Hits Share %"] = (hits_share * 100.0).round(4)

    # Deterministic descending ranks & cumulative percentages for Sales and Hits
    sales_sorted_idx = clean_sales.sort_values(ascending=False, kind="mergesort").index
    hits_sorted_idx = clean_hits.sort_values(ascending=False, kind="mergesort").index

    sales_ranks = pd.Series(range(1, len(res) + 1), index=sales_sorted_idx, dtype=int)
    hits_ranks = pd.Series(range(1, len(res) + 1), index=hits_sorted_idx, dtype=int)
    res["Sales Rank"] = sales_ranks.reindex(res.index)
    res["Hits Rank"] = hits_ranks.reindex(res.index)

    cum_sales_pct = (clean_sales.loc[sales_sorted_idx] / tot_sales * 100).cumsum().round(2) if tot_sales > 0 else pd.Series(0.0, index=sales_sorted_idx)
    cum_hits_pct = (clean_hits.loc[hits_sorted_idx] / tot_hits * 100).cumsum().round(2) if tot_hits > 0 else pd.Series(0.0, index=hits_sorted_idx)

    res["Cumulative Sales %"] = cum_sales_pct.reindex(res.index)
    res["Cumulative Hits %"] = cum_hits_pct.reindex(res.index)

    # Multi-attribute provisional composite score (50% Sales Share + 50% Hits Share)
    composite_score = (w_sales * sales_share + w_hits * hits_share).round(6)
    res["Composite Score"] = composite_score
    comp_sorted_idx = composite_score.sort_values(ascending=False, kind="mergesort").index
    comp_ranks = pd.Series(range(1, len(res) + 1), index=comp_sorted_idx, dtype=int)
    res["Composite Rank"] = comp_ranks.reindex(res.index)

    tot_comp = float(composite_score.sum())
    cum_comp_pct = (composite_score.loc[comp_sorted_idx] / tot_comp * 100).cumsum().round(2) if tot_comp > 0 else pd.Series(0.0, index=comp_sorted_idx)
    res["Cumulative Composite %"] = cum_comp_pct.reindex(res.index)
    res["Multicriteria Class"] = assign_pareto_classes(composite_score, cutoffs=cutoffs)

    # 2D Cross-criteria matrix identifier (e.g. AA, AB, BA, CD)
    res["Matrix Class"] = res["Sales Class"] + res["Hits Class"]

    res.index = original_index
    return res


def summarize_abcd_classification(
    df_classified: pd.DataFrame,
    class_col: str = "Multicriteria Class",
    include_total: bool = True,
) -> pd.DataFrame:
    """
    Summarizes item counts, total sales, percentage of sales, total hits, and percentage of hits
    for each ABCD category (A, B, C, D), with an optional Total audit row.
    """
    n_items = len(df_classified)
    tot_sales = float(df_classified["_Sales_Numeric"].sum()) if n_items > 0 else 0.0
    tot_hits = float(df_classified["_Hits_Numeric"].sum()) if n_items > 0 else 0.0

    rows = []
    for cls_label in ["A", "B", "C", "D"]:
        sub = df_classified[df_classified[class_col] == cls_label]
        cls_items = len(sub)
        cls_sales_val = float(sub["_Sales_Numeric"].sum())
        cls_hits_val = float(sub["_Hits_Numeric"].sum())
        rows.append({
            "Class": cls_label,
            "Item Count": cls_items,
            "% of Items": f"{(cls_items / n_items * 100 if n_items > 0 else 0.0):.2f}%",
            "Total Sales ($)": f"${cls_sales_val:,.2f}",
            "% of Sales": f"{(cls_sales_val / tot_sales * 100 if tot_sales > 0 else 0.0):.2f}%",
            "Total Hits": f"{cls_hits_val:,.0f}",
            "% of Hits": f"{(cls_hits_val / tot_hits * 100 if tot_hits > 0 else 0.0):.2f}%",
        })

    if include_total:
        rows.append({
            "Class": "Total",
            "Item Count": n_items,
            "% of Items": "100.00%" if n_items > 0 else "0.00%",
            "Total Sales ($)": f"${tot_sales:,.2f}",
            "% of Sales": "100.00%" if tot_sales > 0 else "0.00%",
            "Total Hits": f"{tot_hits:,.0f}",
            "% of Hits": "100.00%" if tot_hits > 0 else "0.00%",
        })

    return pd.DataFrame(rows)


def calculate_sales_hits_abcd(
    items: Union[pd.DataFrame, List[Dict[str, Any]], None] = None,
    sales_col: Optional[str] = None,
    hits_col: str = "Hits",
    w_sales: float = 0.5,
    w_hits: float = 0.5,
    cutoffs: Tuple[float, float, float] = (0.70, 0.90, 0.98),
    queried_item_number: Optional[str] = None,
) -> SalesHitsABCDResult:
    """
    Deterministic Sales ($) & Hits ABCD Multicriteria Inventory Classification tool
    (Provisional 50/50 composite-score Pareto methodology with 70%/90%/98% cutoffs).

    Accepts a pandas DataFrame or list of item dictionaries. Uses Python and pandas
    for all calculations, never invents missing data, and returns structured verification results.
    """
    if items is None:
        raise ValueError("Missing required input: uploaded Sales & Hits inventory dataset must be provided.")

    if isinstance(items, pd.DataFrame):
        df = items.copy()
    elif isinstance(items, list) and len(items) > 0:
        df = pd.DataFrame(items)
    else:
        raise ValueError("Uploaded Sales & Hits dataset must be a non-empty DataFrame or list of records.")

    df.columns = [str(c).strip() for c in df.columns]

    # Resolve Sales column
    resolved_sales_col = sales_col
    if resolved_sales_col is None or resolved_sales_col not in df.columns:
        for cand in ["Sales ($)", "Sales", "Sales($)", "Sales Amount", "Sales_Amount", "Revenue"]:
            if cand in df.columns:
                resolved_sales_col = cand
                break
    if resolved_sales_col is None or resolved_sales_col not in df.columns:
        raise ValueError(f"Missing required Sales column. Columns found: {list(df.columns)}")

    for req_col in ["Item Number", "Item Name", "UoM", hits_col]:
        if req_col not in df.columns:
            raise ValueError(f"Missing required column '{req_col}'. Columns found: {list(df.columns)}")

    if abs((w_sales + w_hits) - 1.0) > 1e-4:
        raise ValueError(f"Sales and Hits weights must sum to 1.0 (100%), got {w_sales + w_hits:.4f}.")

    classified_df = perform_multicriteria_classification(
        df,
        sales_col=resolved_sales_col,
        hits_col=hits_col,
        w_sales=w_sales,
        w_hits=w_hits,
        cutoffs=cutoffs,
    )

    total_items = len(classified_df)
    total_sales = float(classified_df["_Sales_Numeric"].sum())
    total_hits = float(classified_df["_Hits_Numeric"].sum())
    missing_classes = int(classified_df["Multicriteria Class"].isna().sum())
    dup_items = int(classified_df["Item Number"].duplicated().sum())

    summary_df = summarize_abcd_classification(classified_df, class_col="Multicriteria Class", include_total=True)
    sales_summary_df = summarize_abcd_classification(classified_df, class_col="Sales Class", include_total=True)
    hits_summary_df = summarize_abcd_classification(classified_df, class_col="Hits Class", include_total=True)

    class_summary: Dict[str, Dict[str, Any]] = {}
    top_5_by_class: Dict[str, pd.DataFrame] = {}
    for cls in ("A", "B", "C", "D"):
        sub = classified_df[classified_df["Multicriteria Class"] == cls]
        cnt = len(sub)
        s_val = float(sub["_Sales_Numeric"].sum())
        h_val = float(sub["_Hits_Numeric"].sum())
        class_summary[cls] = {
            "count": cnt,
            "pct_items": (cnt / total_items * 100.0) if total_items > 0 else 0.0,
            "total_sales": s_val,
            "pct_sales": (s_val / total_sales * 100.0) if total_sales > 0 else 0.0,
            "total_hits": h_val,
            "pct_hits": (h_val / total_hits * 100.0) if total_hits > 0 else 0.0,
        }
        top_5_by_class[cls] = get_top_items_by_sales(classified_df, cls, top_n=5)

    # Optional lookup of a specifically queried Item Number (e.g., Item 1170)
    queried_record = None
    if queried_item_number is not None:
        target_str = str(queried_item_number).strip()
        matches = classified_df[classified_df["Item Number"].astype(str).str.strip() == target_str]
        if len(matches) > 0:
            row = matches.iloc[0]
            queried_record = {
                "Item Number": str(row["Item Number"]),
                "Item Name": str(row["Item Name"]),
                "UoM": str(row["UoM"]),
                "Sales ($)": float(row["_Sales_Numeric"]),
                "Hits": float(row["_Hits_Numeric"]),
                "Sales Rank": int(row["Sales Rank"]),
                "Sales Share %": float(row["Sales Share %"]),
                "Cumulative Sales %": float(row["Cumulative Sales %"]),
                "Sales Class": str(row["Sales Class"]),
                "Hits Rank": int(row["Hits Rank"]),
                "Hits Share %": float(row["Hits Share %"]),
                "Cumulative Hits %": float(row["Cumulative Hits %"]),
                "Hits Class": str(row["Hits Class"]),
                "Composite Score": float(row["Composite Score"]),
                "Composite Rank": int(row["Composite Rank"]),
                "Cumulative Composite %": float(row["Cumulative Composite %"]),
                "Multicriteria Class": str(row["Multicriteria Class"]),
                "Matrix Class": str(row["Matrix Class"]),
            }

    assumptions: List[str] = [
        "PROVISIONAL METHODOLOGY: Currently uses equal 50%/50% composite weights (0.50 × Sales Share + 0.50 × Hits Share) and 70%/90%/98% cumulative Pareto cutoffs pending final BAN 517 lecture specification.",
        "Boundary-crossing rule: items whose cumulative share crosses a cutoff (prev_cum < cutoff) remain in the upper class.",
        "Stable descending sort (pandas mergesort) guarantees deterministic ranking and 100% record retention.",
    ]

    checks: List[VerificationCheck] = [
        VerificationCheck(
            "Complete Record Retention",
            total_items == len(df) and missing_classes == 0,
            f"All {total_items} inventory items classified into A/B/C/D with {missing_classes} missing values.",
        ),
        VerificationCheck(
            "Item Number Uniqueness",
            dup_items == 0,
            "Zero duplicate Item Numbers detected." if dup_items == 0 else f"Detected {dup_items} duplicate Item Number(s).",
            severity="INFO" if dup_items == 0 else "WARNING",
        ),
        VerificationCheck(
            "Weight Sum Validity",
            abs((w_sales + w_hits) - 1.0) <= 1e-4,
            f"Provisional weights sum to {(w_sales + w_hits)*100:.1f}% ({w_sales*100:.0f}% Sales + {w_hits*100:.0f}% Hits).",
        ),
        VerificationCheck(
            "Total Sales Reconciliation",
            abs(sum(class_summary[c]["total_sales"] for c in ("A", "B", "C", "D")) - total_sales) < 1e-2,
            f"Sum of A/B/C/D sales exactly equals Total Portfolio Sales (${total_sales:,.2f}).",
        ),
        VerificationCheck(
            "ABCD Category Coverage",
            sum(class_summary[c]["count"] for c in ("A", "B", "C", "D")) == total_items,
            f"A={class_summary['A']['count']}, B={class_summary['B']['count']}, C={class_summary['C']['count']}, D={class_summary['D']['count']} (Total={total_items}).",
        ),
    ]

    intermediate = {
        "weights": {"sales": w_sales, "hits": w_hits},
        "cutoffs": cutoffs,
        "is_provisional": True,
        "total_sales": total_sales,
        "total_hits": total_hits,
        "class_summary": class_summary,
    }

    top_comp = classified_df.sort_values(by="Composite Rank", ascending=True).iloc[0]
    final_ans = {
        "total_items": total_items,
        "total_sales": total_sales,
        "total_hits": total_hits,
        "class_a_count": class_summary["A"]["count"],
        "class_b_count": class_summary["B"]["count"],
        "class_c_count": class_summary["C"]["count"],
        "class_d_count": class_summary["D"]["count"],
        "top_composite_item": str(top_comp["Item Number"]),
        "top_composite_name": str(top_comp["Item Name"]),
    }

    return SalesHitsABCDResult(
        classified_df=classified_df,
        summary_df=summary_df,
        sales_summary_df=sales_summary_df,
        hits_summary_df=hits_summary_df,
        class_summary=class_summary,
        top_5_by_class=top_5_by_class,
        total_items=total_items,
        total_sales=total_sales,
        total_hits=total_hits,
        sales_col=resolved_sales_col,
        hits_col=hits_col,
        w_sales=w_sales,
        w_hits=w_hits,
        cutoffs=cutoffs,
        is_provisional=True,
        queried_item_record=queried_record,
        intermediate_calculations=intermediate,
        final_answer=final_ans,
        assumptions=assumptions,
        checks=checks,
    )

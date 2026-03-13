"""
Supply Chain Performance Analyzer - Combined Version

Features:
- Kaggle dataset integration
- Priority-based weighting system for Quality, Time, Cost
- Enhanced cost simulation analysis
- Product performance analysis
- Supply chain performance analysis


"""

import os

import kagglehub
import matplotlib.pyplot as plt
import pandas as pd

HEALTH_COLORS = {"Green": "#2ecc71", "Yellow": "#f1c40f", "Red": "#e74c3c"}
HEALTH_ORDER = ["Green", "Yellow", "Red"]

# =============================================================================
# Step 1: Import data from Kaggle

DATASET_SLUG = "rahuljangir78/unilever-supply-chain-analysis"
path = kagglehub.dataset_download(DATASET_SLUG)
print("Path to dataset files:", path)

# Read Excel file
file_path = os.path.join(path, "Supply Chain Analytics Uniliver.xlsx")
df_raw = pd.read_excel(file_path)
print(df_raw.head())


# =============================================================================
# Step 1-2: Clean / standardize data

COLUMN_NAMES = [
    "Product type",
    "SKU",
    "Price",
    "Availability",
    "Total products sold",
    "Sales",
    "Customer demographics",
    "Stock levels",
    "Total lead times",
    "Order quantities",
    "Shipping lead time",
    "Shipping carriers",
    "Shipping costs",
    "Supplier",
    "Supplier lead time",
    "Production quantities",
    "Manufacturing lead time",
    "Manufacturing costs",
    "Inspection results",
    "Defect rates",
    "Transportation modes",
    "Routes",
    "Costs",
]


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_excel(filepath)

    # Rename columns
    df.columns = COLUMN_NAMES

    # Assumption: "Price" is average historical price
    df["Sales"] = df["Total products sold"] * df["Price"]
    df["Total lead times"] = (
        df["Shipping lead time"] + df["Supplier lead time"] + df["Manufacturing lead time"]
    )

    # Cost simulation
    df["Total Costs Simulation"] = df["Costs"] * (
        (df["Availability"] + df["Total products sold"] + df["Stock levels"] + df["Order quantities"])
        / df["Production quantities"]
    )

    print("Data loaded successfully!")
    print(f"  Total records: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    return df


# =============================================================================
# Step 1-3-1: Priority / weight parameters - user input and validation

def get_priority_weights():
    print("Please rank the following dimensions (1=Most Important, 2=Medium, 3=Least Important):\n")

    priorities = {}
    dim_names = ["Quality", "Time", "Cost"]
    dim_keys = ["quality", "time", "cost"]

    for name, key in zip(dim_names, dim_keys):
        while True:
            try:
                rank = int(input(f"For {name} (1-3): ").strip())
                if rank in (1, 2, 3):
                    priorities[key] = rank
                    break
                print("Error: Please enter 1, 2, or 3.")
            except ValueError:
                print("Error: Please enter a number (1-3).")

    # Prevent duplicated ranks
    if len(set(priorities.values())) != 3:
        print("Error: Duplicate priority ranking detected. Using default: Quality > Time > Cost.")
        priorities = {"quality": 1, "time": 2, "cost": 3}

    print(f"Priority set as: {sorted(priorities.items(), key=lambda x: x[1])}")

    weight_map = {1: 0.50, 2: 0.30, 3: 0.20}
    weights = {dim: weight_map[rank] for dim, rank in priorities.items()}

    strategy_key = min(priorities, key=priorities.get)  # rank=1
    strategy_names = {
        "quality": "Quality-First",
        "time": "Speed-First",
        "cost": "Cost-First",
    }
    strategy_mode = strategy_names[strategy_key]
    print(f"Strategy Mode: {strategy_mode}")

    return weights, strategy_mode


# =============================================================================
# Step 1-3-2: Priority / weight parameters - calculation helpers

def calculate_inventory_health(df: pd.DataFrame) -> pd.DataFrame:
    """
    Logic:
      - Stock Coverage = (Availability + Stock levels + Order quantities) / Total products sold

    Health Status:
      Red:    Stock < 10% of sales
      Yellow: Stock 10-30% of sales
      Green:  Stock > 30% of sales
    """
    df = df.copy()

    df["Stock_Coverage"] = (
        df["Stock levels"] + df["Availability"] + df["Order quantities"]
    ) / df["Total products sold"]

    def classify_health(coverage: float) -> str:
        if coverage < 0.1:
            return "Red"
        if coverage < 0.3:
            return "Yellow"
        return "Green"

    df["Inventory_Health"] = df["Stock_Coverage"].apply(classify_health)
    return df


def calculate_supplier_health(df: pd.DataFrame, weights: dict) -> dict:
    """
    Uses priorities as coefficients.

    Metrics:
      - Quality: Inspection pass rate & defect rate
      - Time: Lead times
      - Cost: Total cost simulation & shipping cost + cost-to-price ratio
    """
    scores = {
        "quality": {},
        "time": {},
        "cost": {},
    }

    # -----------------------------
    # QUALITY
    scores["quality"]["pass_rate_value"] = (df["Inspection results"] == "Pass").sum() / len(df) * 100
    scores["quality"]["avg_defect_value"] = df["Defect rates"].mean()

    pr = scores["quality"]["pass_rate_value"]
    if pr >= 90:
        scores["quality"]["pass_rate_score"] = 5
    elif pr >= 80:
        scores["quality"]["pass_rate_score"] = 4
    elif pr >= 70:
        scores["quality"]["pass_rate_score"] = 3
    else:
        scores["quality"]["pass_rate_score"] = 2

    dr = scores["quality"]["avg_defect_value"]
    if dr <= 1:
        scores["quality"]["defect_rate_score"] = 5
    elif dr <= 2:
        scores["quality"]["defect_rate_score"] = 4
    elif dr <= 2.5:
        scores["quality"]["defect_rate_score"] = 3
    elif dr <= 3.5:
        scores["quality"]["defect_rate_score"] = 2
    else:
        scores["quality"]["defect_rate_score"] = 1

    scores["quality"]["total"] = scores["quality"]["pass_rate_score"] + scores["quality"]["defect_rate_score"]

    # -----------------------------
    # TIME

    scores["time"]["avg_lead_time_value"] = df["Total lead times"].mean()
    scores["time"]["avg_shipping_time_value"] = df["Shipping lead time"].mean()
    scores["time"]["avg_supplier_time_value"] = df["Supplier lead time"].mean()
    scores["time"]["avg_mfg_time_value"] = df["Manufacturing lead time"].mean()

    lt = scores["time"]["avg_lead_time_value"]
    if lt <= 10:
        scores["time"]["lead_time_score"] = 5
    elif lt <= 30:
        scores["time"]["lead_time_score"] = 4
    elif lt <= 40:
        scores["time"]["lead_time_score"] = 3
    else:
        scores["time"]["lead_time_score"] = 2

    st = scores["time"]["avg_shipping_time_value"]
    if st <= 3:
        scores["time"]["shipping_time_score"] = 5
    elif st <= 8:
        scores["time"]["shipping_time_score"] = 4
    elif st <= 10:
        scores["time"]["shipping_time_score"] = 3
    else:
        scores["time"]["shipping_time_score"] = 2

    scores["time"]["total"] = scores["time"]["lead_time_score"] + scores["time"]["shipping_time_score"]

    # -----------------------------
    # COST

    scores["cost"]["avg_total_cost_value"] = df["Total Costs Simulation"].mean()
    scores["cost"]["avg_shipping_cost_value"] = df["Shipping costs"].mean()
    scores["cost"]["avg_mfg_cost_value"] = df["Manufacturing costs"].mean()

    df_cost = df.copy()
    df_cost["Unit_Cost"] = df_cost["Total Costs Simulation"] / df_cost["Order quantities"]
    scores["cost"]["avg_unit_cost_value"] = df_cost["Unit_Cost"].mean()

    df_cost["Cost_to_Price_Ratio"] = df_cost["Unit_Cost"] / df_cost["Price"]
    scores["cost"]["avg_cost_to_price_ratio"] = df_cost["Cost_to_Price_Ratio"].mean()

    avg_ratio = scores["cost"]["avg_cost_to_price_ratio"]
    if avg_ratio <= 0.40:
        scores["cost"]["unit_cost_efficiency_score"] = 5
    elif avg_ratio <= 0.50:
        scores["cost"]["unit_cost_efficiency_score"] = 4
    elif avg_ratio <= 0.60:
        scores["cost"]["unit_cost_efficiency_score"] = 3
    elif avg_ratio <= 0.70:
        scores["cost"]["unit_cost_efficiency_score"] = 2
    else:
        scores["cost"]["unit_cost_efficiency_score"] = 1

    sc = scores["cost"]["avg_shipping_cost_value"]
    if sc <= 5:
        scores["cost"]["shipping_cost_score"] = 5
    elif sc <= 8:
        scores["cost"]["shipping_cost_score"] = 4
    elif sc <= 10:
        scores["cost"]["shipping_cost_score"] = 3
    else:
        scores["cost"]["shipping_cost_score"] = 2

    scores["cost"]["total"] = scores["cost"]["unit_cost_efficiency_score"] + scores["cost"]["shipping_cost_score"]

    # -----------------------------
    # WEIGHTED OVERALL HEALTH SCORE

    normalized_scores = {
        "quality": scores["quality"]["total"] / 10,
        "time": scores["time"]["total"] / 10,
        "cost": scores["cost"]["total"] / 10,
    }

    weighted_score = (
        normalized_scores["quality"] * weights["quality"]
        + normalized_scores["time"] * weights["time"]
        + normalized_scores["cost"] * weights["cost"]
    )

    final_score = weighted_score * 100

    if final_score >= 75:
        overall_health = "Green"
    elif final_score >= 50:
        overall_health = "Yellow"
    else:
        overall_health = "Red"

    return {
        "Pass Rate": scores["quality"]["pass_rate_value"],
        "Avg Defect Rate": scores["quality"]["avg_defect_value"],
        "Quality Score": scores["quality"]["total"],
        "Avg Lead Time": scores["time"]["avg_lead_time_value"],
        "Avg Shipping Time": scores["time"]["avg_shipping_time_value"],
        "Avg Supplier Time": scores["time"]["avg_supplier_time_value"],
        "Avg Manufacturing Time": scores["time"]["avg_mfg_time_value"],
        "Time Score": scores["time"]["total"],
        "Avg Unit Cost": scores["cost"]["avg_unit_cost_value"],
        "Avg Cost-to-Price Ratio": scores["cost"]["avg_cost_to_price_ratio"],
        "Avg Total Cost": scores["cost"]["avg_total_cost_value"],
        "Avg Shipping Cost": scores["cost"]["avg_shipping_cost_value"],
        "Avg Manufacturing Cost": scores["cost"]["avg_mfg_cost_value"],
        "Cost Score": scores["cost"]["total"],
        "Weighted Score": final_score,
        "Health Status": overall_health,
        "Score_Breakdown": scores,
    }


# =============================================================================
# Step 3: Product Performance Analysis


def analyze_product_performance(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("PRODUCT PERFORMANCE ANALYSIS")
    print("=" * 70)

    print("\n1. Top 5 Best-Selling Products:")
    top_products = df.nlargest(5, "Total products sold")[
        ["SKU", "Product type", "Total products sold", "Sales", "Price"]
    ]
    print(top_products.to_string(index=False))

    print("\n2. Inventory Health Status:")
    health_counts = df["Inventory_Health"].value_counts()
    print(f"   🟢 Green (Healthy):    {health_counts.get('Green', 0)} products")
    print(f"   🟡 Yellow (Moderate):  {health_counts.get('Yellow', 0)} products")
    print(f"   🔴 Red (Critical):     {health_counts.get('Red', 0)} products")

    print("\n3. Products Requiring Immediate Attention:")
    critical_products = df[df["Inventory_Health"] == "Red"].nsmallest(5, "Stock_Coverage")[
        ["SKU", "Product type", "Stock_Coverage", "Total products sold", "Stock levels"]
    ]
    if len(critical_products) > 0:
        print(critical_products.to_string(index=False))
    else:
        print("No critical inventory issues!")

    create_product_charts(df)


def create_product_charts(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Product Performance Dashboard", fontsize=16, fontweight="bold")

    # Chart 1: Top 10 Products by Sales Volume
    ax1 = axes[0, 0]
    top_10_sales = (
        df.nlargest(10, "Total products sold")[["SKU", "Total products sold"]]
        .set_index("SKU")
    )
    top_10_sales.plot(kind="barh", ax=ax1, legend=False, edgecolor="black")
    ax1.set_title("Top 10 Products by Sales Volume", fontweight="bold")
    ax1.set_xlabel("Total Products Sold")

    # Chart 2: Inventory Health Distribution
    ax2 = axes[0, 1]
    health_counts = df["Inventory_Health"].value_counts()
    ax2.pie(
        health_counts.values,
        labels=health_counts.index,
        autopct="%1.1f%%",
        startangle=90,
    )
    ax2.set_title("Inventory Health Distribution", fontweight="bold")

    # Chart 3: Product Type Performance
    ax3 = axes[1, 0]
    product_type_sales = df.groupby("Product type")["Total products sold"].sum().sort_values(ascending=False)
    product_type_sales.plot(kind="bar", ax=ax3, edgecolor="black")
    ax3.set_title("Sales by Product Type", fontweight="bold")
    ax3.set_ylabel("Total Sales")
    ax3.set_xlabel("Product Type")
    ax3.tick_params(axis="x", rotation=45)

    # Chart 4: Stock Coverage Distribution
    ax4 = axes[1, 1]
    df_plot = df.copy()
    df_plot["Coverage_Category"] = pd.cut(
        df_plot["Stock_Coverage"],
        bins=[0, 0.1, 0.3, 0.5, 1.0, float("inf")],
        labels=["<10%", "10-30%", "30-50%", "50-100%", ">100%"],
    )
    coverage_counts = df_plot["Coverage_Category"].value_counts().sort_index()
    coverage_counts.plot(kind="bar", ax=ax4, edgecolor="black")
    ax4.set_title("Stock Coverage Distribution", fontweight="bold")
    ax4.set_ylabel("Number of Products")
    ax4.set_xlabel("Stock Coverage Range")
    ax4.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig("product_performance_dashboard.png", dpi=300, bbox_inches="tight")
    print("\n Chart saved: product_performance_dashboard.png")


# =============================================================================
# Step 4: Supply Chain Performance Analysis
# =============================================================================

def analyze_supply_chain_performance(df: pd.DataFrame, weights: dict, strategy_mode: str) -> None:
    print("\n" + "=" * 70)
    print("🔗 SUPPLY CHAIN PERFORMANCE ANALYSIS")
    print("=" * 70)

    health = calculate_supplier_health(df, weights)

    print(f"\n Overall Supply Chain Health: {health['Health Status']}")
    print(f"   Weighted Score: {health['Weighted Score']:.1f}/100")
    print(f"\n   Quality Score: {health['Quality Score']}/10")
    print(f"   Time Score: {health['Time Score']}/10")
    print(f"   Cost Score: {health['Cost Score']}/10")

    print("\n1.  Supplier Performance (Weighted by Priority):")

    supplier_perf = df.groupby("Supplier").agg(
        **{
            "Avg Defect Rate": ("Defect rates", "mean"),
            "Avg Lead Time": ("Total lead times", "mean"),
            "Avg Total Cost": ("Total Costs Simulation", "mean"),
            "Pass Rate %": ("Inspection results", lambda x: (x == "Pass").sum() / len(x) * 100),
        }
    ).round(2)

    supplier_perf["Quality_Score"] = (
        supplier_perf["Pass Rate %"] - supplier_perf["Avg Defect Rate"] * 10
    ).clip(0, 100)

    supplier_perf["Time_Score"] = 100 - (
        supplier_perf["Avg Lead Time"] / supplier_perf["Avg Lead Time"].max() * 100
    )

    supplier_perf["Cost_Score"] = 100 - (
        supplier_perf["Avg Total Cost"] / supplier_perf["Avg Total Cost"].max() * 100
    )

    supplier_perf["Weighted Score"] = (
        supplier_perf["Quality_Score"] * weights["quality"]
        + supplier_perf["Time_Score"] * weights["time"]
        + supplier_perf["Cost_Score"] * weights["cost"]
    )

    supplier_display = supplier_perf[
        ["Pass Rate %", "Avg Defect Rate", "Avg Lead Time", "Avg Total Cost", "Weighted Score"]
    ].sort_values("Weighted Score", ascending=False)

    supplier_display = supplier_display.rename(
        columns={
            "Avg Lead Time": "Lead Time (days)",
            "Avg Total Cost": "Total Cost ($)",
        }
    )

    print(supplier_display)
    print(f"\n   Best Supplier (by weighted score): {supplier_display.index[0]}")

    print("\n2. Transportation Mode Performance (Weighted):")

    transport_perf = df.groupby("Transportation modes").agg(
        **{
            "Avg Time (days)": ("Shipping lead time", "mean"),
            "Avg Cost ($)": ("Shipping costs", "mean"),
        }
    ).round(2)

    transport_perf["Time_Score"] = 100 - (
        transport_perf["Avg Time (days)"] / transport_perf["Avg Time (days)"].max() * 100
    )
    transport_perf["Cost_Score"] = 100 - (
        transport_perf["Avg Cost ($)"] / transport_perf["Avg Cost ($)"].max() * 100
    )
    transport_perf["Weighted Score"] = (
        transport_perf["Time_Score"] * weights["time"]
        + transport_perf["Cost_Score"] * weights["cost"]
    )

    transport_display = transport_perf[["Avg Time (days)", "Avg Cost ($)", "Weighted Score"]].sort_values(
        "Weighted Score", ascending=False
    )

    print(transport_display)
    print(f"\n   Best Transport Mode (by weighted score): {transport_display.index[0]}")

    print("\n3. Quality Issues:")
    high_defect = df[df["Defect rates"] > df["Defect rates"].quantile(0.75)]
    print(f"   Products with high defect rates (>75th percentile): {len(high_defect)}")
    if len(high_defect) > 0:
        print("\n   Top 5 problematic products:")
        problem_products = high_defect.nlargest(5, "Defect rates")[["SKU", "Product type", "Defect rates", "Supplier"]]
        print(problem_products.to_string(index=False))

    create_supply_chain_charts(df, supplier_display, transport_display, health, strategy_mode, weights)


import matplotlib.ticker as mtick


def create_product_charts(df: pd.DataFrame) -> None:
    """
    Improved product performance dashboard visuals.
    """
    # Use a copy to avoid side effects
    d = df.copy()

    # Build coverage categories (if not already present)
    d["Coverage_Category"] = pd.cut(
        d["Stock_Coverage"],
        bins=[0, 0.1, 0.3, 0.5, 1.0, float("inf")],
        labels=["<10%", "10–30%", "30–50%", "50–100%", ">100%"],
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle("Product Performance Dashboard", fontsize=16, fontweight="bold")

    # --- Chart 1: Top 10 SKUs by units sold (horizontal bar, readable labels)
    ax = axes[0, 0]
    top10 = d.nlargest(10, "Total products sold")[["SKU", "Total products sold"]].sort_values(
        "Total products sold"
    )
    ax.barh(top10["SKU"].astype(str), top10["Total products sold"])
    ax.set_title("Top 10 SKUs by Units Sold", fontweight="bold")
    ax.set_xlabel("Units Sold")
    ax.grid(True, axis="x", alpha=0.3)

    # Value labels
    xmax = top10["Total products sold"].max()
    for y, v in enumerate(top10["Total products sold"]):
        ax.text(v + 0.01 * xmax, y, f"{int(v)}", va="center", fontsize=9)

    # --- Chart 2: Inventory health distribution (bar instead of pie)
    ax = axes[0, 1]
    health_counts = d["Inventory_Health"].value_counts().reindex(["Green", "Yellow", "Red"]).fillna(0)
    ax.bar(
        health_counts.index,
        health_counts.values,
        color=[HEALTH_COLORS[h] for h in health_counts.index],
        edgecolor="black",
        linewidth=0.4,
    )

    ax.set_title("Inventory Health Distribution", fontweight="bold")
    ax.set_xlabel("Health")
    ax.set_ylabel("Number of Products")
    ax.grid(True, axis="y", alpha=0.3)

    # Value labels
    ymax = health_counts.max() if health_counts.max() > 0 else 1
    for i, v in enumerate(health_counts.values):
        ax.text(i, v + 0.03 * ymax, f"{int(v)}", ha="center", fontsize=9)

    # --- Chart 3: Product type totals (horizontal bar for readability)
    ax = axes[1, 0]
    by_type = d.groupby("Product type")["Total products sold"].sum().sort_values()
    ax.barh(by_type.index.astype(str), by_type.values)
    ax.set_title("Total Units Sold by Product Type", fontweight="bold")
    ax.set_xlabel("Units Sold")
    ax.grid(True, axis="x", alpha=0.3)

    # --- Chart 4: Stock coverage distribution (ordered bars + grid)
    ax = axes[1, 1]
    coverage_counts = d["Coverage_Category"].value_counts().reindex(
        ["<10%", "10–30%", "30–50%", "50–100%", ">100%"]
    ).fillna(0)
    ax.bar(coverage_counts.index.astype(str), coverage_counts.values)
    ax.set_title("Stock Coverage Distribution", fontweight="bold")
    ax.set_xlabel("Coverage Range (Stock vs Sales)")
    ax.set_ylabel("Number of Products")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=20)

    # Export
    plt.savefig("product_performance_dashboard.png", dpi=300, bbox_inches="tight")
    print("\n Chart saved: product_performance_dashboard.png")


import numpy as np
import matplotlib.ticker as mtick


def _style_ax(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)


def _safe_series(df, col):
    # Helper: avoid crashes if a column has weird dtype
    return pd.to_numeric(df[col], errors="coerce")


# =============================================================================
# PRODUCT DASHBOARD (1 image, 4 charts)

def create_product_charts(df: pd.DataFrame) -> None:
    """
    Generates: product_performance_dashboard.png
    4 charts:
      1) Top SKUs by units sold (barh)
      2) Price vs Units Sold (bubble) with inventory health split
      3) Stock coverage distribution (hist)
      4) Inventory health by product type (100% stacked bar)
    """
    d = df.copy()

    # Ensure required columns exist
    for c in ["Stock_Coverage", "Inventory_Health"]:
        if c not in d.columns:
            raise ValueError(f"Missing required column: {c}. Make sure you called calculate_inventory_health(df).")

    # Clean numeric columns for plotting
    d["Price_num"] = _safe_series(d, "Price")
    d["Units_num"] = _safe_series(d, "Total products sold")
    d["Sales_num"] = _safe_series(d, "Sales")
    d["Coverage_num"] = _safe_series(d, "Stock_Coverage")

    # ---- Figure layout
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    fig.suptitle("Product Performance Dashboard", fontsize=16, fontweight="bold")

    # -----------------------
    # (1) Top SKUs by units sold

    ax = axes[0, 0]
    top_n = 12
    top = (
        d.dropna(subset=["Units_num"])
         .sort_values("Units_num", ascending=False)
         .head(top_n)
         .sort_values("Units_num", ascending=True)
    )
    labels = top["SKU"].astype(str).values
    vals = top["Units_num"].values

    ax.barh(labels, vals)
    _style_ax(ax, f"Top {top_n} SKUs by Units Sold", xlabel="Units Sold", ylabel="SKU")

    # Value labels
    xmax = np.nanmax(vals) if len(vals) else 1
    for i, v in enumerate(vals):
        ax.text(v + 0.01 * xmax, i, f"{int(v):,}", va="center", fontsize=9)

    # -----------------------
    # (2) Price vs Units Sold bubble (size = sales)

    ax = axes[0, 1]
    plot_df = d.dropna(subset=["Price_num", "Units_num", "Sales_num", "Inventory_Health"])

    # Bubble sizes: scaled sales (robust scaling)
    sales = plot_df["Sales_num"].clip(lower=0)
    if sales.max() > 0:
        sizes = 30 + 470 * (sales / sales.max())
    else:
        sizes = 60

    # Split by inventory health (keeps it readable without relying on emojis/colors in text)
    for status in HEALTH_ORDER:
        sub = plot_df[plot_df["Inventory_Health"] == status]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["Price_num"],
            sub["Units_num"],
            s=(30 + 470 * (sub["Sales_num"].clip(lower=0) / max(sales.max(), 1))),
            alpha=0.6,
            edgecolors="black",
            linewidths=0.4,
            label=status,
            color=HEALTH_COLORS[status],
        )

    _style_ax(
        ax,
        "Price vs Units Sold (Bubble size = Sales)",
        xlabel="Price",
        ylabel="Units Sold",
    )
    ax.legend(title="Inventory Health", frameon=True)

    # -----------------------
    # (3) Stock coverage distribution (hist)

    ax = axes[1, 0]
    cov = d["Coverage_num"].replace([np.inf, -np.inf], np.nan).dropna()
    # Cap extreme outliers for better visuals
    cov_cap = cov.clip(upper=cov.quantile(0.98)) if len(cov) else cov

    ax.hist(cov_cap, bins=25, edgecolor="black", alpha=0.85)
    _style_ax(
        ax,
        "Stock Coverage Distribution (capped at 98th percentile)",
        xlabel="Stock Coverage (Stock+Availability+Orders) / Units Sold",
        ylabel="Count of SKUs",
    )
    # Reference bands (thresholds)
    ax.axvline(0.1, linestyle="--", linewidth=1)
    ax.axvline(0.3, linestyle="--", linewidth=1)

    # -----------------------
    # (4) 100% stacked bar: Inventory health by product type

    ax = axes[1, 1]
    pt = d.dropna(subset=["Product type", "Inventory_Health"]).copy()
    if len(pt) == 0:
        ax.text(0.5, 0.5, "Not enough data to plot Product Type breakdown.", ha="center", va="center")
        ax.axis("off")
    else:
        counts = (
            pt.groupby(["Product type", "Inventory_Health"])
              .size()
              .unstack(fill_value=0)
              .reindex(columns=["Green", "Yellow", "Red"], fill_value=0)
        )
        # Convert to % per product type
        pct = counts.div(counts.sum(axis=1), axis=0) * 100
        pct = pct.sort_values("Red", ascending=False)  # show worst first

        y = np.arange(len(pct.index))
        left = np.zeros(len(pct.index))
        for col in HEALTH_ORDER:
            ax.barh(
                pct.index.astype(str),
                pct[col].values,
                left=left,
                edgecolor="black",
                linewidth=0.3,
                label=col,
                color=HEALTH_COLORS[col],
            )
            left += pct[col].values

        _style_ax(ax, "Inventory Health Mix by Product Type (100% stacked)", xlabel="Share of SKUs (%)")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.legend(title="Health", frameon=True)

    plt.savefig("product_performance_dashboard.png", dpi=300, bbox_inches="tight")
    print("\n Saved: product_performance_dashboard.png")


# =============================================================================
# SUPPLY CHAIN DASHBOARD (1 image, 4 charts)

import numpy as np
import matplotlib.ticker as mtick


def _style_ax(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)


def create_supply_chain_charts(
    df: pd.DataFrame,
    supplier_perf: pd.DataFrame,
    transport_perf: pd.DataFrame,
    health: dict,
    strategy_mode: str,
    weights: dict,
) -> None:
    """
    Generates: supply_chain_performance_weighted.png
    4 charts:
      1) KPI card
      2) Supplier bubble map: Lead Time vs Defect (size=cost, color=weighted score)
      3) Top suppliers by weighted score (barh)
      4) Transport modes: Time vs Cost (scatter) + labels
    """

    # ---------- Column name compatibility ----------
    # Accept either naming style from different parts of your code.
    def pick_col(df_, candidates):
        for c in candidates:
            if c in df_.columns:
                return c
        return None

    defect_col = pick_col(supplier_perf, ["Defect Rate", "Avg Defect Rate"])
    lead_col = pick_col(supplier_perf, ["Lead Time (days)", "Avg Lead Time"])
    cost_col = pick_col(supplier_perf, ["Total Cost ($)", "Avg Total Cost"])
    w_col = pick_col(supplier_perf, ["Weighted Score", "Weighted_Score"])

    if not all([defect_col, lead_col, cost_col, w_col]):
        missing = []
        if not defect_col: missing.append("Defect (Avg Defect Rate / Defect Rate)")
        if not lead_col: missing.append("Lead Time")
        if not cost_col: missing.append("Total Cost")
        if not w_col: missing.append("Weighted Score")
        raise ValueError(
            "Supplier performance table is missing required columns: "
            + ", ".join(missing)
            + f"\nAvailable columns: {list(supplier_perf.columns)}"
        )

    t_time_col = pick_col(transport_perf, ["Avg Time (days)", "Shipping lead time"])
    t_cost_col = pick_col(transport_perf, ["Avg Cost ($)", "Shipping costs"])
    t_w_col = pick_col(transport_perf, ["Weighted Score", "Weighted_Score"])

    if not all([t_time_col, t_cost_col, t_w_col]):
        missing = []
        if not t_time_col: missing.append("Avg Time (days)")
        if not t_cost_col: missing.append("Avg Cost ($)")
        if not t_w_col: missing.append("Weighted Score")
        raise ValueError(
            "Transport performance table is missing required columns: "
            + ", ".join(missing)
            + f"\nAvailable columns: {list(transport_perf.columns)}"
        )

    # ---------- Figure ----------
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    fig.suptitle(
        f"Supply Chain Performance Dashboard — {strategy_mode}",
        fontsize=16,
        fontweight="bold",
    )

    # (1) KPI card
    ax = axes[0, 0]
    ax.axis("off")
    status_bg = {"Green": "#eef7ee", "Yellow": "#fff8e6", "Red": "#fdeeee"}
    ax.add_patch(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            color=status_bg.get(health["Health Status"], "white"),
            zorder=-1,
        )
    )
    kpi = "\n".join(
        [
            "KEY PERFORMANCE INDICATORS",
            "",
            f"Weights: Quality {weights['quality']*100:.0f}% | Time {weights['time']*100:.0f}% | Cost {weights['cost']*100:.0f}%",
            "",
            f"Quality: {health['Quality Score']}/10   (Pass {health['Pass Rate']:.1f}% | Defect {health['Avg Defect Rate']:.2f}%)",
            f"Time:    {health['Time Score']}/10     (Lead Time {health['Avg Lead Time']:.1f} days)",
            f"Cost:    {health['Cost Score']}/10     (Cost/Price {health['Avg Cost-to-Price Ratio']:.1%})",
            "",
            f"Weighted Score: {health['Weighted Score']:.1f}/100",
            f"Health Status:  {health['Health Status']}",
        ]
    )
    ax.text(0.03, 0.97, kpi, va="top", ha="left", fontsize=10, linespacing=1.35)

    # (2) Supplier bubble map
    ax = axes[0, 1]
    sp = supplier_perf.copy()

    x = pd.to_numeric(sp[lead_col], errors="coerce")
    y = pd.to_numeric(sp[defect_col], errors="coerce")
    c = pd.to_numeric(sp[w_col], errors="coerce")
    cost = pd.to_numeric(sp[cost_col], errors="coerce").clip(lower=0)

    # bubble size scaling
    if np.nanmax(cost.values) > 0:
        s = 80 + 720 * (cost / np.nanmax(cost.values))
    else:
        s = 200

    sc = ax.scatter(x, y, s=s, c=c, alpha=0.75, edgecolors="black", linewidths=0.4)
    _style_ax(
        ax,
        "Suppliers: Lead Time vs Defect Rate (size = cost)",
        xlabel="Avg Lead Time (days)",
        ylabel="Avg Defect Rate",
    )
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("Weighted Score")

    # annotate top 5 suppliers by weighted score
    top5 = sp.sort_values(w_col, ascending=False).head(5)
    for name, row in top5.iterrows():
        ax.annotate(
            str(name),
            (row[lead_col], row[defect_col]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )

    # (3) Top suppliers barh
    ax = axes[1, 0]
    top_n = 12
    srank = sp[w_col].sort_values(ascending=False).head(top_n).sort_values()
    ax.barh(srank.index.astype(str), srank.values, edgecolor="black", linewidth=0.3)
    _style_ax(ax, f"Top {top_n} Suppliers by Weighted Score", xlabel="Weighted Score (0–100)", ylabel="Supplier")
    ax.set_xlim(0, 100)
    for i, v in enumerate(srank.values):
        ax.text(v + 1, i, f"{v:.1f}", va="center", fontsize=9)

    # (4) Transport modes scatter: time vs cost
    ax = axes[1, 1]
    tp = transport_perf.copy()

    tx = pd.to_numeric(tp[t_time_col], errors="coerce")
    ty = pd.to_numeric(tp[t_cost_col], errors="coerce")
    tw = pd.to_numeric(tp[t_w_col], errors="coerce")

    sc2 = ax.scatter(tx, ty, s=260, c=tw, alpha=0.8, edgecolors="black", linewidths=0.5)
    _style_ax(
        ax,
        "Transport Modes: Time vs Cost (color = weighted score)",
        xlabel="Avg Shipping Time (days)",
        ylabel="Avg Shipping Cost ($)",
    )
    cb2 = plt.colorbar(sc2, ax=ax)
    cb2.set_label("Weighted Score")

    for mode in tp.index.astype(str):
        ax.annotate(
            mode,
            (tp.loc[mode, t_time_col], tp.loc[mode, t_cost_col]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )

    plt.savefig("./supply_chain_performance_weighted.png", dpi=300, bbox_inches="tight")
    print("\n Saved: supply_chain_performance_weighted.png")





# =============================================================================
# Main program

def main() -> None:
    print("\n" + "=" * 70)
    print("SUPPLY CHAIN PERFORMANCE ANALYZER")
    print("=" * 70)

    df = load_data(file_path)

    weights, strategy_mode = get_priority_weights()

    df = calculate_inventory_health(df)

    print("\n What would you like to analyze?")
    print("   1. Product Performance")
    print("   2. Supply Chain Performance (with priority weights)")
    print("   3. Both")

    choice = input("\nEnter your choice (1/2/3): ").strip()

    if choice == "1":
        analyze_product_performance(df)
    elif choice == "2":
        analyze_supply_chain_performance(df, weights, strategy_mode)
    elif choice == "3":
        analyze_product_performance(df)
        analyze_supply_chain_performance(df, weights, strategy_mode)
    else:
        print("Invalid choice. Running full analysis.")
        analyze_product_performance(df)
        analyze_supply_chain_performance(df, weights, strategy_mode)

    print("\n" + "=" * 70)
    print("Analysis Complete!")
    print("   Charts saved in current directory")
    print(f"   Strategy Mode: {strategy_mode}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
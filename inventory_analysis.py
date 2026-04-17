from __future__ import annotations

from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Dataset 1.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * radius_km * asin(sqrt(a))


def first_loss_function(z_value: float) -> float:
    nd = NormalDist()
    return nd.pdf(z_value) - z_value * (1 - nd.cdf(z_value))


def load_data() -> dict[str, pd.DataFrame]:
    product = pd.read_excel(DATA_FILE, sheet_name="Product Info")
    customer = pd.read_excel(DATA_FILE, sheet_name="Customer Info")
    order = pd.read_excel(DATA_FILE, sheet_name="Customer Orders")
    site = pd.read_excel(DATA_FILE, sheet_name="Site Info").iloc[:8].copy()
    warehouse = pd.read_excel(DATA_FILE, sheet_name="Warehousing Info")
    transport = pd.read_excel(DATA_FILE, sheet_name="Transportation Info")
    shipment = pd.read_excel(DATA_FILE, sheet_name="Shipment Summary")

    order = order[["Dealer ID", "SKU Code", "Quantity (units)", "Order Date"]].copy()
    order["Order Date"] = pd.to_datetime(order["Order Date"])

    site = site[["Site Name", "City", "Longitude", "Latitude", "Site Type"]].copy()

    return {
        "product": product,
        "customer": customer,
        "order": order,
        "site": site,
        "warehouse": warehouse,
        "transport": transport,
        "shipment": shipment,
    }


def prepare_network_frames(data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    customer = data["customer"].copy()
    site = data["site"].copy()
    shipment = data["shipment"].copy()

    dealer_origin = (
        shipment.groupby(["Destination", "Origin"], as_index=False)["Quantity (units)"]
        .sum()
        .sort_values(["Destination", "Quantity (units)"], ascending=[True, False])
        .drop_duplicates("Destination")
        .rename(columns={"Destination": "Dealer ID", "Origin": "Baseline Site"})
    )
    customer = customer.merge(dealer_origin[["Dealer ID", "Baseline Site"]], on="Dealer ID", how="left")

    rdcs = site[site["Site Type"] == "Regional DC"].copy()
    hubs = site[site["Site Type"] == "Central Hub"].copy()

    for _, row in rdcs.iterrows():
        customer[f"dist_{row['Site Name']}"] = customer.apply(
            lambda x: haversine_km(x["Latitude"], x["Longitude"], row["Latitude"], row["Longitude"]),
            axis=1,
        )
    for _, row in hubs.iterrows():
        customer[f"dist_{row['Site Name']}"] = customer.apply(
            lambda x: haversine_km(x["Latitude"], x["Longitude"], row["Latitude"], row["Longitude"]),
            axis=1,
        )

    customer["A_site"] = customer[[f"dist_{name}" for name in rdcs["Site Name"]]].idxmin(axis=1).str.replace(
        "dist_", "", regex=False
    )
    customer["A_distance_km"] = customer.apply(lambda x: x[f"dist_{x['A_site']}"], axis=1)
    customer["BC_site"] = customer[[f"dist_{name}" for name in hubs["Site Name"]]].idxmin(axis=1).str.replace(
        "dist_", "", regex=False
    )
    customer["BC_distance_km"] = customer.apply(lambda x: x[f"dist_{x['BC_site']}"], axis=1)

    orders = data["order"].copy()
    orders = orders.merge(
        data["product"][["SKU Code", "Demand Class", "Unit Value (RMB/unit)", "Order Processing Time (days)"]],
        on="SKU Code",
        how="left",
    )
    orders = orders.merge(
        customer[
            [
                "Dealer ID",
                "Baseline Site",
                "A_site",
                "A_distance_km",
                "BC_site",
                "BC_distance_km",
            ]
        ],
        on="Dealer ID",
        how="left",
    )

    return customer, orders


def demand_summary(orders: pd.DataFrame, product_info: pd.DataFrame) -> pd.DataFrame:
    daily_sku = orders.groupby(["SKU Code", "Order Date"], as_index=False)["Quantity (units)"].sum()
    summary = (
        daily_sku.groupby("SKU Code")["Quantity (units)"]
        .agg(daily_mean="mean", daily_std="std", annual_demand="sum")
        .reset_index()
    )
    summary = summary.merge(product_info[["SKU Code", "Demand Class"]], on="SKU Code", how="left")
    summary["demand_share"] = summary["annual_demand"] / summary["annual_demand"].sum()
    summary["abc_check"] = summary["Demand Class"].apply(
        lambda x: "A-class (2 SKUs, fixed by case)" if x == "A-class" else "B/C-class (7 SKUs, fixed by case)"
    )
    return summary.sort_values("annual_demand", ascending=False)


def monthly_seasonality(orders: pd.DataFrame) -> pd.DataFrame:
    monthly = orders.copy()
    monthly["Month"] = monthly["Order Date"].dt.month
    result = (
        monthly.groupby(["SKU Code", "Month"], as_index=False)["Quantity (units)"]
        .sum()
        .rename(columns={"Quantity (units)": "Monthly Demand"})
    )
    total = result.groupby("SKU Code")["Monthly Demand"].transform("sum")
    result["Monthly Share"] = result["Monthly Demand"] / total
    return result


def get_holding_rate_map(warehouse: pd.DataFrame) -> dict[str, float]:
    return dict(zip(warehouse["Site Name"], warehouse["Inventory Holding Cost (%)"] / 100))


def inventory_policy(
    orders: pd.DataFrame,
    product_info: pd.DataFrame,
    assign_col: str,
    holding_rate_map: dict[str, float],
    scenario_name: str,
    service_target: float,
    lead_time_days: int,
    review_days: int,
    class_filter: str | None = None,
) -> pd.DataFrame:
    scoped = orders.copy()
    if class_filter == "A":
        scoped = scoped[scoped["Demand Class"] == "A-class"]
    elif class_filter == "BC":
        scoped = scoped[scoped["Demand Class"] != "A-class"]

    daily = scoped.groupby([assign_col, "SKU Code", "Order Date"], as_index=False)["Quantity (units)"].sum()
    policy = (
        daily.groupby([assign_col, "SKU Code"])["Quantity (units)"]
        .agg(daily_mean="mean", daily_std="std", annual_demand="sum")
        .reset_index()
        .rename(columns={assign_col: "Site Name"})
    )
    policy = policy.merge(
        product_info[["SKU Code", "Demand Class", "Unit Value (RMB/unit)"]],
        on="SKU Code",
        how="left",
    )

    z_value = NormalDist().inv_cdf(service_target)
    policy["lead_time_days"] = lead_time_days
    policy["review_days"] = review_days
    policy["service_target"] = service_target
    policy["z_value"] = z_value
    policy["sigma_lt"] = policy["daily_std"].fillna(0) * (lead_time_days**0.5)
    policy["safety_stock"] = z_value * policy["sigma_lt"]
    policy["cycle_stock"] = policy["daily_mean"] * review_days / 2
    policy["reorder_point"] = policy["daily_mean"] * lead_time_days + policy["safety_stock"]
    policy["order_up_to_level"] = policy["reorder_point"] + policy["daily_mean"] * review_days
    policy["average_inventory_units"] = policy["safety_stock"] + policy["cycle_stock"]
    policy["inventory_value_rmb"] = policy["average_inventory_units"] * policy["Unit Value (RMB/unit)"]
    policy["holding_rate"] = policy["Site Name"].map(holding_rate_map)
    policy["holding_cost_rmb"] = policy["inventory_value_rmb"] * policy["holding_rate"]
    policy["expected_shortage_per_cycle"] = policy["sigma_lt"] * first_loss_function(z_value)
    policy["order_cycle_demand"] = policy["daily_mean"] * review_days
    policy["fill_rate_est"] = 1 - (
        policy["expected_shortage_per_cycle"] / policy["order_cycle_demand"].replace(0, pd.NA)
    ).fillna(0)
    policy["scenario"] = scenario_name
    return policy.sort_values(["Site Name", "annual_demand"], ascending=[True, False])


def scenario_summary(policy: pd.DataFrame, scenario_name: str) -> pd.DataFrame:
    weighted_fill = (policy["fill_rate_est"] * policy["annual_demand"]).sum() / policy["annual_demand"].sum()
    row = {
        "scenario": scenario_name,
        "avg_inventory_units": policy["average_inventory_units"].sum(),
        "safety_stock_units": policy["safety_stock"].sum(),
        "inventory_value_rmb": policy["inventory_value_rmb"].sum(),
        "holding_cost_rmb": policy["holding_cost_rmb"].sum(),
        "weighted_fill_rate": weighted_fill,
    }
    return pd.DataFrame([row])


def save_outputs(
    demand: pd.DataFrame,
    seasonality: pd.DataFrame,
    deployment: pd.DataFrame,
    baseline_policy: pd.DataFrame,
    future_policy: pd.DataFrame,
    scenario_compare: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    demand.to_csv(OUTPUT_DIR / "demand_summary.csv", index=False, encoding="utf-8-sig")
    seasonality.to_csv(OUTPUT_DIR / "monthly_seasonality.csv", index=False, encoding="utf-8-sig")
    deployment.to_csv(OUTPUT_DIR / "deployment_plan.csv", index=False, encoding="utf-8-sig")
    baseline_policy.to_csv(OUTPUT_DIR / "baseline_policy.csv", index=False, encoding="utf-8-sig")
    future_policy.to_csv(OUTPUT_DIR / "fy2026_policy.csv", index=False, encoding="utf-8-sig")
    scenario_compare.to_csv(OUTPUT_DIR / "scenario_comparison.csv", index=False, encoding="utf-8-sig")

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 6))
    demand_plot = demand.sort_values("annual_demand", ascending=False)
    sns.barplot(data=demand_plot, x="annual_demand", y="SKU Code", hue="abc_check", dodge=False)
    plt.title("FY2025 SKU Annual Demand by Fixed ABC Class")
    plt.xlabel("Annual demand (units)")
    plt.ylabel("SKU")
    plt.legend(title="ABC class definition")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "demand_by_sku.png", dpi=200)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    fig.suptitle("Baseline vs FY2026 Comparison", fontsize=16, y=0.98)

    chart_specs = [
        ("inventory_value_rmb", "Inventory Value", 1_000_000, "RMB mn"),
        ("holding_cost_rmb", "Holding Cost", 1_000_000, "RMB mn"),
        ("safety_stock_units", "Safety Stock", 1, "units"),
    ]
    palette = {"FY2025 Baseline": "#4c72b0", "FY2026 Redesigned": "#dd8452"}

    for ax, (metric, title, scale, y_label) in zip(axes, chart_specs):
        plot_df = scenario_compare[["scenario", metric]].copy()
        plot_df["plot_value"] = plot_df[metric] / scale
        sns.barplot(data=plot_df, x="scenario", y="plot_value", hue="scenario", palette=palette, dodge=False, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(y_label)
        ax.tick_params(axis="x", rotation=12)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

        y_max = plot_df["plot_value"].max()
        for idx, row in plot_df.reset_index(drop=True).iterrows():
            label = f"{int(round(row[metric])):,}" if metric == "safety_stock_units" else f"{row[metric] / 1_000_000:.1f}"
            ax.text(
                idx,
                row["plot_value"] + y_max * 0.03,
                label,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[name]) for name in palette]
    fig.legend(handles, list(palette.keys()), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUTPUT_DIR / "baseline_vs_fy2026.png", dpi=200)
    plt.close(fig)

    plt.figure(figsize=(6, 5))
    sns.barplot(data=scenario_compare, x="scenario", y="safety_stock_units", hue="scenario", legend=False)
    plt.title("Safety Stock Comparison")
    plt.xlabel("")
    plt.ylabel("Safety stock (units)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "safety_stock_comparison.png", dpi=200)
    plt.close()


def build_deployment_plan(customer: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    a_orders = orders[orders["Demand Class"] == "A-class"]
    a_coverage = (
        a_orders.loc[a_orders["A_distance_km"] <= 960, "Quantity (units)"].sum() / a_orders["Quantity (units)"].sum()
    )

    a_plan = (
        customer.groupby("A_site", as_index=False)
        .agg(dealer_count=("Dealer ID", "nunique"), avg_distance_km=("A_distance_km", "mean"))
        .rename(columns={"A_site": "Site Name"})
    )
    a_plan["Deployment Logic"] = "A类SKU前置到RDC"

    bc_plan = (
        customer.groupby("BC_site", as_index=False)
        .agg(dealer_count=("Dealer ID", "nunique"), avg_distance_km=("BC_distance_km", "mean"))
        .rename(columns={"BC_site": "Site Name"})
    )
    bc_plan["Deployment Logic"] = "B/C类SKU集中到Central Hub"

    deployment = pd.concat([a_plan, bc_plan], ignore_index=True)
    deployment["A_class_960km_coverage"] = a_coverage
    return deployment.sort_values(["Deployment Logic", "Site Name"])


def main() -> None:
    data = load_data()

    customer, orders = prepare_network_frames(data)
    holding_rate_map = get_holding_rate_map(data["warehouse"])

    demand = demand_summary(orders, data["product"])
    seasonality = monthly_seasonality(orders)
    deployment = build_deployment_plan(customer, orders)

    baseline_policy = inventory_policy(
        orders=orders,
        product_info=data["product"],
        assign_col="Baseline Site",
        holding_rate_map=holding_rate_map,
        scenario_name="FY2025 Baseline",
        service_target=0.95,
        lead_time_days=14,
        review_days=14,
    )

    fy2026_a = inventory_policy(
        orders=orders,
        product_info=data["product"],
        assign_col="A_site",
        holding_rate_map=holding_rate_map,
        scenario_name="FY2026 A-class",
        service_target=0.98,
        lead_time_days=5,
        review_days=5,
        class_filter="A",
    )

    fy2026_bc = inventory_policy(
        orders=orders,
        product_info=data["product"],
        assign_col="BC_site",
        holding_rate_map=holding_rate_map,
        scenario_name="FY2026 B/C-class",
        service_target=0.95,
        lead_time_days=14,
        review_days=14,
        class_filter="BC",
    )

    future_policy = pd.concat([fy2026_a, fy2026_bc], ignore_index=True)

    baseline_summary = scenario_summary(baseline_policy, "FY2025 Baseline")
    future_summary = scenario_summary(future_policy, "FY2026 Redesigned")
    scenario_compare = pd.concat([baseline_summary, future_summary], ignore_index=True)
    scenario_compare["inventory_value_change_rmb"] = scenario_compare["inventory_value_rmb"].diff()
    scenario_compare["holding_cost_change_rmb"] = scenario_compare["holding_cost_rmb"].diff()

    save_outputs(demand, seasonality, deployment, baseline_policy, future_policy, scenario_compare)

    print("分析完成，输出目录：", OUTPUT_DIR)
    print(scenario_compare.to_string(index=False))


if __name__ == "__main__":
    main()

"""
IoT-driven E-commerce Platform with Revenue Projection
- Simulate IoT devices
- View inventory
- Forecast demand
- Generate restock recommendations
- Calculate projected revenue
"""

import os
import io
import math
import random
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import gradio as gr

# -------------------------
# Initial Inventory & Pricing
# -------------------------
INITIAL_INVENTORY = [
    {"sku": "SKU001", "name": "Wireless Earbuds", "stock": 120, "reorder_point": 40, "lead_time_days": 7},
    {"sku": "SKU002", "name": "Smart Home Hub", "stock": 45, "reorder_point": 20, "lead_time_days": 10},
    {"sku": "SKU003", "name": "Phone Case (Universal)", "stock": 300, "reorder_point": 80, "lead_time_days": 5},
    {"sku": "SKU004", "name": "Portable Charger", "stock": 75, "reorder_point": 30, "lead_time_days": 6},
    {"sku": "SKU005", "name": "4K Action Camera", "stock": 18, "reorder_point": 15, "lead_time_days": 12},
]

UNIT_PRICES = {
    "SKU001": 79.99,
    "SKU002": 129.99,
    "SKU003": 19.99,
    "SKU004": 49.99,
    "SKU005": 249.99,
}

def make_inventory_df():
    return pd.DataFrame(INITIAL_INVENTORY)

def generate_sales_history(df, days=30):
    """Generate synthetic daily sales history"""
    random.seed(42)
    history = []
    for i in range(days):
        day = pd.Timestamp.now().normalize() - pd.Timedelta(days=(days - i))
        for _, row in df.iterrows():
            base = max(1, int(row["stock"] * 0.02))
            noise = random.randint(0, base + 3)
            seasonal = int(3 * math.sin(i / 3.0) + 3)
            sales = max(0, base + noise + seasonal)
            history.append({"date": day, "sku": row["sku"], "sales": sales})
    return pd.DataFrame(history)

# -------------------------
# IoT Simulation Functions
# -------------------------
def simulate_smart_shelf(inventory_df, sku, decrement=1):
    df = inventory_df.copy()
    if sku not in df["sku"].values:
        return df, f"SKU {sku} not found."
    df.loc[df["sku"] == sku, "stock"] = (df.loc[df["sku"] == sku, "stock"] - decrement).clip(lower=0)
    return df, f"Smart shelf: {decrement} units removed from {sku}."

def simulate_customer_counter(count):
    return f"Customer counter detected {int(count)} visitors recently."

def simulate_shipment(shipment_id, temperature_c, status):
    ts = pd.Timestamp.now()
    return {"shipment_id": shipment_id, "timestamp": ts, "temperature_c": temperature_c, "status": status}

# -------------------------
# Forecasting & Restock Logic
# -------------------------
def forecast_demand(sales_history, sku):
    sku_data = sales_history[sales_history["sku"] == sku].sort_values("date")
    if len(sku_data) < 7:
        return 0.0
    X = np.arange(len(sku_data)).reshape(-1,1)
    y = sku_data["sales"].values
    model = LinearRegression().fit(X, y)
    next_day = np.array([[len(sku_data)]])
    pred = float(max(0, model.predict(next_day)[0]))
    return round(pred, 2)

def recommend_restock(inventory_df, forecasts):
    recs = []
    for _, row in inventory_df.iterrows():
        sku = row["sku"]
        forecast = forecasts.get(sku, 0)
        if row["stock"] <= row["reorder_point"]:
            lead = int(row["lead_time_days"])
            expected = forecast * lead
            safety = max(5, expected * 0.2)
            order_qty = int(math.ceil(expected + safety - row["stock"]))
            recs.append({
                "sku": sku,
                "name": row["name"],
                "current_stock": row["stock"],
                "forecast_daily_sales": forecast,
                "lead_time_days": lead,
                "recommended_order_qty": order_qty
            })
    return pd.DataFrame(recs)

# -------------------------
# Revenue Projection
# -------------------------
def calculate_revenue_projection(state, period_days=30):
    inv, sales, _ = state
    forecasts = {sku: forecast_demand(sales, sku) for sku in inv["sku"]}
    revenue_list = []
    total_revenue = 0.0
    for sku, forecast in forecasts.items():
        price = UNIT_PRICES.get(sku,0)
        projected_units = forecast * period_days
        revenue = projected_units * price
        revenue_list.append({
            "sku": sku,
            "forecast_daily_sales": forecast,
            "unit_price": price,
            f"projected_{period_days}_day_units": round(projected_units,2),
            f"projected_{period_days}_day_revenue": round(revenue,2)
        })
        total_revenue += revenue
    df = pd.DataFrame(revenue_list)
    return df, round(total_revenue,2)

# -------------------------
# State & Handlers
# -------------------------
def init_state():
    inventory = make_inventory_df()
    sales = generate_sales_history(inventory)
    shipments = pd.DataFrame(columns=["shipment_id","timestamp","temperature_c","status"])
    return inventory, sales, shipments

def update_shelf(state, sku, decrement):
    inv, sales, ship = state
    inv, msg = simulate_smart_shelf(inv, sku, decrement)
    today = pd.Timestamp.now().normalize()
    sales.loc[len(sales)] = {"date": today, "sku": sku, "sales": decrement}
    return (inv, sales, ship), msg, inv

def update_customer(state, count):
    inv, sales, ship = state
    msg = simulate_customer_counter(count)
    sku = random.choice(inv["sku"].tolist())
    bump = int(count * 0.02)
    if bump > 0:
        today = pd.Timestamp.now().normalize()
        sales.loc[len(sales)] = {"date": today, "sku": sku, "sales": bump}
        msg += f" → {bump} additional sales for {sku}"
    return (inv, sales, ship), msg, inv

def update_shipment(state, shipment_id, temp, status):
    inv, sales, ship = state
    rec = simulate_shipment(shipment_id, temp, status)
    ship = pd.concat([ship, pd.DataFrame([rec])], ignore_index=True)
    msg = f"Shipment {shipment_id} recorded."
    return (inv, sales, ship), msg, ship

def run_forecast(state):
    inv, sales, ship = state
    forecasts = {sku: forecast_demand(sales, sku) for sku in inv["sku"]}
    recs = recommend_restock(inv, forecasts)
    fig, ax = plt.subplots(figsize=(7,3))
    x = np.arange(len(inv))
    ax.bar(x-0.2, inv["stock"], width=0.4, label="Stock")
    ax.bar(x+0.2, inv["reorder_point"], width=0.4, label="Reorder Point")
    ax.set_xticks(x)
    ax.set_xticklabels(inv["sku"], rotation=45)
    ax.set_ylabel("Units")
    ax.set_title("Inventory vs Reorder Point")
    ax.legend()
    plt.tight_layout()
    path = "reorder_list.csv"
    if not recs.empty:
        recs.to_csv(path, index=False)
    return state, "Forecast complete ✅", inv, recs, fig, (path if os.path.exists(path) else None)

def run_forecast_with_revenue(state):
    state, msg, inv, recs, fig, file_out = run_forecast(state)
    revenue_df, total_rev = calculate_revenue_projection(state)
    msg += f" | Projected Revenue (30 days): ${total_rev:,.2f}"
    return state, msg, inv, recs, revenue_df, fig, file_out

# -------------------------
# Build Gradio UI
# -------------------------
with gr.Blocks(title="IoT E-Commerce Platform") as demo:
    gr.Markdown("# 🏪 IoT E-Commerce Dashboard with Revenue Projection")

    state = gr.State(init_state())

    with gr.Row():
        with gr.Column(scale=2):
            gr.Markdown("### Simulate IoT Devices")
            sku_input = gr.Dropdown([i["sku"] for i in INITIAL_INVENTORY], label="Select SKU")
            dec_input = gr.Slider(1,10,1,value=1,label="Units Sold (Smart Shelf)")
            shelf_btn = gr.Button("Simulate Smart Shelf")
            cust_input = gr.Number(value=20, label="Recent Visitors")
            cust_btn = gr.Button("Simulate Customer Counter")
            ship_id = gr.Textbox(label="Shipment ID", value="SHIP-001")
            ship_temp = gr.Number(label="Temperature (°C)", value=5)
            ship_status = gr.Dropdown(["in_transit","delayed","delivered","alert"], label="Status", value="in_transit")
            ship_btn = gr.Button("Record Shipment Data")
            gr.Markdown("---")
            forecast_btn = gr.Button("Run Forecast & Revenue Projection")

        with gr.Column(scale=3):
            msg_box = gr.Textbox(label="Status / Messages")
            inv_table = gr.Dataframe(label="Current Inventory")
            ship_table = gr.Dataframe(label="Shipment Telemetry")
            recs_table = gr.Dataframe(label="Restock Recommendations")
            revenue_table = gr.Dataframe(label="Revenue Projection")
            plot = gr.Plot()
            file_out = gr.File(label="Download Reorder List (CSV)")

    # Event bindings
    shelf_btn.click(update_shelf, inputs=[state, sku_input, dec_input], outputs=[state, msg_box, inv_table])
    cust_btn.click(update_customer, inputs=[state, cust_input], outputs=[state, msg_box, inv_table])
    ship_btn.click(update_shipment, inputs=[state, ship_id, ship_temp, ship_status], outputs=[state, msg_box, ship_table])
    forecast_btn.click(run_forecast_with_revenue,
                       inputs=[state],
                       outputs=[state, msg_box, inv_table, recs_table, revenue_table, plot, file_out])

demo.launch()


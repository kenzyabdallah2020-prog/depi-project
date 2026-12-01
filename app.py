"""
Food Waste Prediction – Interactive Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Food Waste Predictor",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for colorful look
st.markdown("""
<style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FF6B6B, #FFA500, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1.05rem;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load artifacts
# -------------------------------------------------
BASE = Path(__file__).parent

@st.cache_resource
def load_artifacts():
    best_pipe = joblib.load(BASE / "best_model_pipeline.joblib")
    top3 = joblib.load(BASE / "top3_models.joblib")
    meta = json.load(open(BASE / "metadata.json"))
    fi = pd.read_csv(BASE / "feature_importance.csv")
    comparison = pd.read_csv(BASE / "model_comparison.csv")
    df = pd.read_csv(BASE / "cleaned_food_waste.csv")
    return best_pipe, top3, meta, fi, comparison, df

best_pipe, top3_models, meta, fi, comparison, df = load_artifacts()

# -------------------------------------------------
# Header
# -------------------------------------------------
st.markdown('<p class="main-header">🍽️ Food Waste Prediction System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict wastage amount from event & food characteristics · Powered by Gradient Boosting (R² ≈ 0.93)</p>', unsafe_allow_html=True)

# -------------------------------------------------
# Sidebar – Input form
# -------------------------------------------------
st.sidebar.header("🔮 Prediction Inputs")
st.sidebar.markdown("Adjust the parameters below and click **Predict**")

with st.sidebar.form("predict_form"):
    food_type = st.selectbox("Type of Food", sorted(df["food_type"].unique()))
    event_type = st.selectbox("Event Type", sorted(df["event_type"].unique()))
    num_guests = st.slider("Number of Guests", 200, 500, 320, 5)
    qty_food = st.slider("Quantity of Food", 280, 500, 400, 5)
    storage = st.selectbox("Storage Conditions", sorted(df["storage"].unique()))
    purchase_history = st.selectbox("Purchase History", sorted(df["purchase_history"].unique()))
    seasonality = st.selectbox("Seasonality", sorted(df["seasonality"].unique()))
    prep_method = st.selectbox("Preparation Method", sorted(df["prep_method"].unique()))
    location = st.selectbox("Geographical Location", sorted(df["location"].unique()))
    pricing = st.selectbox("Pricing", ["Low", "Moderate", "High"])

    submitted = st.form_submit_button("🚀 Predict Wastage", use_container_width=True)

# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Prediction", "📊 EDA Dashboard", "🏆 Model Comparison",
    "🔍 Feature Importance", "📈 Deep Dive Charts"
])

# =================================================
# TAB 1 – Prediction
# =================================================
with tab1:
    if submitted:
        input_df = pd.DataFrame([{
            "food_type": food_type,
            "num_guests": num_guests,
            "event_type": event_type,
            "qty_food": qty_food,
            "storage": storage,
            "purchase_history": purchase_history,
            "seasonality": seasonality,
            "prep_method": prep_method,
            "location": location,
            "pricing": pricing,
            "guests_per_qty": num_guests / qty_food
        }])

        pred = best_pipe.predict(input_df)[0]
        pred = max(0, round(pred, 1))

        # Also get top-3 predictions
        preds_top3 = {name: max(0, round(pipe.predict(input_df)[0], 1))
                      for name, pipe in top3_models.items()}

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted Wastage (kg)", f"{pred}", delta=None)
        with col2:
            waste_pct = (pred / qty_food) * 100
            st.metric("Waste Ratio", f"{waste_pct:.1f}%")
        with col3:
            st.metric("Best Model", meta["best_model"])

        st.success(f"**Predicted Food Wastage ≈ {pred} kg** for the given event setup.")

        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=pred,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Predicted Wastage (kg)", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 70]},
                "bar": {"color": "#FF6B6B"},
                "steps": [
                    {"range": [0, 20], "color": "#90EE90"},
                    {"range": [20, 35], "color": "#FFD700"},
                    {"range": [35, 70], "color": "#FF6B6B"}
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": pred
                }
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.subheader("Top-3 Models Agreement")
        pred_df = pd.DataFrame({
            "Model": list(preds_top3.keys()),
            "Predicted Wastage (kg)": list(preds_top3.values())
        })
        fig_bar = px.bar(
            pred_df, x="Model", y="Predicted Wastage (kg)",
            color="Predicted Wastage (kg)",
            color_continuous_scale="RdYlGn_r",
            text="Predicted Wastage (kg)"
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

        # Recommendation
        st.info("""
        **Quick Tips to Reduce Waste**
        - High pricing is the strongest driver of wastage → review portion sizes & ordering.
        - Sit-down dinners tend to produce more waste than finger food / buffet in this data.
        - Match quantity of food more tightly to expected number of guests.
        """)
    else:
        st.info("👈 Fill the form in the sidebar and click **Predict Wastage** to see results.")
        st.image("https://images.unsplash.com/photo-1542838132-92c53300491e?w=900", caption="Reduce food waste, save resources")

# =================================================
# TAB 2 – EDA Dashboard
# =================================================
with tab2:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records (cleaned)", f"{len(df):,}")
    c2.metric("Avg Wastage", f"{df['wastage'].mean():.1f} kg")
    c3.metric("Max Wastage", f"{df['wastage'].max()} kg")
    c4.metric("Features", "10 + engineered")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        fig1 = px.histogram(
            df, x="wastage", nbins=30,
            title="Distribution of Wastage Food Amount",
            color_discrete_sequence=["#FF6B6B"]
        )
        fig1.update_layout(bargap=0.05)
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.box(
            df, x="pricing", y="wastage",
            color="pricing",
            title="Wastage by Pricing Level",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        fig3 = px.scatter(
            df, x="num_guests", y="wastage",
            color="pricing", size="qty_food",
            hover_data=["food_type", "event_type"],
            title="Guests vs Wastage (size = Quantity of Food)",
            color_discrete_sequence=px.colors.qualitative.Set1
        )
        st.plotly_chart(fig3, use_container_width=True)

        avg_by_food = df.groupby("food_type")["wastage"].mean().reset_index()
        fig4 = px.bar(
            avg_by_food, x="food_type", y="wastage",
            color="wastage", color_continuous_scale="Turbo",
            title="Average Wastage by Food Type",
            text_auto=".1f"
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Correlation heatmap for numeric
    st.subheader("Numeric Correlations")
    num_df = df[["num_guests", "qty_food", "guests_per_qty", "wastage"]]
    corr = num_df.corr()
    fig_corr = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Correlation Matrix"
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# =================================================
# TAB 3 – Model Comparison
# =================================================
with tab3:
    st.subheader("Multi-Model Performance Comparison")
    st.dataframe(
        comparison.style.background_gradient(subset=["R2"], cmap="Greens")
                        .background_gradient(subset=["MAE", "RMSE"], cmap="Reds_r")
                        .format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.4f}"}),
        use_container_width=True
    )

    fig_r2 = px.bar(
        comparison, x="Model", y="R2",
        color="R2", color_continuous_scale="Viridis",
        title="Test R² Score by Model (higher is better)",
        text="R2"
    )
    fig_r2.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig_r2.update_layout(yaxis_range=[0.6, 1.0], height=420)
    st.plotly_chart(fig_r2, use_container_width=True)

    fig_mae = px.bar(
        comparison, x="Model", y="MAE",
        color="MAE", color_continuous_scale="OrRd",
        title="Mean Absolute Error (lower is better)",
        text="MAE"
    )
    fig_mae.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(fig_mae, use_container_width=True)

    st.success(f"**Winner: {meta['best_model']}**  |  R² = {meta['metrics']['R2']}  |  MAE = {meta['metrics']['MAE']} kg")

# =================================================
# TAB 4 – Feature Importance
# =================================================
with tab4:
    st.subheader("What drives food wastage most?")
    top_fi = fi.head(15)
    fig_fi = px.bar(
        top_fi, x="importance", y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Plasma",
        title="Top Feature Importances (Gradient Boosting)"
    )
    fig_fi.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("""
    **Key Insights**
    - **Pricing = High** is by far the strongest predictor of wastage.
    - Number of guests, quantity of food, and the guests-to-quantity ratio are the next most important.
    - Preparation method (especially Sit-down Dinner) also contributes.
    - Food type and location have smaller but non-zero effects.
    """)

# =================================================
# TAB 5 – Deep Dive Charts
# =================================================
with tab5:
    st.subheader("Interactive Deep-Dive Visualizations")

    col1, col2 = st.columns(2)
    with col1:
        group_col = st.selectbox("Group by", ["event_type", "food_type", "location", "prep_method", "seasonality"])
    with col2:
        chart_type = st.radio("Chart type", ["Box", "Violin", "Bar (mean)"], horizontal=True)

    if chart_type == "Box":
        fig = px.box(df, x=group_col, y="wastage", color=group_col,
                     title=f"Wastage distribution by {group_col}",
                     color_discrete_sequence=px.colors.qualitative.Vivid)
    elif chart_type == "Violin":
        fig = px.violin(df, x=group_col, y="wastage", color=group_col,
                        box=True, title=f"Wastage distribution by {group_col}",
                        color_discrete_sequence=px.colors.qualitative.Bold)
    else:
        avg = df.groupby(group_col)["wastage"].mean().reset_index()
        fig = px.bar(avg, x=group_col, y="wastage", color="wastage",
                     color_continuous_scale="Turbo", text_auto=".1f",
                     title=f"Average Wastage by {group_col}")
    st.plotly_chart(fig, use_container_width=True)

    # 3D-ish scatter
    st.subheader("Guests × Quantity × Wastage")
    fig3d = px.scatter(
        df.sample(min(800, len(df)), random_state=42),
        x="num_guests", y="qty_food",
        color="wastage", size="wastage",
        hover_data=["food_type", "event_type", "pricing"],
        color_continuous_scale="Turbo",
        title="Interactive: Number of Guests vs Quantity of Food (color & size = Wastage)"
    )
    st.plotly_chart(fig3d, use_container_width=True)

    # Pricing + Event interaction
    st.subheader("Pricing × Event Type Interaction")
    pivot = df.groupby(["pricing", "event_type"])["wastage"].mean().reset_index()
    fig_heat = px.density_heatmap(
        df, x="event_type", y="pricing", z="wastage",
        histfunc="avg", color_continuous_scale="YlOrRd",
        title="Average Wastage Heatmap (Event Type × Pricing)"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("---")
st.markdown(
    f"<div style='text-align:center;color:#888;'>Food Waste Prediction Project · Best model: <b>{meta['best_model']}</b> "
    f"(R²={meta['metrics']['R2']}) · Data: {len(df)} cleaned records</div>",
    unsafe_allow_html=True
)

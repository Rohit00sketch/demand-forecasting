import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objs as go

# Page Config
st.set_page_config(page_title="Supply Chain AI", layout="wide")

st.title("📦 Supply Chain Demand Forecasting")
st.markdown("Select a store and item to generate a 30-day AI forecast.")

# 1. Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('sales_data.csv')
    df['ds'] = pd.to_datetime(df['ds'])
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Data not found! Please run src/generate_sales.py first.")
    st.stop()

# 2. Sidebar Filters
st.sidebar.header("Configuration")
selected_store = st.sidebar.selectbox("Select Store", df['store_id'].unique())
selected_item = st.sidebar.selectbox("Select Item", df['item_id'].unique())
days_to_forecast = st.sidebar.slider("Days to Forecast", 7, 90, 30)

# 3. Filter Data
filtered_df = df[(df['store_id'] == selected_store) & (df['item_id'] == selected_item)]

# 4. Train Model
if st.sidebar.button("Generate Forecast"):
    with st.spinner(f"Training Prophet Model for {selected_item}..."):
        # Prophet requires columns 'ds' (date) and 'y' (value)
        m = Prophet(daily_seasonality=True)
        m.fit(filtered_df)
        
        # Make Future Dataframe
        future = m.make_future_dataframe(periods=days_to_forecast)
        forecast = m.predict(future)
        
        # 5. Visualizations
        st.success("Forecast Generated Successfully!")
        
        # Metric Cards
        col1, col2 = st.columns(2)
        current_avg = filtered_df['y'].tail(30).mean()
        predicted_avg = forecast['yhat'].tail(days_to_forecast).mean()
        
        col1.metric("Last 30 Days Avg Sales", f"{int(current_avg)} units")
        col2.metric("Next 30 Days Predicted Avg", f"{int(predicted_avg)} units", 
                    delta=f"{int(predicted_avg - current_avg)}")
        
        # Main Chart
        st.subheader("Sales Forecast")
        fig = plot_plotly(m, forecast)
        fig.update_layout(height=500)
        st.plotly_chart(fig, width="stretch")
        
        # Show raw data
        with st.expander("See Forecast Data"):
            st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(days_to_forecast))

else:
    st.info("👈 Click 'Generate Forecast' in the sidebar to start.")
    
    # Show historical data preview
    st.subheader(f"Historical Sales: {selected_store} - {selected_item}")
    st.line_chart(filtered_df.set_index('ds')['y'])
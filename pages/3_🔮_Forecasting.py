import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Demand Forecasting", page_icon="🔮", layout="wide")

def generate_historical_data(df, days=90):
    """Generate historical consumption data for forecasting"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    historical_data = []
    for _, item in df.iterrows():
        for i, date in enumerate(dates):
            # Create realistic consumption pattern with trends and seasonality
            base_consumption = item['Daily_Consumption']
            
            # Add seasonal effect (higher consumption in certain periods)
            seasonal_effect = 1 + 0.2 * np.sin(2 * np.pi * i / 30)  # Monthly cycle
            
            # Add weekly effect (higher on weekends)
            weekly_effect = 1.2 if date.weekday() >= 5 else 1.0
            
            # Add trend (slight increase over time)
            trend_effect = 1 + (i / len(dates)) * 0.1
            
            # Add random noise
            noise = np.random.normal(1, 0.15)
            
            consumption = base_consumption * seasonal_effect * weekly_effect * trend_effect * noise
            consumption = max(0, consumption)  # Ensure non-negative
            
            historical_data.append({
                'Date': date,
                'Item_Name': item['Item_Name'],
                'Category': item['Category'],
                'Outlet': item['Outlet'],
                'Consumption': consumption,
                'Day_of_Week': date.weekday(),
                'Day_of_Month': date.day,
                'Month': date.month
            })
    
    return pd.DataFrame(historical_data)

def create_features(df):
    """Create features for forecasting model"""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Day_Number'] = (df['Date'] - df['Date'].min()).dt.days
    df['Day_of_Week'] = df['Date'].dt.dayofweek
    df['Day_of_Month'] = df['Date'].dt.day
    df['Month'] = df['Date'].dt.month
    df['Is_Weekend'] = (df['Day_of_Week'] >= 5).astype(int)
    
    return df

def forecast_demand(historical_df, item_name, forecast_days=30):
    """Forecast demand using multiple models"""
    item_data = historical_df[historical_df['Item_Name'] == item_name].copy()
    item_data = create_features(item_data)
    
    # Prepare features
    features = ['Day_Number', 'Day_of_Week', 'Day_of_Month', 'Month', 'Is_Weekend']
    X = item_data[features]
    y = item_data['Consumption']
    
    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X, y)
    
    # Polynomial Regression
    poly_features = PolynomialFeatures(degree=2, include_bias=False)
    X_poly = poly_features.fit_transform(X)
    poly_model = LinearRegression()
    poly_model.fit(X_poly, y)
    
    # Generate future dates
    last_date = item_data['Date'].max()
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='D')
    
    # Create future features
    future_df = pd.DataFrame({'Date': future_dates})
    future_df = create_features(future_df)
    future_df['Day_Number'] = (future_df['Date'] - item_data['Date'].min()).dt.days
    
    X_future = future_df[features]
    X_future_poly = poly_features.transform(X_future)
    
    # Make predictions
    lr_pred = lr_model.predict(X_future)
    poly_pred = poly_model.predict(X_future_poly)
    
    # Ensemble prediction (average of models)
    ensemble_pred = (lr_pred + poly_pred) / 2
    
    # Create forecast dataframe
    forecast_df = pd.DataFrame({
        'Date': future_dates,
        'Linear_Forecast': np.maximum(lr_pred, 0),
        'Polynomial_Forecast': np.maximum(poly_pred, 0),
        'Ensemble_Forecast': np.maximum(ensemble_pred, 0)
    })
    
    # Calculate model accuracy on historical data
    lr_pred_hist = lr_model.predict(X)
    poly_pred_hist = poly_model.predict(X_poly)
    ensemble_pred_hist = (lr_pred_hist + poly_pred_hist) / 2
    
    accuracy_metrics = {
        'Linear_MAE': mean_absolute_error(y, lr_pred_hist),
        'Polynomial_MAE': mean_absolute_error(y, poly_pred_hist),
        'Ensemble_MAE': mean_absolute_error(y, ensemble_pred_hist),
        'Linear_RMSE': np.sqrt(mean_squared_error(y, lr_pred_hist)),
        'Polynomial_RMSE': np.sqrt(mean_squared_error(y, poly_pred_hist)),
        'Ensemble_RMSE': np.sqrt(mean_squared_error(y, ensemble_pred_hist))
    }
    
    return forecast_df, accuracy_metrics, item_data

def main():
    st.title("🔮 Demand Forecasting & Trend Analysis")
    if "inventory_data" not in st.session_state:
        st.session_state.inventory_data = pd.DataFrame()

    if st.session_state.inventory_data.empty:
        st.warning("⚠️ No inventory data available. Please upload data from the main page.")
        return
    
    df = st.session_state.inventory_data
    
    # Generate historical data
    with st.spinner("Generating historical consumption data..."):
        historical_df = generate_historical_data(df, days=90)
    
    # Sidebar controls
    st.sidebar.header("🔮 Forecasting Controls")
    
    # Item selection
    selected_item = st.sidebar.selectbox(
        "Select Item for Detailed Forecast:",
        options=df['Item_Name'].unique()
    )
    
    # Forecast period
    forecast_days = st.sidebar.slider(
        "Forecast Period (days):",
        min_value=7,
        max_value=90,
        value=30,
        step=7
    )
    
    # Category filter for overview
    selected_categories = st.sidebar.multiselect(
        "Categories for Overview:",
        options=st.session_state.categories,
        default=st.session_state.categories[:3]  # Limit default selection
    )
    
    # Outlet filter
    selected_outlets = st.sidebar.multiselect(
        "Outlets for Overview:",
        options=st.session_state.outlets,
        default=st.session_state.outlets[:3]  # Limit default selection
    )
    
    # Individual item forecast
    st.subheader(f"📊 Detailed Forecast: {selected_item}")
    
    forecast_df, accuracy_metrics, item_historical = forecast_demand(
        historical_df, selected_item, forecast_days
    )
    
    # Display accuracy metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Linear Model MAE", f"{accuracy_metrics['Linear_MAE']:.2f}")
    with col2:
        st.metric("Polynomial Model MAE", f"{accuracy_metrics['Polynomial_MAE']:.2f}")
    with col3:
        st.metric("Ensemble Model MAE", f"{accuracy_metrics['Ensemble_MAE']:.2f}")
    with col4:
        best_model = min(accuracy_metrics, key=lambda x: accuracy_metrics[x] if 'MAE' in x else float('inf'))
        st.metric("Best Model", best_model.replace('_MAE', ''))
    
    # Plot historical data and forecast
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=item_historical['Date'],
        y=item_historical['Consumption'],
        mode='lines+markers',
        name='Historical Consumption',
        line=dict(color='blue')
    ))
    
    # Forecast lines
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Linear_Forecast'],
        mode='lines',
        name='Linear Forecast',
        line=dict(color='red', dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Polynomial_Forecast'],
        mode='lines',
        name='Polynomial Forecast',
        line=dict(color='green', dash='dot')
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Ensemble_Forecast'],
        mode='lines',
        name='Ensemble Forecast',
        line=dict(color='purple', width=3)
    ))
    # print(type(your_value), your_value)

last_historical_date = item_historical["Date"].max()

# ✅ Ensure ki datetime me ho
if not isinstance(last_historical_date, pd.Timestamp):
    last_historical_date = pd.to_datetime(last_historical_date, errors="coerce")

# ✅ Agar conversion fail ho gaya
if pd.isna(last_historical_date):
    st.error("❌ Could not determine last historical date.")
else:
    # Plot banane ka example
    fig = px.line(item_historical, x="Date", y="Value", title="Forecast Chart")

    # ✅ Add vertical line (datetime object directly use karna hai)
    fig.add_vline(
        x=last_historical_date,   # direct Timestamp dena hai
        line_dash="solid",
        line_color="gray",
        annotation_text="Forecast Start"
    )

    st.plotly_chart(fig, use_container_width=True)

    
    fig.update_layout(
        title=f"Demand Forecast for {selected_item}",
        xaxis_title="Date",
        yaxis_title="Consumption",
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, width='stretch')
    
    # Forecast summary statistics
    st.subheader("📈 Forecast Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Forecast statistics
        forecast_stats = pd.DataFrame({
            'Metric': ['Average Daily Consumption', 'Total Forecast Period', 'Peak Consumption', 'Minimum Consumption'],
            'Historical': [
                item_historical['Consumption'].mean(),
                item_historical['Consumption'].sum(),
                item_historical['Consumption'].max(),
                item_historical['Consumption'].min()
            ],
            'Forecast (Ensemble)': [
                forecast_df['Ensemble_Forecast'].mean(),
                forecast_df['Ensemble_Forecast'].sum(),
                forecast_df['Ensemble_Forecast'].max(),
                forecast_df['Ensemble_Forecast'].min()
            ]
        })
        
        forecast_stats['Historical'] = forecast_stats['Historical'].round(2)
        forecast_stats['Forecast (Ensemble)'] = forecast_stats['Forecast (Ensemble)'].round(2)
        
        st.dataframe(forecast_stats, width='stretch')
    
    with col2:
        # Model comparison
        model_comparison = pd.DataFrame({
            'Model': ['Linear', 'Polynomial', 'Ensemble'],
            'MAE': [
                accuracy_metrics['Linear_MAE'],
                accuracy_metrics['Polynomial_MAE'],
                accuracy_metrics['Ensemble_MAE']
            ],
            'RMSE': [
                accuracy_metrics['Linear_RMSE'],
                accuracy_metrics['Polynomial_RMSE'],
                accuracy_metrics['Ensemble_RMSE']
            ]
        })
        
        model_comparison['MAE'] = model_comparison['MAE'].round(3)
        model_comparison['RMSE'] = model_comparison['RMSE'].round(3)
        
        st.dataframe(model_comparison, width='stretch')
    
    # Category-wise forecast overview
    if selected_categories:
        st.subheader("📊 Category-wise Forecast Overview")
        
        category_forecasts = []
        for category in selected_categories:
            category_items = df[df['Category'] == category]['Item_Name'].unique()
            
            for item in category_items[:5]:  # Limit to top 5 items per category
                item_forecast, _, _ = forecast_demand(historical_df, item, 30)
                avg_forecast = item_forecast['Ensemble_Forecast'].mean()
                total_forecast = item_forecast['Ensemble_Forecast'].sum()
                
                category_forecasts.append({
                    'Category': category,
                    'Item': item,
                    'Avg_Daily_Forecast': avg_forecast,
                    'Total_Monthly_Forecast': total_forecast
                })
        
        category_forecast_df = pd.DataFrame(category_forecasts)
        
        if not category_forecast_df.empty:
            # Category summary
            category_summary = category_forecast_df.groupby('Category').agg({
                'Avg_Daily_Forecast': 'sum',
                'Total_Monthly_Forecast': 'sum'
            }).reset_index()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_cat_daily = px.bar(
                    category_summary,
                    x='Category',
                    y='Avg_Daily_Forecast',
                    title="Average Daily Consumption Forecast by Category"
                )
                st.plotly_chart(fig_cat_daily, width='stretch')
            
            with col2:
                fig_cat_monthly = px.bar(
                    category_summary,
                    x='Category',
                    y='Total_Monthly_Forecast',
                    title="Total Monthly Consumption Forecast by Category"
                )
                st.plotly_chart(fig_cat_monthly, width='stretch')
    
    # Outlet-wise forecast overview
    if selected_outlets:
        st.subheader("🏢 Outlet-wise Forecast Overview")
        
        outlet_forecasts = []
        for outlet in selected_outlets:
            outlet_items = df[df['Outlet'] == outlet]['Item_Name'].unique()
            
            for item in outlet_items[:5]:  # Limit to top 5 items per outlet
                item_forecast, _, _ = forecast_demand(historical_df, item, 30)
                avg_forecast = item_forecast['Ensemble_Forecast'].mean()
                total_forecast = item_forecast['Ensemble_Forecast'].sum()
                
                outlet_forecasts.append({
                    'Outlet': outlet,
                    'Item': item,
                    'Avg_Daily_Forecast': avg_forecast,
                    'Total_Monthly_Forecast': total_forecast
                })
        
        outlet_forecast_df = pd.DataFrame(outlet_forecasts)
        
        if not outlet_forecast_df.empty:
            # Outlet summary
            outlet_summary = outlet_forecast_df.groupby('Outlet').agg({
                'Avg_Daily_Forecast': 'sum',
                'Total_Monthly_Forecast': 'sum'
            }).reset_index()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_outlet_daily = px.bar(
                    outlet_summary,
                    x='Outlet',
                    y='Avg_Daily_Forecast',
                    title="Average Daily Consumption Forecast by Outlet"
                )
                fig_outlet_daily.update_xaxes(tickangle=45)
                st.plotly_chart(fig_outlet_daily, width='stretch')
            
            with col2:
                fig_outlet_monthly = px.bar(
                    outlet_summary,
                    x='Outlet',
                    y='Total_Monthly_Forecast',
                    title="Total Monthly Consumption Forecast by Outlet"
                )
                fig_outlet_monthly.update_xaxes(tickangle=45)
                st.plotly_chart(fig_outlet_monthly, width='stretch')
    
    # Recommendations based on forecast
    st.subheader("💡 Recommendations")
    
    # Calculate recommended reorder quantities
    selected_item_data = df[df['Item_Name'] == selected_item].iloc[0]
    forecast_total = forecast_df['Ensemble_Forecast'].sum()
    current_stock = selected_item_data['Current_Stock']
    
    recommended_order = max(0, forecast_total - current_stock)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"""
        **Stock Recommendation for {selected_item}:**
        - Current Stock: {current_stock:.1f}
        - Forecast Demand: {forecast_total:.1f}
        - Recommended Order: {recommended_order:.1f}
        """)
    
    with col2:
        # Identify items with high demand growth
        high_growth_items = []
        for item in df['Item_Name'].unique()[:10]:  # Check top 10 items
            try:
                item_hist = historical_df[historical_df['Item_Name'] == item]
                if len(item_hist) > 30:
                    early_avg = item_hist.head(30)['Consumption'].mean()
                    late_avg = item_hist.tail(30)['Consumption'].mean()
                    growth_rate = ((late_avg - early_avg) / early_avg) * 100
                    if growth_rate > 10:  # More than 10% growth
                        high_growth_items.append((item, growth_rate))
            except:
                continue
        
        if high_growth_items:
            st.success("**High Growth Items:**")
            for item, growth in sorted(high_growth_items, key=lambda x: x[1], reverse=True)[:3]:
                st.write(f"- {item}: +{growth:.1f}%")
        else:
            st.info("No significant growth trends detected")
    
    with col3:
        # Seasonal insights
        seasonal_data = historical_df[historical_df['Item_Name'] == selected_item]
        if not seasonal_data.empty:
            seasonal_data['Month'] = pd.to_datetime(seasonal_data['Date']).dt.month
            monthly_avg = seasonal_data.groupby('Month')['Consumption'].mean()
            peak_month = monthly_avg.idxmax()
            low_month = monthly_avg.idxmin()
            
            st.warning(f"""
            **Seasonal Patterns for {selected_item}:**
            - Peak Month: {peak_month}
            - Low Month: {low_month}
            - Variation: {((monthly_avg.max() - monthly_avg.min()) / monthly_avg.mean() * 100):.1f}%
            """)
    
    # Export forecast data
    st.subheader("📥 Export Forecast Data")
    
    if st.button("Export Forecast Data"):
        # Combine historical and forecast data
        export_data = pd.concat([
            item_historical[['Date', 'Consumption']].rename(columns={'Consumption': 'Historical'}),
            forecast_df[['Date', 'Ensemble_Forecast']].rename(columns={'Ensemble_Forecast': 'Forecast'})
        ], ignore_index=True)
        
        csv = export_data.to_csv(index=False)
        st.download_button(
            label="Download Forecast CSV",
            data=csv,
            file_name=f"demand_forecast_{selected_item}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()

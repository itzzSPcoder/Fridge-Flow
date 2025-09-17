import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="Analytics", page_icon="📈", layout="wide")

def generate_sales_trend_data(df):
    """Generate simulated sales trend data based on inventory"""
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
    
    sales_data = []
    for _, item in df.iterrows():
        for date in dates:
            # Simulate sales with some randomness and trends
            base_sales = item['Daily_Consumption']
            # Add weekend effect (higher sales on weekends)
            weekend_multiplier = 1.3 if date.weekday() >= 5 else 1.0
            # Add random variation
            daily_sales = base_sales * weekend_multiplier * np.random.uniform(0.7, 1.3)
            
            sales_data.append({
                'Date': date,
                'Item_Name': item['Item_Name'],
                'Category': item['Category'],
                'Outlet': item['Outlet'],
                'Sales_Quantity': max(0, daily_sales),
                'Sales_Value': daily_sales * item['Unit_Cost'],
                'Type': item['Type']
            })
    
    return pd.DataFrame(sales_data)

def main():
    st.title("📈 Sales Analytics & Trends")
    
    if st.session_state.inventory_data.empty:
        st.warning("⚠️ No inventory data available. Please upload data from the main page.")
        return
    
    df = st.session_state.inventory_data
    
    # Generate sales data
    with st.spinner("Generating sales trend data..."):
        sales_df = generate_sales_trend_data(df)
    
    # Sidebar for analytics filters
    st.sidebar.header("📊 Analytics Filters")
    
    # Date range selector
    date_range = st.sidebar.date_input(
        "Select Date Range:",
        value=(datetime.now().date() - timedelta(days=30), datetime.now().date()),
        max_value=datetime.now().date()
    )
    
    # Outlet filter
    selected_outlets = st.sidebar.multiselect(
        "Select Outlets:",
        options=st.session_state.outlets,
        default=st.session_state.outlets
    )
    
    # Category filter
    selected_categories = st.sidebar.multiselect(
        "Select Categories:",
        options=st.session_state.categories,
        default=st.session_state.categories
    )
    
    # Filter sales data
    if len(date_range) == 2:
        sales_df = sales_df[
            (sales_df['Date'].dt.date >= date_range[0]) &
            (sales_df['Date'].dt.date <= date_range[1])
        ]
    
    if selected_outlets:
        sales_df = sales_df[sales_df['Outlet'].isin(selected_outlets)]
    
    if selected_categories:
        sales_df = sales_df[sales_df['Category'].isin(selected_categories)]
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales_qty = sales_df['Sales_Quantity'].sum()
        st.metric("Total Sales Quantity", f"{total_sales_qty:,.1f}")
    
    with col2:
        total_sales_value = sales_df['Sales_Value'].sum()
        st.metric("Total Sales Value", f"₹{total_sales_value:,.0f}")
    
    with col3:
        avg_daily_sales = sales_df.groupby('Date')['Sales_Value'].sum().mean()
        st.metric("Avg Daily Sales", f"₹{avg_daily_sales:,.0f}")
    
    with col4:
        top_category = sales_df.groupby('Category')['Sales_Value'].sum().idxmax()
        st.metric("Top Category", top_category)
    
    # Sales trend over time
    st.subheader("📈 Sales Trends Over Time")
    
    # Daily sales trend
    daily_sales = sales_df.groupby('Date').agg({
        'Sales_Quantity': 'sum',
        'Sales_Value': 'sum'
    }).reset_index()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_qty_trend = px.line(
            daily_sales,
            x='Date',
            y='Sales_Quantity',
            title="Daily Sales Quantity Trend",
            labels={'Sales_Quantity': 'Quantity Sold', 'Date': 'Date'}
        )
        fig_qty_trend.add_hline(
            y=daily_sales['Sales_Quantity'].mean(),
            line_dash="dash",
            annotation_text="Average"
        )
        st.plotly_chart(fig_qty_trend, use_container_width=True)
    
    with col2:
        fig_value_trend = px.line(
            daily_sales,
            x='Date',
            y='Sales_Value',
            title="Daily Sales Value Trend",
            labels={'Sales_Value': 'Sales Value (₹)', 'Date': 'Date'}
        )
        fig_value_trend.add_hline(
            y=daily_sales['Sales_Value'].mean(),
            line_dash="dash",
            annotation_text="Average"
        )
        st.plotly_chart(fig_value_trend, use_container_width=True)
    
    # Category-wise analysis
    st.subheader("📊 Category-wise Performance")
    
    category_sales = sales_df.groupby('Category').agg({
        'Sales_Quantity': 'sum',
        'Sales_Value': 'sum'
    }).reset_index()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_cat_qty = px.pie(
            category_sales,
            values='Sales_Quantity',
            names='Category',
            title="Sales Quantity by Category"
        )
        st.plotly_chart(fig_cat_qty, use_container_width=True)
    
    with col2:
        fig_cat_value = px.pie(
            category_sales,
            values='Sales_Value',
            names='Category',
            title="Sales Value by Category"
        )
        st.plotly_chart(fig_cat_value, use_container_width=True)
    
    # Packaged vs Raw Materials Analysis
    st.subheader("📦 Packaged vs Raw Materials Analysis")
    
    type_comparison = sales_df.groupby('Type').agg({
        'Sales_Quantity': 'sum',
        'Sales_Value': 'sum'
    }).reset_index()
    
    # Add cost analysis from inventory data
    inventory_type_analysis = df.groupby('Type').agg({
        'Unit_Cost': 'mean',
        'Current_Stock': 'sum',
        'Holding_Cost_Rate': 'mean'
    }).reset_index()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig_type_sales = px.bar(
            type_comparison,
            x='Type',
            y='Sales_Value',
            title="Sales Value: Packaged vs Raw",
            color='Type',
            labels={'Sales_Value': 'Sales Value (₹)'}
        )
        st.plotly_chart(fig_type_sales, use_container_width=True)
    
    with col2:
        fig_type_cost = px.bar(
            inventory_type_analysis,
            x='Type',
            y='Unit_Cost',
            title="Average Unit Cost: Packaged vs Raw",
            color='Type',
            labels={'Unit_Cost': 'Average Unit Cost (₹)'}
        )
        st.plotly_chart(fig_type_cost, use_container_width=True)
    
    with col3:
        fig_type_holding = px.bar(
            inventory_type_analysis,
            x='Type',
            y='Holding_Cost_Rate',
            title="Average Holding Cost Rate",
            color='Type',
            labels={'Holding_Cost_Rate': 'Holding Cost Rate'}
        )
        st.plotly_chart(fig_type_holding, use_container_width=True)
    
    # Cost-benefit analysis
    st.subheader("💰 Cost-Benefit Analysis")
    
    # Calculate profitability metrics
    type_analysis = type_comparison.merge(inventory_type_analysis, on='Type')
    type_analysis['Inventory_Value'] = type_analysis['Current_Stock'] * type_analysis['Unit_Cost']
    type_analysis['ROI'] = (type_analysis['Sales_Value'] / type_analysis['Inventory_Value'] * 100).round(2)
    type_analysis['Holding_Cost'] = (type_analysis['Inventory_Value'] * type_analysis['Holding_Cost_Rate']).round(2)
    
    # Display cost-benefit table
    cost_benefit_df = type_analysis[['Type', 'Sales_Value', 'Inventory_Value', 'Holding_Cost', 'ROI']]
    cost_benefit_df.columns = ['Type', 'Sales Value (₹)', 'Inventory Value (₹)', 'Holding Cost (₹)', 'ROI (%)']
    
    st.dataframe(cost_benefit_df, use_container_width=True)
    
    # Outlet performance comparison
    st.subheader("🏢 Outlet Performance Analysis")
    
    outlet_performance = sales_df.groupby('Outlet').agg({
        'Sales_Quantity': 'sum',
        'Sales_Value': 'sum'
    }).reset_index()
    
    outlet_performance = outlet_performance.sort_values('Sales_Value', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_outlet_perf = px.bar(
            outlet_performance,
            x='Outlet',
            y='Sales_Value',
            title="Sales Performance by Outlet",
            labels={'Sales_Value': 'Sales Value (₹)'}
        )
        fig_outlet_perf.update_xaxes(tickangle=45)
        st.plotly_chart(fig_outlet_perf, use_container_width=True)
    
    with col2:
        # Top performing items per outlet
        top_items_per_outlet = sales_df.groupby(['Outlet', 'Item_Name'])['Sales_Value'].sum().reset_index()
        top_items = top_items_per_outlet.loc[top_items_per_outlet.groupby('Outlet')['Sales_Value'].idxmax()]
        
        fig_top_items = px.bar(
            top_items,
            x='Outlet',
            y='Sales_Value',
            color='Item_Name',
            title="Top Performing Item per Outlet",
            labels={'Sales_Value': 'Sales Value (₹)'}
        )
        fig_top_items.update_xaxes(tickangle=45)
        st.plotly_chart(fig_top_items, use_container_width=True)
    
    # Time-based patterns
    st.subheader("🕐 Time-based Sales Patterns")
    
    # Add day of week analysis
    sales_df['Day_of_Week'] = sales_df['Date'].dt.day_name()
    sales_df['Week_Number'] = sales_df['Date'].dt.isocalendar().week
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Day of week pattern
        dow_sales = sales_df.groupby('Day_of_Week')['Sales_Value'].sum().reset_index()
        # Reorder days
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow_sales['Day_of_Week'] = pd.Categorical(dow_sales['Day_of_Week'], categories=day_order, ordered=True)
        dow_sales = dow_sales.sort_values('Day_of_Week')
        
        fig_dow = px.bar(
            dow_sales,
            x='Day_of_Week',
            y='Sales_Value',
            title="Sales Pattern by Day of Week",
            labels={'Sales_Value': 'Sales Value (₹)', 'Day_of_Week': 'Day of Week'}
        )
        st.plotly_chart(fig_dow, use_container_width=True)
    
    with col2:
        # Weekly sales pattern
        weekly_sales = sales_df.groupby('Week_Number')['Sales_Value'].sum().reset_index()
        
        fig_weekly = px.line(
            weekly_sales,
            x='Week_Number',
            y='Sales_Value',
            title="Weekly Sales Trend",
            labels={'Sales_Value': 'Sales Value (₹)', 'Week_Number': 'Week Number'}
        )
        st.plotly_chart(fig_weekly, use_container_width=True)
    
    # Export analytics data
    st.subheader("📥 Export Analytics Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Sales Data"):
            csv = sales_df.to_csv(index=False)
            st.download_button(
                label="Download Sales Data CSV",
                data=csv,
                file_name=f"sales_analytics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Export Summary Report"):
            summary_data = {
                'Category Performance': category_sales,
                'Type Analysis': type_analysis,
                'Outlet Performance': outlet_performance
            }
            
            # Create summary CSV
            summary_csv = ""
            for sheet_name, data in summary_data.items():
                summary_csv += f"\n{sheet_name}\n"
                summary_csv += data.to_csv(index=False)
                summary_csv += "\n"
            
            st.download_button(
                label="Download Summary Report",
                data=summary_csv,
                file_name=f"analytics_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()

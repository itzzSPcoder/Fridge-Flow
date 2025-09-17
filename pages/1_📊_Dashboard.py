import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

def filter_data(df, outlets, categories, stock_status):
    """Filter data based on user selections"""
    filtered_df = df.copy()
    
    if outlets:
        filtered_df = filtered_df[filtered_df['Outlet'].isin(outlets)]
    
    if categories:
        filtered_df = filtered_df[filtered_df['Category'].isin(categories)]
    
    if stock_status == "Low Stock":
        filtered_df = filtered_df[filtered_df['Current_Stock'] < filtered_df['Reorder_Level']]
    elif stock_status == "Normal Stock":
        filtered_df = filtered_df[filtered_df['Current_Stock'] >= filtered_df['Reorder_Level']]
    
    return filtered_df

def main():
    st.title("📊 Real-Time Inventory Dashboard")
    
    if st.session_state.inventory_data.empty:
        st.warning("⚠️ No inventory data available. Please upload data from the main page.")
        return
    
    df = st.session_state.inventory_data
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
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
    
    # Stock status filter
    stock_status = st.sidebar.selectbox(
        "Stock Status:",
        options=["All", "Low Stock", "Normal Stock"]
    )
    
    # Date range filter
    date_range = st.sidebar.date_input(
        "Expiry Date Range:",
        value=(datetime.now().date(), (datetime.now() + timedelta(days=30)).date()),
        max_value=(datetime.now() + timedelta(days=365)).date()
    )
    
    # Apply filters
    filtered_df = filter_data(
        df, 
        selected_outlets if selected_outlets else st.session_state.outlets,
        selected_categories if selected_categories else st.session_state.categories,
        stock_status
    )
    
    # Filter by date range if both dates are selected
    if len(date_range) == 2:
        filtered_df = filtered_df[
            (pd.to_datetime(filtered_df['Expiry_Date']).dt.date >= date_range[0]) &
            (pd.to_datetime(filtered_df['Expiry_Date']).dt.date <= date_range[1])
        ]
    
    # Key metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        total_items = len(filtered_df)
        st.metric("Filtered Items", total_items)
    
    with col2:
        total_value = (filtered_df['Current_Stock'] * filtered_df['Unit_Cost']).sum()
        st.metric("Total Value", f"₹{total_value:,.0f}")
    
    with col3:
        avg_stock = filtered_df['Current_Stock'].mean()
        st.metric("Avg Stock Level", f"{avg_stock:.1f}")
    
    with col4:
        low_stock_count = (filtered_df['Current_Stock'] < filtered_df['Reorder_Level']).sum()
        st.metric("Low Stock Items", low_stock_count)
    
    with col5:
        expiring_soon = (pd.to_datetime(filtered_df['Expiry_Date']) <= 
                        datetime.now() + timedelta(days=7)).sum()
        st.metric("Expiring Soon", expiring_soon)
    
    # Main dashboard content
    col1, col2 = st.columns(2)
    
    with col1:
        # Stock level distribution
        st.subheader("📦 Stock Level Distribution")
        
        # Create stock level categories
        filtered_df['Stock_Category'] = pd.cut(
            filtered_df['Current_Stock'],
            bins=[0, 50, 200, 500, float('inf')],
            labels=['Very Low (0-50)', 'Low (51-200)', 'Medium (201-500)', 'High (500+)']
        )
        
        stock_dist = filtered_df['Stock_Category'].value_counts()
        fig_stock = px.pie(
            values=stock_dist.values,
            names=stock_dist.index,
            title="Stock Level Categories",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        st.plotly_chart(fig_stock, use_container_width=True)
    
    with col2:
        # Top 10 most valuable items
        st.subheader("💰 Top 10 Most Valuable Items")
        
        filtered_df['Total_Value'] = filtered_df['Current_Stock'] * filtered_df['Unit_Cost']
        top_items = filtered_df.nlargest(10, 'Total_Value')
        
        fig_top = px.bar(
            top_items,
            x='Total_Value',
            y='Item_Name',
            orientation='h',
            title="Items by Total Value",
            labels={'Total_Value': 'Total Value (₹)', 'Item_Name': 'Item'}
        )
        fig_top.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_top, use_container_width=True)
    
    # Outlet performance comparison
    st.subheader("🏢 Outlet Performance Comparison")
    
    outlet_summary = filtered_df.groupby('Outlet').agg({
        'Current_Stock': 'sum',
        'Total_Value': 'sum',
        'Item_Name': 'count'
    }).round(2)
    outlet_summary.columns = ['Total Stock', 'Total Value (₹)', 'Number of Items']
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_outlet_stock = px.bar(
            x=outlet_summary.index,
            y=outlet_summary['Total Stock'],
            title="Total Stock by Outlet",
            labels={'x': 'Outlet', 'y': 'Total Stock'}
        )
        st.plotly_chart(fig_outlet_stock, use_container_width=True)
    
    with col2:
        fig_outlet_value = px.bar(
            x=outlet_summary.index,
            y=outlet_summary['Total Value (₹)'],
            title="Total Value by Outlet",
            labels={'x': 'Outlet', 'y': 'Total Value (₹)'}
        )
        st.plotly_chart(fig_outlet_value, use_container_width=True)
    
    # Category analysis
    st.subheader("📊 Category Analysis")
    
    category_summary = filtered_df.groupby('Category').agg({
        'Current_Stock': ['sum', 'mean'],
        'Unit_Cost': 'mean',
        'Total_Value': 'sum'
    }).round(2)
    
    category_summary.columns = ['Total Stock', 'Avg Stock', 'Avg Unit Cost', 'Total Value']
    
    # Heatmap for category metrics
    fig_heatmap = px.imshow(
        category_summary.T,
        text_auto=True,
        aspect="auto",
        title="Category Performance Heatmap",
        labels={'x': 'Category', 'y': 'Metrics', 'color': 'Value'}
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Detailed data table
    st.subheader("📋 Detailed Inventory Data")
    
    # Display options
    col1, col2, col3 = st.columns(3)
    with col1:
        show_low_stock = st.checkbox("Show only low stock items")
    with col2:
        show_expiring = st.checkbox("Show only expiring items (7 days)")
    with col3:
        items_per_page = st.selectbox("Items per page:", [10, 25, 50, 100], index=1)
    
    # Apply additional filters
    display_df = filtered_df.copy()
    
    if show_low_stock:
        display_df = display_df[display_df['Current_Stock'] < display_df['Reorder_Level']]
    
    if show_expiring:
        display_df = display_df[
            pd.to_datetime(display_df['Expiry_Date']) <= datetime.now() + timedelta(days=7)
        ]
    
    # Select columns to display
    display_columns = [
        'Item_Name', 'Category', 'Outlet', 'Current_Stock', 
        'Reorder_Level', 'Unit_Cost', 'Total_Value', 'Expiry_Date'
    ]
    
    if not display_df.empty:
        # Add pagination
        total_items = len(display_df)
        total_pages = (total_items - 1) // items_per_page + 1
        
        if total_pages > 1:
            page = st.selectbox(
                f"Page (Total: {total_pages} pages, {total_items} items):",
                range(1, total_pages + 1)
            )
            start_idx = (page - 1) * items_per_page
            end_idx = start_idx + items_per_page
            page_df = display_df.iloc[start_idx:end_idx]
        else:
            page_df = display_df
        
        # Color code the dataframe
        def highlight_low_stock(row):
            if row['Current_Stock'] < row['Reorder_Level']:
                return ['background-color: #ffebee'] * len(row)
            return [''] * len(row)
        
        styled_df = page_df[display_columns].style.apply(highlight_low_stock, axis=1)
        st.dataframe(styled_df, use_container_width=True)
        
        # Export functionality
        if st.button("📥 Export Filtered Data to CSV"):
            csv = display_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"inventory_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    else:
        st.info("No items match the current filter criteria.")

if __name__ == "__main__":
    main()

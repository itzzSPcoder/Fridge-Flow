import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import math

st.set_page_config(page_title="EOQ Calculator", page_icon="💰", layout="wide")

def calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit):
    """Calculate Economic Order Quantity"""
    if holding_cost_per_unit <= 0 or annual_demand <= 0 or ordering_cost <= 0:
        return 0
    
    eoq = math.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)
    return eoq

def calculate_total_cost(annual_demand, ordering_cost, holding_cost_per_unit, order_quantity):
    """Calculate total inventory cost"""
    if order_quantity <= 0:
        return float('inf')
    
    ordering_cost_total = (annual_demand / order_quantity) * ordering_cost
    holding_cost_total = (order_quantity / 2) * holding_cost_per_unit
    total_cost = ordering_cost_total + holding_cost_total
    
    return total_cost, ordering_cost_total, holding_cost_total

def generate_cost_analysis(annual_demand, ordering_cost, holding_cost_per_unit, eoq):
    """Generate cost analysis for different order quantities"""
    quantities = np.linspace(max(1, eoq * 0.1), eoq * 3, 100)
    costs = []
    
    for qty in quantities:
        total_cost, order_cost, hold_cost = calculate_total_cost(
            annual_demand, ordering_cost, holding_cost_per_unit, qty
        )
        costs.append({
            'Order_Quantity': qty,
            'Total_Cost': total_cost,
            'Ordering_Cost': order_cost,
            'Holding_Cost': hold_cost
        })
    
    return pd.DataFrame(costs)

def calculate_eoq_metrics(df):
    """Calculate EOQ metrics for all items"""
    eoq_results = []
    
    for _, item in df.iterrows():
        # Calculate annual demand
        annual_demand = item['Daily_Consumption'] * 365
        
        # Estimate ordering cost (can be customized)
        ordering_cost = 500  # Default ordering cost per order
        
        # Calculate holding cost per unit per year
        holding_cost_per_unit = item['Unit_Cost'] * item['Holding_Cost_Rate']
        
        # Calculate EOQ
        eoq = calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
        
        # Calculate optimal costs
        if eoq > 0:
            total_cost, ordering_cost_total, holding_cost_total = calculate_total_cost(
                annual_demand, ordering_cost, holding_cost_per_unit, eoq
            )
            
            # Calculate current cost (using current stock as order quantity approximation)
            current_order_qty = max(item['Current_Stock'], 1)
            current_total_cost, current_ordering_cost, current_holding_cost = calculate_total_cost(
                annual_demand, ordering_cost, holding_cost_per_unit, current_order_qty
            )
            
            # Calculate potential savings
            potential_savings = current_total_cost - total_cost
            savings_percentage = (potential_savings / current_total_cost) * 100 if current_total_cost > 0 else 0
            
            # Calculate reorder frequency
            reorder_frequency = annual_demand / eoq
            days_between_orders = 365 / reorder_frequency if reorder_frequency > 0 else 0
            
        else:
            total_cost = ordering_cost_total = holding_cost_total = 0
            current_total_cost = current_ordering_cost = current_holding_cost = 0
            potential_savings = savings_percentage = 0
            reorder_frequency = days_between_orders = 0
        
        eoq_results.append({
            'Item_Name': item['Item_Name'],
            'Category': item['Category'],
            'Outlet': item['Outlet'],
            'Annual_Demand': annual_demand,
            'Current_Stock': item['Current_Stock'],
            'Unit_Cost': item['Unit_Cost'],
            'Holding_Cost_Rate': item['Holding_Cost_Rate'],
            'Holding_Cost_Per_Unit': holding_cost_per_unit,
            'EOQ': eoq,
            'Optimal_Total_Cost': total_cost,
            'Optimal_Ordering_Cost': ordering_cost_total,
            'Optimal_Holding_Cost': holding_cost_total,
            'Current_Total_Cost': current_total_cost,
            'Potential_Savings': potential_savings,
            'Savings_Percentage': savings_percentage,
            'Reorder_Frequency': reorder_frequency,
            'Days_Between_Orders': days_between_orders
        })
    
    return pd.DataFrame(eoq_results)

def main():
    st.title("💰 Economic Order Quantity (EOQ) Calculator")
    
    if st.session_state.inventory_data.empty:
        st.warning("⚠️ No inventory data available. Please upload data from the main page.")
        return
    
    df = st.session_state.inventory_data
    
    # Calculate EOQ for all items
    with st.spinner("Calculating EOQ for all items..."):
        eoq_df = calculate_eoq_metrics(df)
    
    # Sidebar for individual EOQ calculation
    st.sidebar.header("🔧 Individual EOQ Calculator")
    
    # Individual item selector
    selected_item = st.sidebar.selectbox(
        "Select Item for Detailed Analysis:",
        options=df['Item_Name'].unique()
    )
    
    # Get selected item data
    item_data = df[df['Item_Name'] == selected_item].iloc[0]
    
    # Custom parameters for individual calculation
    st.sidebar.subheader("Custom Parameters")
    
    annual_demand = st.sidebar.number_input(
        "Annual Demand:",
        min_value=0.0,
        value=float(item_data['Daily_Consumption'] * 365),
        step=100.0
    )
    
    ordering_cost = st.sidebar.number_input(
        "Ordering Cost per Order (₹):",
        min_value=0.0,
        value=500.0,
        step=50.0
    )
    
    holding_cost_rate = st.sidebar.number_input(
        "Holding Cost Rate (decimal):",
        min_value=0.0,
        max_value=1.0,
        value=float(item_data['Holding_Cost_Rate']),
        step=0.01,
        format="%.3f"
    )
    
    unit_cost = st.sidebar.number_input(
        "Unit Cost (₹):",
        min_value=0.0,
        value=float(item_data['Unit_Cost']),
        step=1.0
    )
    
    holding_cost_per_unit = unit_cost * holding_cost_rate
    
    # Calculate EOQ for selected item
    eoq = calculate_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_eoq = eoq_df['EOQ'].mean()
        st.metric("Average EOQ", f"{avg_eoq:.1f}")
    
    with col2:
        total_potential_savings = eoq_df['Potential_Savings'].sum()
        st.metric("Total Potential Savings", f"₹{total_potential_savings:,.0f}")
    
    with col3:
        avg_savings_percentage = eoq_df['Savings_Percentage'].mean()
        st.metric("Average Savings %", f"{avg_savings_percentage:.1f}%")
    
    with col4:
        high_savings_items = len(eoq_df[eoq_df['Savings_Percentage'] > 20])
        st.metric("High Savings Items (>20%)", high_savings_items)
    
    # Individual item analysis
    st.subheader(f"📊 Detailed Analysis: {selected_item}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("EOQ Calculation Results")
        
        # EOQ metrics
        total_cost, ordering_cost_total, holding_cost_total = calculate_total_cost(
            annual_demand, ordering_cost, holding_cost_per_unit, eoq
        )
        
        reorder_frequency = annual_demand / eoq if eoq > 0 else 0
        days_between_orders = 365 / reorder_frequency if reorder_frequency > 0 else 0
        
        metrics_data = {
            'Metric': [
                'Economic Order Quantity (EOQ)',
                'Total Annual Cost',
                'Annual Ordering Cost',
                'Annual Holding Cost',
                'Reorder Frequency (per year)',
                'Days Between Orders',
                'Current Stock Level',
                'Recommended Action'
            ],
            'Value': [
                f"{eoq:.1f} units",
                f"₹{total_cost:,.2f}",
                f"₹{ordering_cost_total:,.2f}",
                f"₹{holding_cost_total:,.2f}",
                f"{reorder_frequency:.1f} times",
                f"{days_between_orders:.1f} days",
                f"{item_data['Current_Stock']:.1f} units",
                "Order more" if item_data['Current_Stock'] < eoq else "Reduce orders"
            ]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)
    
    with col2:
        st.subheader("Cost Analysis Visualization")
        
        # Generate cost analysis data
        cost_analysis_df = generate_cost_analysis(annual_demand, ordering_cost, holding_cost_per_unit, eoq)
        
        # Create cost visualization
        fig_cost = go.Figure()
        
        fig_cost.add_trace(go.Scatter(
            x=cost_analysis_df['Order_Quantity'],
            y=cost_analysis_df['Total_Cost'],
            mode='lines',
            name='Total Cost',
            line=dict(color='blue', width=3)
        ))
        
        fig_cost.add_trace(go.Scatter(
            x=cost_analysis_df['Order_Quantity'],
            y=cost_analysis_df['Ordering_Cost'],
            mode='lines',
            name='Ordering Cost',
            line=dict(color='red', dash='dash')
        ))
        
        fig_cost.add_trace(go.Scatter(
            x=cost_analysis_df['Order_Quantity'],
            y=cost_analysis_df['Holding_Cost'],
            mode='lines',
            name='Holding Cost',
            line=dict(color='green', dash='dash')
        ))
        
        # Mark EOQ point
        fig_cost.add_trace(go.Scatter(
            x=[eoq],
            y=[total_cost],
            mode='markers',
            name='Optimal EOQ',
            marker=dict(color='purple', size=10, symbol='star')
        ))
        
        fig_cost.update_layout(
            title="Cost Analysis: Finding Optimal Order Quantity",
            xaxis_title="Order Quantity",
            yaxis_title="Annual Cost (₹)",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_cost, use_container_width=True)
    
    # EOQ comparison across items
    st.subheader("📈 EOQ Analysis Across All Items")
    
    # Filter controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        category_filter = st.multiselect(
            "Filter by Category:",
            options=st.session_state.categories,
            default=st.session_state.categories
        )
    
    with col2:
        outlet_filter = st.multiselect(
            "Filter by Outlet:",
            options=st.session_state.outlets,
            default=st.session_state.outlets
        )
    
    with col3:
        min_savings = st.slider(
            "Minimum Savings Percentage:",
            min_value=0,
            max_value=100,
            value=0,
            step=5
        )
    
    # Apply filters
    filtered_eoq = eoq_df[
        (eoq_df['Category'].isin(category_filter)) &
        (eoq_df['Outlet'].isin(outlet_filter)) &
        (eoq_df['Savings_Percentage'] >= min_savings)
    ]
    
    # EOQ visualization
    col1, col2 = st.columns(2)
    
    with col1:
        # EOQ vs Current Stock
        fig_eoq_comparison = px.scatter(
            filtered_eoq,
            x='Current_Stock',
            y='EOQ',
            color='Category',
            size='Potential_Savings',
            hover_data=['Item_Name', 'Outlet', 'Savings_Percentage'],
            title="EOQ vs Current Stock Level"
        )
        
        # Add diagonal line for reference
        max_val = max(filtered_eoq['Current_Stock'].max(), filtered_eoq['EOQ'].max())
        fig_eoq_comparison.add_trace(go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode='lines',
            name='Equal Line',
            line=dict(color='gray', dash='dash')
        ))
        
        st.plotly_chart(fig_eoq_comparison, use_container_width=True)
    
    with col2:
        # Potential savings by category
        category_savings = filtered_eoq.groupby('Category')['Potential_Savings'].sum().reset_index()
        
        fig_savings = px.bar(
            category_savings,
            x='Category',
            y='Potential_Savings',
            title="Potential Savings by Category",
            labels={'Potential_Savings': 'Potential Savings (₹)'}
        )
        fig_savings.update_xaxes(tickangle=45)
        st.plotly_chart(fig_savings, use_container_width=True)
    
    # Top opportunities
    st.subheader("🎯 Top Optimization Opportunities")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Highest potential savings
        top_savings = filtered_eoq.nlargest(10, 'Potential_Savings')[
            ['Item_Name', 'Category', 'Outlet', 'Current_Stock', 'EOQ', 'Potential_Savings', 'Savings_Percentage']
        ]
        
        top_savings.columns = [
            'Item', 'Category', 'Outlet', 'Current Stock', 
            'Optimal EOQ', 'Potential Savings (₹)', 'Savings %'
        ]
        
        st.markdown("#### Top 10 Items by Potential Savings")
        st.dataframe(top_savings, use_container_width=True)
    
    with col2:
        # Highest savings percentage
        top_percentage = filtered_eoq.nlargest(10, 'Savings_Percentage')[
            ['Item_Name', 'Category', 'Outlet', 'Current_Stock', 'EOQ', 'Potential_Savings', 'Savings_Percentage']
        ]
        
        top_percentage.columns = [
            'Item', 'Category', 'Outlet', 'Current Stock', 
            'Optimal EOQ', 'Potential Savings (₹)', 'Savings %'
        ]
        
        st.markdown("#### Top 10 Items by Savings Percentage")
        st.dataframe(top_percentage, use_container_width=True)
    
    # Holding cost analysis
    st.subheader("💼 Holding Cost Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Holding cost by category
        holding_cost_analysis = filtered_eoq.groupby('Category').agg({
            'Holding_Cost_Per_Unit': 'mean',
            'Optimal_Holding_Cost': 'sum',
            'Unit_Cost': 'mean'
        }).reset_index()
        
        fig_holding_cost = px.bar(
            holding_cost_analysis,
            x='Category',
            y='Optimal_Holding_Cost',
            title="Total Annual Holding Cost by Category",
            labels={'Optimal_Holding_Cost': 'Annual Holding Cost (₹)'}
        )
        fig_holding_cost.update_xaxes(tickangle=45)
        st.plotly_chart(fig_holding_cost, use_container_width=True)
    
    with col2:
        # Holding cost rate vs unit cost
        fig_cost_relationship = px.scatter(
            filtered_eoq,
            x='Unit_Cost',
            y='Holding_Cost_Rate',
            color='Category',
            size='EOQ',
            hover_data=['Item_Name', 'Outlet'],
            title="Holding Cost Rate vs Unit Cost"
        )
        st.plotly_chart(fig_cost_relationship, use_container_width=True)
    
    # Recommendations
    st.subheader("💡 EOQ Recommendations")
    
    # Generate recommendations
    high_savings_items = filtered_eoq[filtered_eoq['Savings_Percentage'] > 20]
    overstocked_items = filtered_eoq[filtered_eoq['Current_Stock'] > filtered_eoq['EOQ'] * 1.5]
    understocked_items = filtered_eoq[filtered_eoq['Current_Stock'] < filtered_eoq['EOQ'] * 0.5]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"""
        **High Savings Opportunities (>20%)**
        
        {len(high_savings_items)} items identified
        
        Total potential savings: ₹{high_savings_items['Potential_Savings'].sum():,.0f}
        
        Action: Implement EOQ-based ordering
        """)
    
    with col2:
        st.warning(f"""
        **Overstocked Items**
        
        {len(overstocked_items)} items identified
        
        Excess holding cost: ₹{overstocked_items['Optimal_Holding_Cost'].sum():,.0f}
        
        Action: Reduce order quantities
        """)
    
    with col3:
        st.error(f"""
        **Understocked Items**
        
        {len(understocked_items)} items identified
        
        Risk: Potential stockouts
        
        Action: Increase order quantities
        """)
    
    # Export functionality
    st.subheader("📥 Export EOQ Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Complete EOQ Analysis"):
            csv = filtered_eoq.to_csv(index=False)
            st.download_button(
                label="Download EOQ Analysis CSV",
                data=csv,
                file_name=f"eoq_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Export Top Opportunities"):
            top_opportunities = pd.concat([
                top_savings.head(5),
                top_percentage.head(5)
            ]).drop_duplicates()
            
            csv = top_opportunities.to_csv(index=False)
            st.download_button(
                label="Download Top Opportunities CSV",
                data=csv,
                file_name=f"eoq_opportunities_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()

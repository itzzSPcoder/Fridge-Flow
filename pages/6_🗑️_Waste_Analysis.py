import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="Waste Analysis", page_icon="🗑️", layout="wide")

def generate_waste_data(df, days=60):
    """Generate simulated waste data based on inventory"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    waste_data = []
    for _, item in df.iterrows():
        for date in dates:
            # Calculate days until expiry for that date
            days_to_expiry = (pd.to_datetime(item['Expiry_Date']) - date).days
            
            # Base waste rate (percentage of daily consumption)
            base_waste_rate = 0.05  # 5% base waste
            
            # Increase waste rate as expiry approaches
            if days_to_expiry <= 0:
                waste_multiplier = 0.8  # 80% waste for expired items
            elif days_to_expiry <= 3:
                waste_multiplier = 0.3  # 30% waste for critical items
            elif days_to_expiry <= 7:
                waste_multiplier = 0.15  # 15% waste for urgent items
            else:
                waste_multiplier = base_waste_rate
            
            # Add seasonal and random variation
            seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365)
            random_factor = np.random.uniform(0.5, 1.5)
            
            # Calculate waste
            daily_consumption = item['Daily_Consumption']
            waste_quantity = daily_consumption * waste_multiplier * seasonal_factor * random_factor
            waste_value = waste_quantity * item['Unit_Cost']
            
            # Categorize waste reason
            if days_to_expiry <= 0:
                waste_reason = 'Expiry'
            elif np.random.random() < 0.3:
                waste_reason = 'Damage'
            elif np.random.random() < 0.2:
                waste_reason = 'Overproduction'
            else:
                waste_reason = 'Spoilage'
            
            waste_data.append({
                'Date': date,
                'Item_Name': item['Item_Name'],
                'Category': item['Category'],
                'Outlet': item['Outlet'],
                'Type': item['Type'],
                'Waste_Quantity': max(0, waste_quantity),
                'Waste_Value': max(0, waste_value),
                'Unit_Cost': item['Unit_Cost'],
                'Days_To_Expiry': days_to_expiry,
                'Waste_Reason': waste_reason,
                'Waste_Rate': waste_multiplier
            })
    
    return pd.DataFrame(waste_data)

def calculate_waste_reduction_impact(waste_df, reduction_percentage):
    """Calculate the impact of waste reduction measures"""
    total_current_waste = waste_df['Waste_Value'].sum()
    potential_savings = total_current_waste * (reduction_percentage / 100)
    
    # Calculate category-wise impact
    category_impact = waste_df.groupby('Category')['Waste_Value'].sum() * (reduction_percentage / 100)
    
    # Calculate monthly impact
    monthly_waste = waste_df.groupby(waste_df['Date'].dt.to_period('M'))['Waste_Value'].sum()
    monthly_savings = monthly_waste * (reduction_percentage / 100)
    
    return {
        'total_current_waste': total_current_waste,
        'potential_savings': potential_savings,
        'category_impact': category_impact,
        'monthly_savings': monthly_savings
    }

def generate_waste_reduction_recommendations(waste_df):
    """Generate specific waste reduction recommendations"""
    recommendations = []
    
    # Analyze waste by reason
    waste_by_reason = waste_df.groupby('Waste_Reason')['Waste_Value'].sum().sort_values(ascending=False)
    
    # Analyze high waste items
    item_waste = waste_df.groupby('Item_Name')['Waste_Value'].sum().sort_values(ascending=False).head(10)
    
    # Analyze category waste
    category_waste = waste_df.groupby('Category')['Waste_Value'].sum().sort_values(ascending=False)
    
    # Generate recommendations based on analysis
    for reason, value in waste_by_reason.items():
        if reason == 'Expiry':
            recommendations.append({
                'Category': 'Expiry Management',
                'Recommendation': 'Implement First-In-First-Out (FIFO) system',
                'Impact': 'High',
                'Potential_Savings': value * 0.7,  # 70% reduction possible
                'Implementation': 'Immediate',
                'Description': 'Better inventory rotation and expiry date tracking'
            })
        elif reason == 'Overproduction':
            recommendations.append({
                'Category': 'Production Planning',
                'Recommendation': 'Implement demand forecasting system',
                'Impact': 'Medium',
                'Potential_Savings': value * 0.5,  # 50% reduction possible
                'Implementation': '1-2 months',
                'Description': 'Use historical data to predict demand accurately'
            })
        elif reason == 'Damage':
            recommendations.append({
                'Category': 'Handling & Storage',
                'Recommendation': 'Improve storage conditions and handling procedures',
                'Impact': 'Medium',
                'Potential_Savings': value * 0.4,  # 40% reduction possible
                'Implementation': 'Immediate',
                'Description': 'Train staff on proper handling and upgrade storage facilities'
            })
        elif reason == 'Spoilage':
            recommendations.append({
                'Category': 'Temperature Control',
                'Recommendation': 'Enhanced cold chain management',
                'Impact': 'High',
                'Potential_Savings': value * 0.6,  # 60% reduction possible
                'Implementation': '2-3 months',
                'Description': 'Monitor and maintain optimal storage temperatures'
            })
    
    return pd.DataFrame(recommendations)

def main():
    st.title("🗑️ Food Waste Analysis & Reduction Strategies")
    
    if st.session_state.inventory_data.empty:
        st.warning("⚠️ No inventory data available. Please upload data from the main page.")
        return
    
    df = st.session_state.inventory_data
    
    # Generate waste data
    with st.spinner("Generating waste analysis data..."):
        waste_df = generate_waste_data(df, days=60)
    
    # Sidebar controls
    st.sidebar.header("🔍 Analysis Filters")
    
    # Date range filter
    date_range = st.sidebar.date_input(
        "Select Date Range:",
        value=(datetime.now().date() - timedelta(days=30), datetime.now().date()),
        max_value=datetime.now().date()
    )
    
    # Category filter
    selected_categories = st.sidebar.multiselect(
        "Select Categories:",
        options=st.session_state.categories,
        default=st.session_state.categories
    )
    
    # Outlet filter
    selected_outlets = st.sidebar.multiselect(
        "Select Outlets:",
        options=st.session_state.outlets,
        default=st.session_state.outlets
    )
    
    # Waste reason filter
    waste_reasons = waste_df['Waste_Reason'].unique()
    selected_reasons = st.sidebar.multiselect(
        "Waste Reasons:",
        options=waste_reasons,
        default=waste_reasons
    )
    
    # Apply filters
    if len(date_range) == 2:
        waste_df = waste_df[
            (waste_df['Date'].dt.date >= date_range[0]) &
            (waste_df['Date'].dt.date <= date_range[1])
        ]
    
    if selected_categories:
        waste_df = waste_df[waste_df['Category'].isin(selected_categories)]
    
    if selected_outlets:
        waste_df = waste_df[waste_df['Outlet'].isin(selected_outlets)]
    
    if selected_reasons:
        waste_df = waste_df[waste_df['Waste_Reason'].isin(selected_reasons)]
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        total_waste_value = waste_df['Waste_Value'].sum()
        st.metric("Total Waste Value", f"₹{total_waste_value:,.0f}")
    
    with col2:
        total_waste_quantity = waste_df['Waste_Quantity'].sum()
        st.metric("Total Waste Quantity", f"{total_waste_quantity:,.1f} units")
    
    with col3:
        avg_daily_waste = waste_df.groupby('Date')['Waste_Value'].sum().mean()
        st.metric("Avg Daily Waste", f"₹{avg_daily_waste:,.0f}")
    
    with col4:
        waste_percentage = (total_waste_quantity / df['Current_Stock'].sum()) * 100
        st.metric("Waste Percentage", f"{waste_percentage:.2f}%")
    
    with col5:
        days_analyzed = (waste_df['Date'].max() - waste_df['Date'].min()).days + 1
        st.metric("Analysis Period", f"{days_analyzed} days")
    
    # Waste trend analysis
    st.subheader("📈 Waste Trends")
    
    # Daily waste trend
    daily_waste = waste_df.groupby('Date').agg({
        'Waste_Value': 'sum',
        'Waste_Quantity': 'sum'
    }).reset_index()
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_daily_value = px.line(
            daily_waste,
            x='Date',
            y='Waste_Value',
            title="Daily Waste Value Trend",
            labels={'Waste_Value': 'Waste Value (₹)', 'Date': 'Date'}
        )
        fig_daily_value.add_hline(
            y=daily_waste['Waste_Value'].mean(),
            line_dash="dash",
            annotation_text="Average"
        )
        st.plotly_chart(fig_daily_value, use_container_width=True)
    
    with col2:
        fig_daily_quantity = px.line(
            daily_waste,
            x='Date',
            y='Waste_Quantity',
            title="Daily Waste Quantity Trend",
            labels={'Waste_Quantity': 'Waste Quantity (units)', 'Date': 'Date'}
        )
        fig_daily_quantity.add_hline(
            y=daily_waste['Waste_Quantity'].mean(),
            line_dash="dash",
            annotation_text="Average"
        )
        st.plotly_chart(fig_daily_quantity, use_container_width=True)
    
    # Waste breakdown analysis
    st.subheader("🔍 Waste Breakdown Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Waste by reason
        waste_by_reason = waste_df.groupby('Waste_Reason')['Waste_Value'].sum().reset_index()
        
        fig_reason = px.pie(
            waste_by_reason,
            values='Waste_Value',
            names='Waste_Reason',
            title="Waste Value by Reason"
        )
        st.plotly_chart(fig_reason, use_container_width=True)
    
    with col2:
        # Waste by category
        waste_by_category = waste_df.groupby('Category')['Waste_Value'].sum().reset_index()
        
        fig_category = px.bar(
            waste_by_category,
            x='Category',
            y='Waste_Value',
            title="Waste Value by Category",
            labels={'Waste_Value': 'Waste Value (₹)'}
        )
        fig_category.update_xaxes(tickangle=45)
        st.plotly_chart(fig_category, use_container_width=True)
    
    # Outlet and type analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Waste by outlet
        waste_by_outlet = waste_df.groupby('Outlet')['Waste_Value'].sum().reset_index()
        
        fig_outlet = px.bar(
            waste_by_outlet,
            x='Outlet',
            y='Waste_Value',
            title="Waste Value by Outlet",
            labels={'Waste_Value': 'Waste Value (₹)'}
        )
        fig_outlet.update_xaxes(tickangle=45)
        st.plotly_chart(fig_outlet, use_container_width=True)
    
    with col2:
        # Packaged vs Raw waste
        waste_by_type = waste_df.groupby('Type')['Waste_Value'].sum().reset_index()
        
        fig_type = px.bar(
            waste_by_type,
            x='Type',
            y='Waste_Value',
            title="Waste Value: Packaged vs Raw",
            color='Type',
            labels={'Waste_Value': 'Waste Value (₹)'}
        )
        st.plotly_chart(fig_type, use_container_width=True)
    
    # Top waste contributors
    st.subheader("📊 Top Waste Contributors")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Top 10 items by waste value
        top_waste_items = waste_df.groupby('Item_Name')['Waste_Value'].sum().nlargest(10).reset_index()
        
        fig_top_items = px.bar(
            top_waste_items,
            x='Waste_Value',
            y='Item_Name',
            orientation='h',
            title="Top 10 Items by Waste Value",
            labels={'Waste_Value': 'Waste Value (₹)', 'Item_Name': 'Item'}
        )
        fig_top_items.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_top_items, use_container_width=True)
    
    with col2:
        # Waste distribution by value ranges
        waste_df['Waste_Value_Range'] = pd.cut(
            waste_df['Waste_Value'],
            bins=[0, 100, 500, 1000, 5000, float('inf')],
            labels=['₹0-100', '₹101-500', '₹501-1000', '₹1001-5000', '₹5000+']
        )
        
        waste_range_dist = waste_df['Waste_Value_Range'].value_counts().reset_index()
        waste_range_dist.columns = ['Range', 'Count']
        
        fig_range = px.bar(
            waste_range_dist,
            x='Range',
            y='Count',
            title="Waste Incidents by Value Range",
            labels={'Count': 'Number of Incidents'}
        )
        st.plotly_chart(fig_range, use_container_width=True)
    
    # Waste reduction impact calculator
    st.subheader("💡 Waste Reduction Impact Calculator")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        reduction_percentage = st.slider(
            "Target Waste Reduction (%):",
            min_value=5,
            max_value=50,
            value=20,
            step=5
        )
    
    # Calculate impact
    impact = calculate_waste_reduction_impact(waste_df, reduction_percentage)
    
    with col2:
        st.metric(
            "Potential Annual Savings",
            f"₹{impact['potential_savings'] * (365/days_analyzed):,.0f}"
        )
    
    with col3:
        st.metric(
            "Monthly Savings",
            f"₹{impact['potential_savings'] * (30/days_analyzed):,.0f}"
        )
    
    # Impact by category
    col1, col2 = st.columns(2)
    
    with col1:
        category_impact_df = impact['category_impact'].reset_index()
        category_impact_df.columns = ['Category', 'Potential_Savings']
        
        fig_impact = px.bar(
            category_impact_df,
            x='Category',
            y='Potential_Savings',
            title=f"Potential Savings by Category ({reduction_percentage}% reduction)",
            labels={'Potential_Savings': 'Potential Savings (₹)'}
        )
        fig_impact.update_xaxes(tickangle=45)
        st.plotly_chart(fig_impact, use_container_width=True)
    
    with col2:
        # ROI calculation for waste reduction initiatives
        implementation_cost = st.number_input(
            "Implementation Cost (₹):",
            min_value=0,
            value=50000,
            step=10000
        )
        
        annual_savings = impact['potential_savings'] * (365/days_analyzed)
        if implementation_cost > 0:
            roi = ((annual_savings - implementation_cost) / implementation_cost) * 100
            payback_period = implementation_cost / annual_savings * 12  # months
        else:
            roi = float('inf')
            payback_period = 0
        
        st.metric("ROI (%)", f"{roi:.1f}%")
        st.metric("Payback Period", f"{payback_period:.1f} months")
    
    # Waste reduction recommendations
    st.subheader("🎯 Waste Reduction Recommendations")
    
    recommendations_df = generate_waste_reduction_recommendations(waste_df)
    
    if not recommendations_df.empty:
        # Priority matrix
        fig_priority = px.scatter(
            recommendations_df,
            x='Implementation',
            y='Impact',
            size='Potential_Savings',
            color='Category',
            hover_data=['Recommendation'],
            title="Recommendation Priority Matrix"
        )
        st.plotly_chart(fig_priority, use_container_width=True)
        
        # Detailed recommendations table
        st.dataframe(recommendations_df, use_container_width=True)
        
        # Action plan
        st.subheader("📋 Action Plan")
        
        immediate_actions = recommendations_df[recommendations_df['Implementation'] == 'Immediate']
        short_term_actions = recommendations_df[recommendations_df['Implementation'].str.contains('1-2')]
        medium_term_actions = recommendations_df[recommendations_df['Implementation'].str.contains('2-3')]
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### 🟢 Immediate Actions")
            for _, action in immediate_actions.iterrows():
                st.success(f"""
                **{action['Category']}**
                
                {action['Recommendation']}
                
                Savings: ₹{action['Potential_Savings']:,.0f}
                """)
        
        with col2:
            st.markdown("#### 🟡 Short-term (1-2 months)")
            for _, action in short_term_actions.iterrows():
                st.warning(f"""
                **{action['Category']}**
                
                {action['Recommendation']}
                
                Savings: ₹{action['Potential_Savings']:,.0f}
                """)
        
        with col3:
            st.markdown("#### 🟠 Medium-term (2-3 months)")
            for _, action in medium_term_actions.iterrows():
                st.info(f"""
                **{action['Category']}**
                
                {action['Recommendation']}
                
                Savings: ₹{action['Potential_Savings']:,.0f}
                """)
    
    # Cost impact metrics
    st.subheader("💰 Cost Impact Analysis")
    
    # Calculate cost per unit waste by category
    cost_analysis = waste_df.groupby('Category').agg({
        'Waste_Value': 'sum',
        'Waste_Quantity': 'sum',
        'Unit_Cost': 'mean'
    }).reset_index()
    
    cost_analysis['Cost_Per_Unit_Waste'] = cost_analysis['Waste_Value'] / cost_analysis['Waste_Quantity']
    cost_analysis['Waste_Percentage'] = (cost_analysis['Waste_Quantity'] / 
                                        cost_analysis['Waste_Quantity'].sum()) * 100
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_cost_per_unit = px.bar(
            cost_analysis,
            x='Category',
            y='Cost_Per_Unit_Waste',
            title="Cost per Unit Waste by Category",
            labels={'Cost_Per_Unit_Waste': 'Cost per Unit Waste (₹)'}
        )
        fig_cost_per_unit.update_xaxes(tickangle=45)
        st.plotly_chart(fig_cost_per_unit, use_container_width=True)
    
    with col2:
        # Monthly waste cost trend
        monthly_waste = waste_df.groupby(waste_df['Date'].dt.to_period('M'))['Waste_Value'].sum().reset_index()
        monthly_waste['Date'] = monthly_waste['Date'].astype(str)
        
        fig_monthly = px.line(
            monthly_waste,
            x='Date',
            y='Waste_Value',
            title="Monthly Waste Cost Trend",
            labels={'Waste_Value': 'Monthly Waste Cost (₹)'}
        )
        st.plotly_chart(fig_monthly, use_container_width=True)
    
    # Export functionality
    st.subheader("📥 Export Waste Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Export Waste Data"):
            csv = waste_df.to_csv(index=False)
            st.download_button(
                label="Download Waste Data CSV",
                data=csv,
                file_name=f"waste_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Export Recommendations"):
            csv = recommendations_df.to_csv(index=False)
            st.download_button(
                label="Download Recommendations CSV",
                data=csv,
                file_name=f"waste_recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col3:
        if st.button("Export Summary Report"):
            summary_data = {
                'Total Waste Value': total_waste_value,
                'Total Waste Quantity': total_waste_quantity,
                'Average Daily Waste': avg_daily_waste,
                'Waste Percentage': waste_percentage,
                'Potential Annual Savings': impact['potential_savings'] * (365/days_analyzed),
                'Analysis Period': f"{days_analyzed} days"
            }
            
            summary_df = pd.DataFrame(list(summary_data.items()), columns=['Metric', 'Value'])
            csv = summary_df.to_csv(index=False)
            
            st.download_button(
                label="Download Summary CSV",
                data=csv,
                file_name=f"waste_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()

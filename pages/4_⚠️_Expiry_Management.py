import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="Expiry Management", page_icon="⚠️", layout="wide")

def calculate_expiry_metrics(df):
    """Calculate various expiry-related metrics"""
    today = datetime.now()
    
    # Add days until expiry
    df['Days_Until_Expiry'] = (pd.to_datetime(df['Expiry_Date']) - today).dt.days
    
    # Categorize items by expiry status
    df['Expiry_Status'] = pd.cut(
        df['Days_Until_Expiry'],
        bins=[-float('inf'), 0, 3, 7, 30, float('inf')],
        labels=['Expired', 'Critical (1-3 days)', 'Urgent (4-7 days)', 'Soon (8-30 days)', 'Safe (30+ days)']
    )
    
    # Calculate potential waste value
    df['Potential_Waste_Value'] = df['Current_Stock'] * df['Unit_Cost']
    
    return df

def generate_waste_recommendations(df):
    """Generate waste reduction recommendations"""
    recommendations = []
    
    # Items expiring soon
    expiring_soon = df[df['Days_Until_Expiry'] <= 7]
    for _, item in expiring_soon.iterrows():
        if item['Current_Stock'] > 0:
            recommendations.append({
                'Type': 'Urgent Action',
                'Item': item['Item_Name'],
                'Outlet': item['Outlet'],
                'Action': f"Use {item['Current_Stock']:.1f} units within {item['Days_Until_Expiry']} days",
                'Priority': 'High',
                'Potential_Loss': item['Potential_Waste_Value']
            })
    
    # High stock items with medium-term expiry
    medium_expiry = df[(df['Days_Until_Expiry'] > 7) & (df['Days_Until_Expiry'] <= 30)]
    high_stock_medium = medium_expiry[medium_expiry['Current_Stock'] > medium_expiry['Current_Stock'].quantile(0.75)]
    
    for _, item in high_stock_medium.iterrows():
        recommendations.append({
            'Type': 'Stock Optimization',
            'Item': item['Item_Name'],
            'Outlet': item['Outlet'],
            'Action': f"Reduce ordering for next {item['Days_Until_Expiry']} days",
            'Priority': 'Medium',
            'Potential_Loss': 0
        })
    
    # Items with consistently high waste potential
    high_value_items = df[df['Potential_Waste_Value'] > df['Potential_Waste_Value'].quantile(0.8)]
    for _, item in high_value_items.iterrows():
        if item['Days_Until_Expiry'] <= 14:
            recommendations.append({
                'Type': 'High Value Alert',
                'Item': item['Item_Name'],
                'Outlet': item['Outlet'],
                'Action': f"Monitor high-value item (₹{item['Potential_Waste_Value']:.0f})",
                'Priority': 'High',
                'Potential_Loss': item['Potential_Waste_Value']
            })
    
    return pd.DataFrame(recommendations)

def main():
    st.title("⚠️ Expiry Date Management & Waste Prevention")
    
    if st.session_state.inventory_data.empty:
        st.warning("⚠️ No inventory data available. Please upload data from the main page.")
        return
    
    df = st.session_state.inventory_data.copy()
    df = calculate_expiry_metrics(df)
    
    # Sidebar filters
    st.sidebar.header("🔍 Filters")
    
    # Expiry status filter
    expiry_status_filter = st.sidebar.multiselect(
        "Expiry Status:",
        options=df['Expiry_Status'].unique(),
        default=df['Expiry_Status'].unique()
    )
    
    # Outlet filter
    outlet_filter = st.sidebar.multiselect(
        "Outlets:",
        options=st.session_state.outlets,
        default=st.session_state.outlets
    )
    
    # Category filter
    category_filter = st.sidebar.multiselect(
        "Categories:",
        options=st.session_state.categories,
        default=st.session_state.categories
    )
    
    # Value threshold filter
    min_value = st.sidebar.number_input(
        "Minimum Item Value (₹):",
        min_value=0,
        value=0,
        step=100
    )
    
    # Apply filters
    filtered_df = df[
        (df['Expiry_Status'].isin(expiry_status_filter)) &
        (df['Outlet'].isin(outlet_filter)) &
        (df['Category'].isin(category_filter)) &
        (df['Potential_Waste_Value'] >= min_value)
    ]
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        expired_count = len(filtered_df[filtered_df['Days_Until_Expiry'] <= 0])
        st.metric("Expired Items", expired_count, delta=f"{expired_count} items")
    
    with col2:
        critical_count = len(filtered_df[filtered_df['Days_Until_Expiry'].between(1, 3)])
        st.metric("Critical (1-3 days)", critical_count, delta=f"{critical_count} items")
    
    with col3:
        urgent_count = len(filtered_df[filtered_df['Days_Until_Expiry'].between(4, 7)])
        st.metric("Urgent (4-7 days)", urgent_count, delta=f"{urgent_count} items")
    
    with col4:
        total_waste_value = filtered_df[filtered_df['Days_Until_Expiry'] <= 7]['Potential_Waste_Value'].sum()
        st.metric("Potential Waste Value", f"₹{total_waste_value:,.0f}")
    
    with col5:
        avg_expiry_days = filtered_df['Days_Until_Expiry'].mean()
        st.metric("Avg Days to Expiry", f"{avg_expiry_days:.1f}")
    
    # Expiry status distribution
    st.subheader("📊 Expiry Status Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Expiry status pie chart
        expiry_counts = filtered_df['Expiry_Status'].value_counts()
        colors = ['#ff4444', '#ff8800', '#ffaa00', '#ffdd00', '#44aa44']
        
        fig_expiry_pie = px.pie(
            values=expiry_counts.values,
            names=expiry_counts.index,
            title="Items by Expiry Status",
            color_discrete_sequence=colors
        )
        st.plotly_chart(fig_expiry_pie, use_container_width=True)
    
    with col2:
        # Waste value by status
        waste_by_status = filtered_df.groupby('Expiry_Status')['Potential_Waste_Value'].sum().reset_index()
        
        fig_waste_value = px.bar(
            waste_by_status,
            x='Expiry_Status',
            y='Potential_Waste_Value',
            title="Potential Waste Value by Status",
            color='Expiry_Status',
            color_discrete_sequence=colors
        )
        fig_waste_value.update_xaxes(tickangle=45)
        st.plotly_chart(fig_waste_value, use_container_width=True)
    
    # Expiry timeline
    st.subheader("📅 Expiry Timeline")
    
    # Create timeline data
    timeline_df = filtered_df[filtered_df['Days_Until_Expiry'] >= 0].copy()
    timeline_df['Expiry_Week'] = (timeline_df['Days_Until_Expiry'] // 7) + 1
    timeline_summary = timeline_df.groupby('Expiry_Week').agg({
        'Item_Name': 'count',
        'Potential_Waste_Value': 'sum'
    }).reset_index()
    timeline_summary.columns = ['Week', 'Item_Count', 'Total_Value']
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_timeline_count = px.bar(
            timeline_summary,
            x='Week',
            y='Item_Count',
            title="Items Expiring by Week",
            labels={'Week': 'Week Number', 'Item_Count': 'Number of Items'}
        )
        st.plotly_chart(fig_timeline_count, use_container_width=True)
    
    with col2:
        fig_timeline_value = px.bar(
            timeline_summary,
            x='Week',
            y='Total_Value',
            title="Potential Waste Value by Week",
            labels={'Week': 'Week Number', 'Total_Value': 'Total Value (₹)'}
        )
        st.plotly_chart(fig_timeline_value, use_container_width=True)
    
    # Category and outlet analysis
    st.subheader("🏢 Outlet & Category Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Outlet-wise expiry analysis
        outlet_expiry = filtered_df.groupby(['Outlet', 'Expiry_Status']).size().reset_index(name='Count')
        
        fig_outlet_expiry = px.bar(
            outlet_expiry,
            x='Outlet',
            y='Count',
            color='Expiry_Status',
            title="Expiry Status by Outlet",
            color_discrete_sequence=colors
        )
        fig_outlet_expiry.update_xaxes(tickangle=45)
        st.plotly_chart(fig_outlet_expiry, use_container_width=True)
    
    with col2:
        # Category-wise expiry analysis
        category_expiry = filtered_df.groupby(['Category', 'Expiry_Status']).size().reset_index(name='Count')
        
        fig_category_expiry = px.bar(
            category_expiry,
            x='Category',
            y='Count',
            color='Expiry_Status',
            title="Expiry Status by Category",
            color_discrete_sequence=colors
        )
        fig_category_expiry.update_xaxes(tickangle=45)
        st.plotly_chart(fig_category_expiry, use_container_width=True)
    
    # Critical items requiring immediate attention
    st.subheader("🚨 Critical Items Requiring Immediate Attention")
    
    critical_items = filtered_df[filtered_df['Days_Until_Expiry'] <= 7].sort_values('Days_Until_Expiry')
    
    if not critical_items.empty:
        # Display critical items table
        critical_display = critical_items[[
            'Item_Name', 'Category', 'Outlet', 'Current_Stock', 
            'Unit_Cost', 'Days_Until_Expiry', 'Expiry_Date', 'Potential_Waste_Value'
        ]].copy()
        
        critical_display.columns = [
            'Item', 'Category', 'Outlet', 'Stock', 
            'Unit Cost (₹)', 'Days Left', 'Expiry Date', 'Waste Value (₹)'
        ]
        
        # Color coding for the table
        def highlight_critical(row):
            if row['Days Left'] <= 0:
                return ['background-color: #ffebee'] * len(row)  # Red for expired
            elif row['Days Left'] <= 3:
                return ['background-color: #fff3e0'] * len(row)  # Orange for critical
            else:
                return ['background-color: #fffde7'] * len(row)  # Yellow for urgent
        
        styled_critical = critical_display.style.apply(highlight_critical, axis=1)
        st.dataframe(styled_critical, use_container_width=True)
        
        # Quick actions for critical items
        st.subheader("⚡ Quick Actions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📧 Generate Alert Email"):
                alert_text = f"""
URGENT: Food Inventory Expiry Alert

{len(critical_items)} items require immediate attention:

"""
                for _, item in critical_items.head(10).iterrows():
                    alert_text += f"- {item['Item_Name']} ({item['Outlet']}): {item['Days_Until_Expiry']} days left\n"
                
                st.text_area("Email Content:", alert_text, height=200)
        
        with col2:
            if st.button("📋 Generate Action List"):
                action_list = "IMMEDIATE ACTIONS REQUIRED:\n\n"
                for _, item in critical_items.head(10).iterrows():
                    if item['Days_Until_Expiry'] <= 0:
                        action_list += f"• DISPOSE: {item['Item_Name']} at {item['Outlet']} (EXPIRED)\n"
                    elif item['Days_Until_Expiry'] <= 3:
                        action_list += f"• USE FIRST: {item['Item_Name']} at {item['Outlet']} ({item['Days_Until_Expiry']} days)\n"
                    else:
                        action_list += f"• PRIORITIZE: {item['Item_Name']} at {item['Outlet']} ({item['Days_Until_Expiry']} days)\n"
                
                st.text_area("Action List:", action_list, height=200)
        
        with col3:
            if st.button("💰 Calculate Waste Cost"):
                expired_value = critical_items[critical_items['Days_Until_Expiry'] <= 0]['Potential_Waste_Value'].sum()
                critical_value = critical_items[critical_items['Days_Until_Expiry'].between(1, 3)]['Potential_Waste_Value'].sum()
                urgent_value = critical_items[critical_items['Days_Until_Expiry'].between(4, 7)]['Potential_Waste_Value'].sum()
                
                cost_summary = f"""
WASTE COST ANALYSIS:

• Already Expired: ₹{expired_value:,.2f}
• Critical (1-3 days): ₹{critical_value:,.2f}
• Urgent (4-7 days): ₹{urgent_value:,.2f}

Total at Risk: ₹{expired_value + critical_value + urgent_value:,.2f}
"""
                st.text_area("Cost Analysis:", cost_summary, height=200)
    else:
        st.success("✅ No critical items requiring immediate attention!")
    
    # Waste reduction recommendations
    st.subheader("💡 Waste Reduction Recommendations")
    
    recommendations_df = generate_waste_recommendations(filtered_df)
    
    if not recommendations_df.empty:
        # Display recommendations by priority
        high_priority = recommendations_df[recommendations_df['Priority'] == 'High']
        medium_priority = recommendations_df[recommendations_df['Priority'] == 'Medium']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔴 High Priority Actions")
            for _, rec in high_priority.iterrows():
                st.warning(f"""
                **{rec['Type']}**: {rec['Item']} ({rec['Outlet']})
                
                Action: {rec['Action']}
                
                Potential Loss: ₹{rec['Potential_Loss']:,.0f}
                """)
        
        with col2:
            st.markdown("#### 🟡 Medium Priority Actions")
            for _, rec in medium_priority.iterrows():
                st.info(f"""
                **{rec['Type']}**: {rec['Item']} ({rec['Outlet']})
                
                Action: {rec['Action']}
                """)
    
    # Historical waste analysis (simulated)
    st.subheader("📈 Waste Trend Analysis")
    
    # Generate simulated historical waste data
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
    waste_trend = []
    
    for date in dates:
        # Simulate daily waste
        daily_waste = np.random.uniform(1000, 5000)  # Random waste value
        waste_trend.append({
            'Date': date,
            'Daily_Waste_Value': daily_waste,
            'Cumulative_Waste': sum([w['Daily_Waste_Value'] for w in waste_trend]) + daily_waste
        })
    
    waste_trend_df = pd.DataFrame(waste_trend)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_daily_waste = px.line(
            waste_trend_df,
            x='Date',
            y='Daily_Waste_Value',
            title="Daily Waste Value Trend (Last 30 Days)",
            labels={'Daily_Waste_Value': 'Daily Waste (₹)'}
        )
        fig_daily_waste.add_hline(
            y=waste_trend_df['Daily_Waste_Value'].mean(),
            line_dash="dash",
            annotation_text="Average"
        )
        st.plotly_chart(fig_daily_waste, use_container_width=True)
    
    with col2:
        fig_cumulative_waste = px.line(
            waste_trend_df,
            x='Date',
            y='Cumulative_Waste',
            title="Cumulative Waste Value (Last 30 Days)",
            labels={'Cumulative_Waste': 'Cumulative Waste (₹)'}
        )
        st.plotly_chart(fig_cumulative_waste, use_container_width=True)
    
    # Export functionality
    st.subheader("📥 Export Expiry Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Critical Items"):
            csv = critical_items.to_csv(index=False)
            st.download_button(
                label="Download Critical Items CSV",
                data=csv,
                file_name=f"critical_items_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Export All Expiry Data"):
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="Download All Expiry Data CSV",
                data=csv,
                file_name=f"expiry_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()

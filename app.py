import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os

# Page configuration
st.set_page_config(
    page_title="Food Inventory Management System",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        color: #2E86C1;
    }
    .metric-card {
        background-color: #F8F9FA;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #2E86C1;
    }
    .alert-box {
        background-color: #FFF3CD;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #FFC107;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'inventory_data' not in st.session_state:
        st.session_state.inventory_data = pd.DataFrame()
    if 'outlets' not in st.session_state:
        st.session_state.outlets = []
    if 'categories' not in st.session_state:
        st.session_state.categories = []

def load_sample_data():
    """Create sample data structure for demonstration"""
    return pd.DataFrame({
        'Item_ID': range(1, 101),
        'Item_Name': [f'Food Item {i}' for i in range(1, 101)],
        'Category': np.random.choice(['Vegetables', 'Fruits', 'Dairy', 'Meat', 'Grains', 'Beverages'], 100),
        'Outlet': np.random.choice(['Main Campus', 'Engineering Block', 'Medical Campus', 'Hostel A', 'Hostel B'], 100),
        'Current_Stock': np.random.randint(0, 1000, 100),
        'Unit_Cost': np.random.uniform(10, 500, 100).round(2),
        'Reorder_Level': np.random.randint(50, 200, 100),
        'Supplier': [f'Supplier {i%10 + 1}' for i in range(100)],
        'Expiry_Date': pd.date_range(start=datetime.now(), periods=100, freq='D'),
        'Last_Updated': datetime.now(),
        'Type': np.random.choice(['Packaged', 'Raw'], 100),
        'Daily_Consumption': np.random.uniform(5, 50, 100).round(2),
        'Holding_Cost_Rate': np.random.uniform(0.1, 0.3, 100).round(3)
    })

def main():
    # Initialize session state
    initialize_session_state()
    
    # Main header
    st.markdown('<h1 class="main-header">🍽️ Food Inventory Management System</h1>', unsafe_allow_html=True)
    
    # Sidebar for file upload
    st.sidebar.header("📁 Data Upload")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Inventory Data",
        type=['csv', 'xlsx'],
        help="Upload CSV or Excel file with inventory data"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.session_state.inventory_data = df
            st.session_state.outlets = df['Outlet'].unique().tolist() if 'Outlet' in df.columns else []
            st.session_state.categories = df['Category'].unique().tolist() if 'Category' in df.columns else []
            st.sidebar.success("✅ Data uploaded successfully!")
            
        except Exception as e:
            st.sidebar.error(f"❌ Error uploading file: {str(e)}")
    
    # Load sample data if no data uploaded
    if st.session_state.inventory_data.empty:
        if st.sidebar.button("Load Sample Data"):
            st.session_state.inventory_data = load_sample_data()
            st.session_state.outlets = st.session_state.inventory_data['Outlet'].unique().tolist()
            st.session_state.categories = st.session_state.inventory_data['Category'].unique().tolist()
            st.sidebar.success("✅ Sample data loaded!")
    
    # Main content
    if not st.session_state.inventory_data.empty:
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_items = len(st.session_state.inventory_data)
            st.metric("Total Items", total_items)
        
        with col2:
            total_value = (st.session_state.inventory_data['Current_Stock'] * 
                          st.session_state.inventory_data['Unit_Cost']).sum()
            st.metric("Total Inventory Value", f"₹{total_value:,.2f}")
        
        with col3:
            low_stock = (st.session_state.inventory_data['Current_Stock'] < 
                        st.session_state.inventory_data['Reorder_Level']).sum()
            st.metric("Low Stock Items", low_stock, delta=f"-{low_stock} items")
        
        with col4:
            expiring_soon = (st.session_state.inventory_data['Expiry_Date'] <= 
                           datetime.now() + timedelta(days=7)).sum()
            st.metric("Expiring Soon (7 days)", expiring_soon, delta=f"{expiring_soon} items")
        
        # Quick overview charts
        st.subheader("📊 Quick Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Category distribution
            category_dist = st.session_state.inventory_data['Category'].value_counts()
            fig_cat = px.pie(
                values=category_dist.values,
                names=category_dist.index,
                title="Inventory Distribution by Category"
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        
        with col2:
            # Outlet distribution
            outlet_dist = st.session_state.inventory_data['Outlet'].value_counts()
            fig_outlet = px.bar(
                x=outlet_dist.index,
                y=outlet_dist.values,
                title="Items per Outlet",
                labels={'x': 'Outlet', 'y': 'Number of Items'}
            )
            st.plotly_chart(fig_outlet, use_container_width=True)
        
        # Low stock alerts
        if low_stock > 0:
            st.markdown("### ⚠️ Low Stock Alerts")
            low_stock_items = st.session_state.inventory_data[
                st.session_state.inventory_data['Current_Stock'] < 
                st.session_state.inventory_data['Reorder_Level']
            ][['Item_Name', 'Outlet', 'Current_Stock', 'Reorder_Level']]
            st.dataframe(low_stock_items, use_container_width=True)
        
        # Navigation guide
        st.markdown("### 🧭 Navigation Guide")
        st.markdown("""
        - **📊 Dashboard**: Real-time inventory status and filtering options
        - **📈 Analytics**: Sales trends, packaged vs raw materials comparison
        - **🔮 Forecasting**: Demand forecasting and trend analysis
        - **⚠️ Expiry Management**: Track expiry dates and manage waste
        - **💰 EOQ Calculator**: Economic Order Quantity calculations
        - **🗑️ Waste Analysis**: Food waste analysis and recommendations
        """)
        
    else:
        # Welcome message for new users
        st.markdown("""
        ### Welcome to the Food Inventory Management System! 🎉
        
        This comprehensive system helps universities manage their food inventory efficiently with:
        
        - **Real-time Inventory Tracking**: Monitor stock levels across all outlets
        - **Economic Order Quantity (EOQ)**: Optimize ordering decisions
        - **Demand Forecasting**: Predict future inventory needs
        - **Expiry Management**: Reduce waste through proactive monitoring
        - **Cost Analysis**: Analyze holding costs and optimize expenses
        - **Interactive Dashboards**: Visualize data with dynamic charts
        
        **To get started:**
        1. Upload your inventory data using the sidebar (CSV or Excel format)
        2. Or click "Load Sample Data" to explore the system features
        3. Navigate through different pages using the sidebar menu
        
        **Required Data Columns:**
        - Item_ID, Item_Name, Category, Outlet
        - Current_Stock, Unit_Cost, Reorder_Level
        - Expiry_Date, Supplier, Type (Packaged/Raw)
        - Daily_Consumption, Holding_Cost_Rate
        """)

if __name__ == "__main__":
    main()

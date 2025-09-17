"""
Data Processing Utilities for Food Inventory Management System

This module provides data validation, cleaning, and transformation functions
for inventory data processing.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """
    A comprehensive data processor for food inventory management.
    Handles data validation, cleaning, transformation, and quality checks.
    """
    
    REQUIRED_COLUMNS = [
        'Item_ID', 'Item_Name', 'Category', 'Outlet', 'Current_Stock',
        'Unit_Cost', 'Reorder_Level', 'Supplier', 'Expiry_Date',
        'Type', 'Daily_Consumption', 'Holding_Cost_Rate'
    ]
    
    OPTIONAL_COLUMNS = [
        'Last_Updated', 'Description', 'Barcode', 'Storage_Location',
        'Supplier_Contact', 'Lead_Time', 'Safety_Stock'
    ]
    
    def __init__(self):
        self.validation_errors = []
        self.data_quality_score = 0.0
        
    def validate_data_structure(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate the structure and completeness of inventory data.
        
        Args:
            df: Input DataFrame to validate
            
        Returns:
            Dictionary containing validation results
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'missing_columns': [],
            'data_types': {},
            'completeness_score': 0.0
        }
        
        # Check for required columns
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            validation_results['missing_columns'] = missing_cols
            validation_results['errors'].append(f"Missing required columns: {missing_cols}")
            validation_results['is_valid'] = False
        
        # Check data types
        if validation_results['is_valid']:
            expected_types = {
                'Item_ID': ['int64', 'object'],
                'Current_Stock': ['float64', 'int64'],
                'Unit_Cost': ['float64', 'int64'],
                'Reorder_Level': ['float64', 'int64'],
                'Daily_Consumption': ['float64', 'int64'],
                'Holding_Cost_Rate': ['float64', 'int64']
            }
            
            for col, expected in expected_types.items():
                if col in df.columns:
                    actual_type = str(df[col].dtype)
                    validation_results['data_types'][col] = actual_type
                    if actual_type not in expected:
                        validation_results['warnings'].append(
                            f"Column {col} has type {actual_type}, expected one of {expected}"
                        )
        
        # Calculate completeness score
        if not df.empty:
            total_cells = len(df) * len(self.REQUIRED_COLUMNS)
            non_null_cells = sum([df[col].notna().sum() for col in self.REQUIRED_COLUMNS if col in df.columns])
            validation_results['completeness_score'] = (non_null_cells / total_cells) * 100
        
        return validation_results
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and standardize inventory data.
        
        Args:
            df: Input DataFrame to clean
            
        Returns:
            Cleaned DataFrame
        """
        df_cleaned = df.copy()
        
        # Standardize column names
        df_cleaned.columns = df_cleaned.columns.str.strip().str.replace(' ', '_')
        
        # Handle missing values
        numeric_columns = ['Current_Stock', 'Unit_Cost', 'Reorder_Level', 
                          'Daily_Consumption', 'Holding_Cost_Rate']
        
        for col in numeric_columns:
            if col in df_cleaned.columns:
                # Fill negative values with 0
                df_cleaned[col] = df_cleaned[col].fillna(0)
                df_cleaned.loc[df_cleaned[col] < 0, col] = 0
        
        # Clean text columns
        text_columns = ['Item_Name', 'Category', 'Outlet', 'Supplier', 'Type']
        for col in text_columns:
            if col in df_cleaned.columns:
                df_cleaned[col] = df_cleaned[col].str.strip().str.title()
                df_cleaned[col] = df_cleaned[col].fillna('Unknown')
        
        # Standardize date columns
        if 'Expiry_Date' in df_cleaned.columns:
            df_cleaned['Expiry_Date'] = pd.to_datetime(df_cleaned['Expiry_Date'], errors='coerce')
            # Set default expiry date for missing values (1 year from now)
            df_cleaned['Expiry_Date'] = df_cleaned['Expiry_Date'].fillna(
                datetime.now() + timedelta(days=365)
            )
        
        if 'Last_Updated' in df_cleaned.columns:
            df_cleaned['Last_Updated'] = pd.to_datetime(df_cleaned['Last_Updated'], errors='coerce')
            df_cleaned['Last_Updated'] = df_cleaned['Last_Updated'].fillna(datetime.now())
        
        # Standardize categorical data
        if 'Type' in df_cleaned.columns:
            type_mapping = {
                'packaged': 'Packaged',
                'raw': 'Raw',
                'package': 'Packaged',
                'fresh': 'Raw',
                'processed': 'Packaged'
            }
            df_cleaned['Type'] = df_cleaned['Type'].str.lower().map(type_mapping).fillna(df_cleaned['Type'])
        
        return df_cleaned
    
    def detect_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> Dict[str, List]:
        """
        Detect outliers in numerical columns.
        
        Args:
            df: Input DataFrame
            method: Method to use ('iqr', 'zscore', 'isolation_forest')
            
        Returns:
            Dictionary containing outlier indices for each column
        """
        outliers = {}
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_indices = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outlier_indices = df[z_scores > 3].index.tolist()
            
            outliers[col] = outlier_indices
        
        return outliers
    
    def generate_data_quality_report(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Generate comprehensive data quality report.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary containing data quality metrics
        """
        report = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'missing_data': {},
            'duplicate_records': 0,
            'data_types': {},
            'value_ranges': {},
            'outliers': {},
            'recommendations': []
        }
        
        # Missing data analysis
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_percentage = (missing_count / len(df)) * 100
            report['missing_data'][col] = {
                'count': missing_count,
                'percentage': round(missing_percentage, 2)
            }
        
        # Duplicate records
        if 'Item_ID' in df.columns:
            report['duplicate_records'] = df['Item_ID'].duplicated().sum()
        
        # Data types
        report['data_types'] = {col: str(dtype) for col, dtype in df.dtypes.items()}
        
        # Value ranges for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            report['value_ranges'][col] = {
                'min': df[col].min(),
                'max': df[col].max(),
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std()
            }
        
        # Detect outliers
        report['outliers'] = self.detect_outliers(df)
        
        # Generate recommendations
        self._generate_recommendations(report)
        
        return report
    
    def _generate_recommendations(self, report: Dict) -> None:
        """Generate data quality recommendations based on the report."""
        recommendations = []
        
        # Missing data recommendations
        high_missing_cols = [col for col, info in report['missing_data'].items() 
                           if info['percentage'] > 20]
        if high_missing_cols:
            recommendations.append(
                f"High missing data in columns: {high_missing_cols}. "
                "Consider data collection improvements or imputation strategies."
            )
        
        # Duplicate records
        if report['duplicate_records'] > 0:
            recommendations.append(
                f"Found {report['duplicate_records']} duplicate records. "
                "Review and remove duplicates to ensure data integrity."
            )
        
        # Outliers
        cols_with_outliers = [col for col, outliers in report['outliers'].items() if outliers]
        if cols_with_outliers:
            recommendations.append(
                f"Outliers detected in: {cols_with_outliers}. "
                "Review these values for data entry errors."
            )
        
        report['recommendations'] = recommendations
    
    def transform_for_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data for analysis and modeling.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Transformed DataFrame ready for analysis
        """
        df_transformed = df.copy()
        
        # Add calculated columns
        if all(col in df_transformed.columns for col in ['Current_Stock', 'Unit_Cost']):
            df_transformed['Inventory_Value'] = df_transformed['Current_Stock'] * df_transformed['Unit_Cost']
        
        if all(col in df_transformed.columns for col in ['Current_Stock', 'Reorder_Level']):
            df_transformed['Stock_Status'] = np.where(
                df_transformed['Current_Stock'] < df_transformed['Reorder_Level'],
                'Low Stock',
                'Normal Stock'
            )
        
        if 'Expiry_Date' in df_transformed.columns:
            df_transformed['Days_Until_Expiry'] = (
                pd.to_datetime(df_transformed['Expiry_Date']) - datetime.now()
            ).dt.days
            
            df_transformed['Expiry_Category'] = pd.cut(
                df_transformed['Days_Until_Expiry'],
                bins=[-float('inf'), 0, 7, 30, 90, float('inf')],
                labels=['Expired', 'Critical', 'Soon', 'Medium', 'Safe']
            )
        
        # Add time-based features
        if 'Last_Updated' in df_transformed.columns:
            df_transformed['Last_Updated'] = pd.to_datetime(df_transformed['Last_Updated'])
            df_transformed['Days_Since_Update'] = (
                datetime.now() - df_transformed['Last_Updated']
            ).dt.days
        
        # Create ABC classification based on inventory value
        if 'Inventory_Value' in df_transformed.columns:
            df_transformed['ABC_Class'] = pd.qcut(
                df_transformed['Inventory_Value'],
                q=3,
                labels=['C', 'B', 'A']
            )
        
        return df_transformed
    
    def aggregate_by_category(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate inventory data by category.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame aggregated by category
        """
        if 'Category' not in df.columns:
            raise ValueError("Category column not found in DataFrame")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        agg_dict = {}
        for col in numeric_columns:
            if col in ['Current_Stock', 'Daily_Consumption']:
                agg_dict[col] = 'sum'
            elif col in ['Unit_Cost', 'Holding_Cost_Rate']:
                agg_dict[col] = 'mean'
            else:
                agg_dict[col] = ['sum', 'mean', 'count']
        
        aggregated = df.groupby('Category').agg(agg_dict).round(2)
        
        # Flatten column names
        aggregated.columns = [f"{col[0]}_{col[1]}" if isinstance(col, tuple) else col 
                             for col in aggregated.columns]
        
        return aggregated.reset_index()
    
    def aggregate_by_outlet(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate inventory data by outlet.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame aggregated by outlet
        """
        if 'Outlet' not in df.columns:
            raise ValueError("Outlet column not found in DataFrame")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        agg_dict = {}
        for col in numeric_columns:
            if col in ['Current_Stock', 'Daily_Consumption']:
                agg_dict[col] = 'sum'
            elif col in ['Unit_Cost', 'Holding_Cost_Rate']:
                agg_dict[col] = 'mean'
            else:
                agg_dict[col] = ['sum', 'mean', 'count']
        
        aggregated = df.groupby('Outlet').agg(agg_dict).round(2)
        
        # Flatten column names
        aggregated.columns = [f"{col[0]}_{col[1]}" if isinstance(col, tuple) else col 
                             for col in aggregated.columns]
        
        return aggregated.reset_index()
    
    def calculate_inventory_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate key inventory performance metrics.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary of calculated metrics
        """
        metrics = {}
        
        if all(col in df.columns for col in ['Current_Stock', 'Unit_Cost']):
            total_inventory_value = (df['Current_Stock'] * df['Unit_Cost']).sum()
            metrics['total_inventory_value'] = total_inventory_value
            metrics['average_item_value'] = total_inventory_value / len(df)
        
        if all(col in df.columns for col in ['Current_Stock', 'Reorder_Level']):
            low_stock_count = (df['Current_Stock'] < df['Reorder_Level']).sum()
            metrics['low_stock_percentage'] = (low_stock_count / len(df)) * 100
        
        if 'Daily_Consumption' in df.columns:
            metrics['total_daily_consumption'] = df['Daily_Consumption'].sum()
            metrics['average_daily_consumption'] = df['Daily_Consumption'].mean()
        
        if all(col in df.columns for col in ['Current_Stock', 'Daily_Consumption']):
            # Calculate days of stock on hand
            df_temp = df[df['Daily_Consumption'] > 0].copy()
            if not df_temp.empty:
                df_temp['Days_On_Hand'] = df_temp['Current_Stock'] / df_temp['Daily_Consumption']
                metrics['average_days_on_hand'] = df_temp['Days_On_Hand'].mean()
        
        if 'Expiry_Date' in df.columns:
            df_temp = df.copy()
            df_temp['Days_Until_Expiry'] = (
                pd.to_datetime(df_temp['Expiry_Date']) - datetime.now()
            ).dt.days
            
            expired_count = (df_temp['Days_Until_Expiry'] <= 0).sum()
            expiring_soon_count = (df_temp['Days_Until_Expiry'].between(1, 7)).sum()
            
            metrics['expired_items_percentage'] = (expired_count / len(df)) * 100
            metrics['expiring_soon_percentage'] = (expiring_soon_count / len(df)) * 100
        
        return metrics
    
    def export_processed_data(self, df: pd.DataFrame, file_path: str, 
                            file_format: str = 'csv') -> bool:
        """
        Export processed data to file.
        
        Args:
            df: DataFrame to export
            file_path: Path to save the file
            file_format: Format to save ('csv', 'excel', 'json')
            
        Returns:
            Boolean indicating success
        """
        try:
            if file_format.lower() == 'csv':
                df.to_csv(file_path, index=False)
            elif file_format.lower() == 'excel':
                df.to_excel(file_path, index=False)
            elif file_format.lower() == 'json':
                df.to_json(file_path, orient='records', date_format='iso')
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            return True
        except Exception as e:
            print(f"Error exporting data: {str(e)}")
            return False


# Utility functions for common data operations
def load_inventory_data(file_path: str) -> pd.DataFrame:
    """
    Load inventory data from various file formats.
    
    Args:
        file_path: Path to the data file
        
    Returns:
        Loaded DataFrame
    """
    file_extension = file_path.split('.')[-1].lower()
    
    if file_extension == 'csv':
        return pd.read_csv(file_path)
    elif file_extension in ['xlsx', 'xls']:
        return pd.read_excel(file_path)
    elif file_extension == 'json':
        return pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")


def merge_inventory_data(primary_df: pd.DataFrame, secondary_df: pd.DataFrame,
                        join_key: str = 'Item_ID') -> pd.DataFrame:
    """
    Merge two inventory datasets.
    
    Args:
        primary_df: Primary DataFrame
        secondary_df: Secondary DataFrame to merge
        join_key: Column to join on
        
    Returns:
        Merged DataFrame
    """
    return pd.merge(primary_df, secondary_df, on=join_key, how='outer', suffixes=('', '_secondary'))


def filter_by_date_range(df: pd.DataFrame, date_column: str,
                        start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    Filter DataFrame by date range.
    
    Args:
        df: Input DataFrame
        date_column: Name of the date column
        start_date: Start date for filtering
        end_date: End date for filtering
        
    Returns:
        Filtered DataFrame
    """
    df[date_column] = pd.to_datetime(df[date_column])
    return df[(df[date_column] >= start_date) & (df[date_column] <= end_date)]

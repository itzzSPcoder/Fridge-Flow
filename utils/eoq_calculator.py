"""
Economic Order Quantity (EOQ) Calculator for Food Inventory Management

This module provides comprehensive EOQ calculations including classical EOQ,
EOQ with safety stock, and various cost optimization functions.
"""

import numpy as np
import pandas as pd
import math
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class EOQResult:
    """Data class to store EOQ calculation results."""
    item_name: str
    eoq: float
    total_annual_cost: float
    ordering_cost: float
    holding_cost: float
    reorder_frequency: float
    days_between_orders: float
    safety_stock: float = 0.0
    service_level: float = 0.95


class EOQCalculator:
    """
    Comprehensive Economic Order Quantity calculator with advanced features.
    
    Supports various EOQ models including:
    - Classical EOQ
    - EOQ with safety stock
    - EOQ with quantity discounts
    - EOQ with stockout costs
    """
    
    def __init__(self):
        self.default_ordering_cost = 500.0  # Default ordering cost per order
        self.default_service_level = 0.95   # Default service level (95%)
        self.working_days_per_year = 365    # Working days per year
    
    def calculate_basic_eoq(self, annual_demand: float, ordering_cost: float,
                           holding_cost_per_unit: float) -> float:
        """
        Calculate basic Economic Order Quantity.
        
        Formula: EOQ = sqrt((2 * D * S) / H)
        Where:
        - D = Annual demand
        - S = Ordering cost per order
        - H = Holding cost per unit per year
        
        Args:
            annual_demand: Annual demand quantity
            ordering_cost: Cost per order
            holding_cost_per_unit: Holding cost per unit per year
            
        Returns:
            Economic Order Quantity
        """
        if annual_demand <= 0 or ordering_cost <= 0 or holding_cost_per_unit <= 0:
            return 0.0
        
        eoq = math.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)
        return round(eoq, 2)
    
    def calculate_total_cost(self, annual_demand: float, ordering_cost: float,
                           holding_cost_per_unit: float, order_quantity: float) -> Dict[str, float]:
        """
        Calculate total annual inventory cost for given order quantity.
        
        Args:
            annual_demand: Annual demand quantity
            ordering_cost: Cost per order
            holding_cost_per_unit: Holding cost per unit per year
            order_quantity: Order quantity to evaluate
            
        Returns:
            Dictionary containing cost breakdown
        """
        if order_quantity <= 0:
            return {
                'total_cost': float('inf'),
                'ordering_cost': float('inf'),
                'holding_cost': float('inf')
            }
        
        annual_ordering_cost = (annual_demand / order_quantity) * ordering_cost
        annual_holding_cost = (order_quantity / 2) * holding_cost_per_unit
        total_cost = annual_ordering_cost + annual_holding_cost
        
        return {
            'total_cost': round(total_cost, 2),
            'ordering_cost': round(annual_ordering_cost, 2),
            'holding_cost': round(annual_holding_cost, 2)
        }
    
    def calculate_eoq_with_safety_stock(self, annual_demand: float, ordering_cost: float,
                                       holding_cost_per_unit: float, lead_time_demand: float,
                                       demand_std_dev: float, service_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate EOQ with safety stock consideration.
        
        Args:
            annual_demand: Annual demand quantity
            ordering_cost: Cost per order
            holding_cost_per_unit: Holding cost per unit per year
            lead_time_demand: Average demand during lead time
            demand_std_dev: Standard deviation of demand
            service_level: Desired service level (default 95%)
            
        Returns:
            Dictionary containing EOQ with safety stock calculations
        """
        # Calculate basic EOQ
        basic_eoq = self.calculate_basic_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
        
        # Calculate safety stock using normal distribution
        from scipy.stats import norm
        z_score = norm.ppf(service_level)
        safety_stock = z_score * demand_std_dev
        
        # Adjust holding cost to include safety stock
        adjusted_holding_cost = holding_cost_per_unit * (basic_eoq / 2 + safety_stock)
        
        # Calculate total cost with safety stock
        ordering_cost_total = (annual_demand / basic_eoq) * ordering_cost
        total_cost = ordering_cost_total + adjusted_holding_cost
        
        return {
            'eoq': round(basic_eoq, 2),
            'safety_stock': round(safety_stock, 2),
            'reorder_point': round(lead_time_demand + safety_stock, 2),
            'total_cost': round(total_cost, 2),
            'ordering_cost': round(ordering_cost_total, 2),
            'holding_cost': round(adjusted_holding_cost, 2),
            'service_level': service_level
        }
    
    def calculate_eoq_with_discounts(self, annual_demand: float, ordering_cost: float,
                                   unit_cost: float, holding_cost_rate: float,
                                   discount_tiers: List[Dict]) -> Dict[str, any]:
        """
        Calculate optimal order quantity considering quantity discounts.
        
        Args:
            annual_demand: Annual demand quantity
            ordering_cost: Cost per order
            unit_cost: Base unit cost
            holding_cost_rate: Holding cost as percentage of unit cost
            discount_tiers: List of discount tiers [{'min_qty': 100, 'discount': 0.05}]
            
        Returns:
            Dictionary containing optimal order quantity and cost analysis
        """
        results = []
        
        # Calculate for base price (no discount)
        base_holding_cost = unit_cost * holding_cost_rate
        base_eoq = self.calculate_basic_eoq(annual_demand, ordering_cost, base_holding_cost)
        base_costs = self.calculate_total_cost(annual_demand, ordering_cost, base_holding_cost, base_eoq)
        base_total_cost = base_costs['total_cost'] + (annual_demand * unit_cost)
        
        results.append({
            'tier': 'Base Price',
            'min_quantity': 0,
            'unit_cost': unit_cost,
            'discount': 0.0,
            'eoq': base_eoq,
            'total_annual_cost': base_total_cost
        })
        
        # Calculate for each discount tier
        for tier in discount_tiers:
            discounted_unit_cost = unit_cost * (1 - tier['discount'])
            discounted_holding_cost = discounted_unit_cost * holding_cost_rate
            
            # Use max of EOQ and minimum quantity for discount
            eoq = self.calculate_basic_eoq(annual_demand, ordering_cost, discounted_holding_cost)
            order_qty = max(eoq, tier['min_qty'])
            
            costs = self.calculate_total_cost(annual_demand, ordering_cost, 
                                            discounted_holding_cost, order_qty)
            total_cost = costs['total_cost'] + (annual_demand * discounted_unit_cost)
            
            results.append({
                'tier': f"Discount {tier['discount']*100:.1f}%",
                'min_quantity': tier['min_qty'],
                'unit_cost': discounted_unit_cost,
                'discount': tier['discount'],
                'eoq': eoq,
                'order_quantity': order_qty,
                'total_annual_cost': total_cost
            })
        
        # Find optimal tier
        optimal_tier = min(results, key=lambda x: x['total_annual_cost'])
        
        return {
            'optimal_tier': optimal_tier,
            'all_tiers': results,
            'savings_vs_base': results[0]['total_annual_cost'] - optimal_tier['total_annual_cost']
        }
    
    def calculate_reorder_metrics(self, eoq: float, annual_demand: float,
                                 lead_time_days: float = 7) -> Dict[str, float]:
        """
        Calculate reorder-related metrics.
        
        Args:
            eoq: Economic Order Quantity
            annual_demand: Annual demand quantity
            lead_time_days: Lead time in days
            
        Returns:
            Dictionary containing reorder metrics
        """
        if eoq <= 0 or annual_demand <= 0:
            return {}
        
        # Calculate reorder frequency
        reorder_frequency = annual_demand / eoq
        
        # Calculate days between orders
        days_between_orders = self.working_days_per_year / reorder_frequency
        
        # Calculate reorder point (assuming uniform demand)
        daily_demand = annual_demand / self.working_days_per_year
        reorder_point = daily_demand * lead_time_days
        
        # Calculate average inventory
        average_inventory = eoq / 2
        
        # Calculate inventory turnover
        inventory_turnover = annual_demand / average_inventory
        
        return {
            'reorder_frequency': round(reorder_frequency, 2),
            'days_between_orders': round(days_between_orders, 1),
            'reorder_point': round(reorder_point, 2),
            'average_inventory': round(average_inventory, 2),
            'inventory_turnover': round(inventory_turnover, 2),
            'lead_time_days': lead_time_days
        }
    
    def sensitivity_analysis(self, annual_demand: float, ordering_cost: float,
                           holding_cost_per_unit: float, variation_range: float = 0.2) -> Dict[str, any]:
        """
        Perform sensitivity analysis on EOQ parameters.
        
        Args:
            annual_demand: Base annual demand
            ordering_cost: Base ordering cost
            holding_cost_per_unit: Base holding cost per unit
            variation_range: Range of variation (±20% by default)
            
        Returns:
            Dictionary containing sensitivity analysis results
        """
        base_eoq = self.calculate_basic_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
        base_cost = self.calculate_total_cost(annual_demand, ordering_cost, 
                                            holding_cost_per_unit, base_eoq)['total_cost']
        
        # Parameter variations
        variations = np.arange(1 - variation_range, 1 + variation_range + 0.1, 0.1)
        
        sensitivity_results = {
            'demand_sensitivity': [],
            'ordering_cost_sensitivity': [],
            'holding_cost_sensitivity': []
        }
        
        # Demand sensitivity
        for var in variations:
            new_demand = annual_demand * var
            new_eoq = self.calculate_basic_eoq(new_demand, ordering_cost, holding_cost_per_unit)
            new_cost = self.calculate_total_cost(new_demand, ordering_cost, 
                                               holding_cost_per_unit, new_eoq)['total_cost']
            
            sensitivity_results['demand_sensitivity'].append({
                'variation': var,
                'parameter_value': new_demand,
                'eoq': new_eoq,
                'total_cost': new_cost,
                'cost_change_pct': ((new_cost - base_cost) / base_cost) * 100
            })
        
        # Ordering cost sensitivity
        for var in variations:
            new_ordering_cost = ordering_cost * var
            new_eoq = self.calculate_basic_eoq(annual_demand, new_ordering_cost, holding_cost_per_unit)
            new_cost = self.calculate_total_cost(annual_demand, new_ordering_cost, 
                                               holding_cost_per_unit, new_eoq)['total_cost']
            
            sensitivity_results['ordering_cost_sensitivity'].append({
                'variation': var,
                'parameter_value': new_ordering_cost,
                'eoq': new_eoq,
                'total_cost': new_cost,
                'cost_change_pct': ((new_cost - base_cost) / base_cost) * 100
            })
        
        # Holding cost sensitivity
        for var in variations:
            new_holding_cost = holding_cost_per_unit * var
            new_eoq = self.calculate_basic_eoq(annual_demand, ordering_cost, new_holding_cost)
            new_cost = self.calculate_total_cost(annual_demand, ordering_cost, 
                                               new_holding_cost, new_eoq)['total_cost']
            
            sensitivity_results['holding_cost_sensitivity'].append({
                'variation': var,
                'parameter_value': new_holding_cost,
                'eoq': new_eoq,
                'total_cost': new_cost,
                'cost_change_pct': ((new_cost - base_cost) / base_cost) * 100
            })
        
        return sensitivity_results
    
    def batch_calculate_eoq(self, df: pd.DataFrame, 
                           demand_col: str = 'Daily_Consumption',
                           unit_cost_col: str = 'Unit_Cost',
                           holding_rate_col: str = 'Holding_Cost_Rate',
                           ordering_cost: float = None) -> pd.DataFrame:
        """
        Calculate EOQ for multiple items in batch.
        
        Args:
            df: DataFrame containing inventory data
            demand_col: Column name for daily consumption
            unit_cost_col: Column name for unit cost
            holding_rate_col: Column name for holding cost rate
            ordering_cost: Ordering cost per order (uses default if None)
            
        Returns:
            DataFrame with EOQ calculations added
        """
        if ordering_cost is None:
            ordering_cost = self.default_ordering_cost
        
        results_df = df.copy()
        
        # Calculate annual demand
        results_df['Annual_Demand'] = results_df[demand_col] * self.working_days_per_year
        
        # Calculate holding cost per unit
        results_df['Holding_Cost_Per_Unit'] = (results_df[unit_cost_col] * 
                                              results_df[holding_rate_col])
        
        # Calculate EOQ for each item
        eoq_results = []
        cost_results = []
        reorder_metrics = []
        
        for _, row in results_df.iterrows():
            # Calculate EOQ
            eoq = self.calculate_basic_eoq(
                row['Annual_Demand'],
                ordering_cost,
                row['Holding_Cost_Per_Unit']
            )
            
            # Calculate costs
            costs = self.calculate_total_cost(
                row['Annual_Demand'],
                ordering_cost,
                row['Holding_Cost_Per_Unit'],
                eoq
            )
            
            # Calculate reorder metrics
            reorder = self.calculate_reorder_metrics(eoq, row['Annual_Demand'])
            
            eoq_results.append(eoq)
            cost_results.append(costs)
            reorder_metrics.append(reorder)
        
        # Add results to DataFrame
        results_df['EOQ'] = eoq_results
        results_df['Optimal_Total_Cost'] = [cost['total_cost'] for cost in cost_results]
        results_df['Optimal_Ordering_Cost'] = [cost['ordering_cost'] for cost in cost_results]
        results_df['Optimal_Holding_Cost'] = [cost['holding_cost'] for cost in cost_results]
        results_df['Reorder_Frequency'] = [rm.get('reorder_frequency', 0) for rm in reorder_metrics]
        results_df['Days_Between_Orders'] = [rm.get('days_between_orders', 0) for rm in reorder_metrics]
        results_df['Reorder_Point'] = [rm.get('reorder_point', 0) for rm in reorder_metrics]
        results_df['Inventory_Turnover'] = [rm.get('inventory_turnover', 0) for rm in reorder_metrics]
        
        # Calculate current costs (using current stock as approximation)
        current_costs = []
        savings = []
        
        for _, row in results_df.iterrows():
            current_qty = max(row.get('Current_Stock', row['EOQ']), 1)
            current_cost = self.calculate_total_cost(
                row['Annual_Demand'],
                ordering_cost,
                row['Holding_Cost_Per_Unit'],
                current_qty
            )['total_cost']
            
            current_costs.append(current_cost)
            savings.append(current_cost - row['Optimal_Total_Cost'])
        
        results_df['Current_Total_Cost'] = current_costs
        results_df['Potential_Savings'] = savings
        results_df['Savings_Percentage'] = (
            (results_df['Potential_Savings'] / results_df['Current_Total_Cost']) * 100
        ).fillna(0)
        
        return results_df
    
    def abc_analysis_with_eoq(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform ABC analysis combined with EOQ calculations.
        
        Args:
            df: DataFrame with EOQ calculations
            
        Returns:
            DataFrame with ABC classification
        """
        if 'Annual_Demand' not in df.columns or 'Unit_Cost' not in df.columns:
            raise ValueError("DataFrame must contain Annual_Demand and Unit_Cost columns")
        
        # Calculate annual usage value
        df['Annual_Usage_Value'] = df['Annual_Demand'] * df['Unit_Cost']
        
        # Sort by annual usage value
        df_sorted = df.sort_values('Annual_Usage_Value', ascending=False)
        
        # Calculate cumulative percentage
        df_sorted['Cumulative_Value'] = df_sorted['Annual_Usage_Value'].cumsum()
        total_value = df_sorted['Annual_Usage_Value'].sum()
        df_sorted['Cumulative_Percentage'] = (df_sorted['Cumulative_Value'] / total_value) * 100
        
        # Assign ABC classes
        def assign_abc_class(cum_pct):
            if cum_pct <= 80:
                return 'A'
            elif cum_pct <= 95:
                return 'B'
            else:
                return 'C'
        
        df_sorted['ABC_Class'] = df_sorted['Cumulative_Percentage'].apply(assign_abc_class)
        
        return df_sorted
    
    def generate_eoq_recommendations(self, df: pd.DataFrame) -> Dict[str, List]:
        """
        Generate actionable recommendations based on EOQ analysis.
        
        Args:
            df: DataFrame with EOQ calculations
            
        Returns:
            Dictionary containing categorized recommendations
        """
        recommendations = {
            'high_priority': [],
            'medium_priority': [],
            'low_priority': []
        }
        
        # High savings opportunities
        high_savings = df[df['Savings_Percentage'] > 20]
        for _, item in high_savings.iterrows():
            recommendations['high_priority'].append({
                'item': item.get('Item_Name', 'Unknown'),
                'action': f"Implement EOQ ordering: Order {item['EOQ']:.0f} units instead of current {item.get('Current_Stock', 0):.0f}",
                'savings': f"₹{item['Potential_Savings']:,.0f} annually ({item['Savings_Percentage']:.1f}%)",
                'category': 'EOQ Optimization'
            })
        
        # Overstocked items
        if 'Current_Stock' in df.columns:
            overstocked = df[df['Current_Stock'] > df['EOQ'] * 2]
            for _, item in overstocked.iterrows():
                recommendations['medium_priority'].append({
                    'item': item.get('Item_Name', 'Unknown'),
                    'action': f"Reduce inventory: Current {item['Current_Stock']:.0f} vs optimal {item['EOQ']:.0f}",
                    'savings': f"Reduce holding costs by ₹{(item['Current_Stock'] - item['EOQ']) * item.get('Holding_Cost_Per_Unit', 0):,.0f}",
                    'category': 'Overstock Reduction'
                })
        
        # High turnover opportunities
        high_turnover = df[df['Inventory_Turnover'] > 12]  # More than monthly turnover
        for _, item in high_turnover.iterrows():
            recommendations['low_priority'].append({
                'item': item.get('Item_Name', 'Unknown'),
                'action': f"Consider increasing order frequency: Current turnover {item['Inventory_Turnover']:.1f} times/year",
                'savings': "Potential reduction in stockout risk",
                'category': 'Turnover Optimization'
            })
        
        return recommendations


# Utility functions for EOQ calculations
def calculate_holding_cost_percentage(storage_cost_rate: float = 0.10,
                                    insurance_rate: float = 0.02,
                                    obsolescence_rate: float = 0.03,
                                    opportunity_cost_rate: float = 0.05) -> float:
    """
    Calculate total holding cost percentage from components.
    
    Args:
        storage_cost_rate: Storage cost as percentage of item value
        insurance_rate: Insurance cost as percentage of item value
        obsolescence_rate: Obsolescence cost as percentage of item value
        opportunity_cost_rate: Opportunity cost of capital as percentage
        
    Returns:
        Total holding cost percentage
    """
    return storage_cost_rate + insurance_rate + obsolescence_rate + opportunity_cost_rate


def estimate_ordering_cost(labor_cost_per_hour: float = 25.0,
                          time_per_order_hours: float = 2.0,
                          administrative_cost: float = 50.0,
                          transportation_cost: float = 100.0) -> float:
    """
    Estimate ordering cost from components.
    
    Args:
        labor_cost_per_hour: Cost of labor per hour
        time_per_order_hours: Time required to process one order
        administrative_cost: Administrative overhead per order
        transportation_cost: Transportation/delivery cost per order
        
    Returns:
        Total ordering cost per order
    """
    labor_cost = labor_cost_per_hour * time_per_order_hours
    return labor_cost + administrative_cost + transportation_cost


def eoq_cost_curve(annual_demand: float, ordering_cost: float,
                   holding_cost_per_unit: float, 
                   quantity_range: Tuple[float, float] = None) -> pd.DataFrame:
    """
    Generate EOQ cost curve data for visualization.
    
    Args:
        annual_demand: Annual demand quantity
        ordering_cost: Cost per order
        holding_cost_per_unit: Holding cost per unit per year
        quantity_range: Range of quantities to evaluate (min, max)
        
    Returns:
        DataFrame with quantity and cost data
    """
    calculator = EOQCalculator()
    optimal_eoq = calculator.calculate_basic_eoq(annual_demand, ordering_cost, holding_cost_per_unit)
    
    if quantity_range is None:
        min_qty = max(1, optimal_eoq * 0.1)
        max_qty = optimal_eoq * 3
    else:
        min_qty, max_qty = quantity_range
    
    quantities = np.linspace(min_qty, max_qty, 100)
    cost_data = []
    
    for qty in quantities:
        costs = calculator.calculate_total_cost(annual_demand, ordering_cost, 
                                              holding_cost_per_unit, qty)
        cost_data.append({
            'Quantity': qty,
            'Total_Cost': costs['total_cost'],
            'Ordering_Cost': costs['ordering_cost'],
            'Holding_Cost': costs['holding_cost']
        })
    
    return pd.DataFrame(cost_data)

"""
Waste Analysis Utilities for Food Inventory Management

This module provides comprehensive waste analysis capabilities including
waste pattern detection, cost analysis, reduction recommendations,
and optimization strategies.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class WasteAnalysisResult:
    """Data class to store waste analysis results."""
    total_waste_value: float
    total_waste_quantity: float
    waste_by_category: Dict[str, float]
    waste_by_reason: Dict[str, float]
    waste_trends: pd.DataFrame
    recommendations: List[Dict]
    cost_impact: Dict[str, float]


@dataclass
class WasteReduction:
    """Data class to store waste reduction recommendations."""
    category: str
    recommendation: str
    impact_level: str
    potential_savings: float
    implementation_timeline: str
    success_probability: float


class WasteAnalyzer:
    """
    Comprehensive waste analysis system for food inventory management.
    
    Provides capabilities for:
    - Waste pattern analysis
    - Cost impact assessment
    - Reduction strategy identification
    - ROI calculation for waste reduction initiatives
    - Predictive waste modeling
    """
    
    def __init__(self):
        self.waste_categories = {
            'Expiry': {'base_rate': 0.15, 'controllability': 0.8},
            'Spoilage': {'base_rate': 0.10, 'controllability': 0.7},
            'Damage': {'base_rate': 0.05, 'controllability': 0.6},
            'Overproduction': {'base_rate': 0.08, 'controllability': 0.9},
            'Preparation': {'base_rate': 0.03, 'controllability': 0.5}
        }
        
        self.reduction_strategies = self._initialize_reduction_strategies()
    
    def _initialize_reduction_strategies(self) -> Dict[str, Dict]:
        """Initialize waste reduction strategies database."""
        return {
            'FIFO_Implementation': {
                'target_waste_types': ['Expiry', 'Spoilage'],
                'reduction_potential': 0.70,
                'implementation_cost': 10000,
                'implementation_time': 30,  # days
                'success_rate': 0.85
            },
            'Temperature_Control': {
                'target_waste_types': ['Spoilage', 'Damage'],
                'reduction_potential': 0.60,
                'implementation_cost': 50000,
                'implementation_time': 90,
                'success_rate': 0.80
            },
            'Demand_Forecasting': {
                'target_waste_types': ['Overproduction', 'Expiry'],
                'reduction_potential': 0.50,
                'implementation_cost': 25000,
                'implementation_time': 60,
                'success_rate': 0.75
            },
            'Staff_Training': {
                'target_waste_types': ['Damage', 'Preparation'],
                'reduction_potential': 0.40,
                'implementation_cost': 15000,
                'implementation_time': 45,
                'success_rate': 0.70
            },
            'Inventory_Optimization': {
                'target_waste_types': ['Expiry', 'Overproduction'],
                'reduction_potential': 0.55,
                'implementation_cost': 20000,
                'implementation_time': 75,
                'success_rate': 0.78
            }
        }
    
    def analyze_waste_patterns(self, waste_data: pd.DataFrame) -> WasteAnalysisResult:
        """
        Analyze waste patterns from historical data.
        
        Args:
            waste_data: DataFrame containing waste records
            
        Returns:
            WasteAnalysisResult object with comprehensive analysis
        """
        # Validate required columns
        required_cols = ['Date', 'Waste_Value', 'Waste_Quantity', 'Category', 'Waste_Reason']
        missing_cols = [col for col in required_cols if col not in waste_data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Calculate total waste metrics
        total_waste_value = waste_data['Waste_Value'].sum()
        total_waste_quantity = waste_data['Waste_Quantity'].sum()
        
        # Analyze waste by category
        waste_by_category = waste_data.groupby('Category')['Waste_Value'].sum().to_dict()
        
        # Analyze waste by reason
        waste_by_reason = waste_data.groupby('Waste_Reason')['Waste_Value'].sum().to_dict()
        
        # Analyze waste trends
        waste_trends = self._analyze_waste_trends(waste_data)
        
        # Generate recommendations
        recommendations = self._generate_waste_recommendations(waste_data)
        
        # Calculate cost impact
        cost_impact = self._calculate_cost_impact(waste_data)
        
        return WasteAnalysisResult(
            total_waste_value=total_waste_value,
            total_waste_quantity=total_waste_quantity,
            waste_by_category=waste_by_category,
            waste_by_reason=waste_by_reason,
            waste_trends=waste_trends,
            recommendations=recommendations,
            cost_impact=cost_impact
        )
    
    def _analyze_waste_trends(self, waste_data: pd.DataFrame) -> pd.DataFrame:
        """Analyze waste trends over time."""
        waste_data['Date'] = pd.to_datetime(waste_data['Date'])
        
        # Daily trends
        daily_trends = waste_data.groupby('Date').agg({
            'Waste_Value': 'sum',
            'Waste_Quantity': 'sum'
        }).reset_index()
        
        # Add moving averages
        daily_trends['MA_7_Value'] = daily_trends['Waste_Value'].rolling(window=7).mean()
        daily_trends['MA_30_Value'] = daily_trends['Waste_Value'].rolling(window=30).mean()
        
        # Add trend indicators
        daily_trends['Value_Change'] = daily_trends['Waste_Value'].pct_change()
        daily_trends['Trend_Direction'] = np.where(
            daily_trends['Value_Change'] > 0.05, 'Increasing',
            np.where(daily_trends['Value_Change'] < -0.05, 'Decreasing', 'Stable')
        )
        
        return daily_trends
    
    def _generate_waste_recommendations(self, waste_data: pd.DataFrame) -> List[Dict]:
        """Generate waste reduction recommendations."""
        recommendations = []
        
        # Analyze waste by reason to prioritize recommendations
        waste_by_reason = waste_data.groupby('Waste_Reason')['Waste_Value'].sum()
        total_waste = waste_by_reason.sum()
        
        for strategy_name, strategy_info in self.reduction_strategies.items():
            potential_impact = 0
            relevant_waste = 0
            
            for waste_type in strategy_info['target_waste_types']:
                if waste_type in waste_by_reason:
                    waste_amount = waste_by_reason[waste_type]
                    relevant_waste += waste_amount
                    potential_impact += waste_amount * strategy_info['reduction_potential']
            
            if relevant_waste > 0:
                roi = self._calculate_strategy_roi(
                    potential_impact,
                    strategy_info['implementation_cost']
                )
                
                recommendations.append({
                    'strategy': strategy_name,
                    'target_waste_types': strategy_info['target_waste_types'],
                    'relevant_waste_value': relevant_waste,
                    'potential_savings': potential_impact,
                    'implementation_cost': strategy_info['implementation_cost'],
                    'implementation_time': strategy_info['implementation_time'],
                    'success_rate': strategy_info['success_rate'],
                    'roi': roi,
                    'priority': self._calculate_priority(potential_impact, roi, strategy_info['success_rate'])
                })
        
        # Sort by priority
        recommendations.sort(key=lambda x: x['priority'], reverse=True)
        
        return recommendations
    
    def _calculate_cost_impact(self, waste_data: pd.DataFrame) -> Dict[str, float]:
        """Calculate comprehensive cost impact of waste."""
        cost_impact = {}
        
        # Direct costs
        cost_impact['direct_waste_cost'] = waste_data['Waste_Value'].sum()
        
        # Indirect costs (estimated as percentage of direct costs)
        cost_impact['disposal_cost'] = cost_impact['direct_waste_cost'] * 0.05
        cost_impact['labor_cost'] = cost_impact['direct_waste_cost'] * 0.10
        cost_impact['opportunity_cost'] = cost_impact['direct_waste_cost'] * 0.15
        
        # Total cost impact
        cost_impact['total_cost_impact'] = sum([
            cost_impact['direct_waste_cost'],
            cost_impact['disposal_cost'],
            cost_impact['labor_cost'],
            cost_impact['opportunity_cost']
        ])
        
        # Calculate impact by category
        category_waste = waste_data.groupby('Category')['Waste_Value'].sum()
        for category, waste_value in category_waste.items():
            cost_impact[f'{category}_total_impact'] = waste_value * 1.30  # Including indirect costs
        
        return cost_impact
    
    def _calculate_strategy_roi(self, potential_savings: float, 
                               implementation_cost: float) -> float:
        """Calculate ROI for a waste reduction strategy."""
        if implementation_cost <= 0:
            return float('inf')
        
        annual_savings = potential_savings * 365 / 30  # Assuming monthly data
        return ((annual_savings - implementation_cost) / implementation_cost) * 100
    
    def _calculate_priority(self, potential_savings: float, 
                           roi: float, success_rate: float) -> float:
        """Calculate priority score for a recommendation."""
        # Weighted score considering savings, ROI, and success probability
        savings_score = min(potential_savings / 10000, 1.0)  # Normalize to 0-1
        roi_score = min(roi / 100, 1.0) if roi > 0 else 0
        
        return (savings_score * 0.4 + roi_score * 0.4 + success_rate * 0.2) * 100
    
    def predict_waste_hotspots(self, inventory_data: pd.DataFrame,
                              historical_waste: pd.DataFrame) -> pd.DataFrame:
        """
        Predict potential waste hotspots based on inventory characteristics.
        
        Args:
            inventory_data: Current inventory data
            historical_waste: Historical waste data
            
        Returns:
            DataFrame with waste risk scores for each item
        """
        # Calculate waste rates by item characteristics
        waste_rates = self._calculate_item_waste_rates(historical_waste)
        
        # Score each current inventory item
        risk_scores = []
        
        for _, item in inventory_data.iterrows():
            risk_score = self._calculate_item_risk_score(item, waste_rates)
            
            risk_scores.append({
                'Item_Name': item['Item_Name'],
                'Category': item['Category'],
                'Outlet': item['Outlet'],
                'Current_Stock': item['Current_Stock'],
                'Days_Until_Expiry': (pd.to_datetime(item['Expiry_Date']) - datetime.now()).days,
                'Risk_Score': risk_score,
                'Risk_Level': self._categorize_risk(risk_score),
                'Recommended_Action': self._recommend_action(risk_score, item)
            })
        
        return pd.DataFrame(risk_scores).sort_values('Risk_Score', ascending=False)
    
    def _calculate_item_waste_rates(self, historical_waste: pd.DataFrame) -> Dict:
        """Calculate historical waste rates by item characteristics."""
        waste_rates = {}
        
        # Waste rate by category
        if 'Category' in historical_waste.columns:
            category_waste = historical_waste.groupby('Category')['Waste_Value'].mean()
            waste_rates['by_category'] = category_waste.to_dict()
        
        # Waste rate by outlet
        if 'Outlet' in historical_waste.columns:
            outlet_waste = historical_waste.groupby('Outlet')['Waste_Value'].mean()
            waste_rates['by_outlet'] = outlet_waste.to_dict()
        
        # Waste rate by reason
        if 'Waste_Reason' in historical_waste.columns:
            reason_waste = historical_waste.groupby('Waste_Reason')['Waste_Value'].mean()
            waste_rates['by_reason'] = reason_waste.to_dict()
        
        return waste_rates
    
    def _calculate_item_risk_score(self, item: pd.Series, waste_rates: Dict) -> float:
        """Calculate waste risk score for an individual item."""
        risk_score = 0.0
        
        # Base risk from category
        if 'by_category' in waste_rates and item['Category'] in waste_rates['by_category']:
            category_risk = waste_rates['by_category'][item['Category']]
            risk_score += category_risk * 0.3
        
        # Risk from outlet
        if 'by_outlet' in waste_rates and item['Outlet'] in waste_rates['by_outlet']:
            outlet_risk = waste_rates['by_outlet'][item['Outlet']]
            risk_score += outlet_risk * 0.2
        
        # Risk from expiry date
        days_until_expiry = (pd.to_datetime(item['Expiry_Date']) - datetime.now()).days
        if days_until_expiry <= 0:
            expiry_risk = 100
        elif days_until_expiry <= 3:
            expiry_risk = 80
        elif days_until_expiry <= 7:
            expiry_risk = 50
        elif days_until_expiry <= 14:
            expiry_risk = 20
        else:
            expiry_risk = 5
        
        risk_score += expiry_risk * 0.4
        
        # Risk from stock level
        stock_risk = min(item['Current_Stock'] / 100, 1.0) * 10  # Higher stock = higher absolute risk
        risk_score += stock_risk * 0.1
        
        return min(risk_score, 100)  # Cap at 100
    
    def _categorize_risk(self, risk_score: float) -> str:
        """Categorize risk level based on score."""
        if risk_score >= 70:
            return 'Critical'
        elif risk_score >= 50:
            return 'High'
        elif risk_score >= 30:
            return 'Medium'
        else:
            return 'Low'
    
    def _recommend_action(self, risk_score: float, item: pd.Series) -> str:
        """Recommend specific action based on risk score and item characteristics."""
        if risk_score >= 70:
            return "Immediate action required - Use or dispose within 24 hours"
        elif risk_score >= 50:
            return "High priority - Use within 2-3 days or consider discount pricing"
        elif risk_score >= 30:
            return "Monitor closely - Plan usage within one week"
        else:
            return "Normal monitoring - Follow standard rotation procedures"
    
    def calculate_waste_reduction_roi(self, current_waste_cost: float,
                                     reduction_strategies: List[Dict],
                                     implementation_period_months: int = 12) -> Dict:
        """
        Calculate ROI for implementing waste reduction strategies.
        
        Args:
            current_waste_cost: Current annual waste cost
            reduction_strategies: List of strategies to implement
            implementation_period_months: Period to calculate ROI over
            
        Returns:
            Dictionary with ROI analysis
        """
        total_implementation_cost = sum(strategy['implementation_cost'] 
                                       for strategy in reduction_strategies)
        
        total_potential_savings = 0
        combined_reduction_rate = 0
        
        # Calculate combined effect of strategies
        for strategy in reduction_strategies:
            # Assume diminishing returns when combining strategies
            strategy_savings = current_waste_cost * strategy['reduction_potential'] * strategy['success_rate']
            total_potential_savings += strategy_savings * 0.8  # 20% reduction for overlap
        
        # Calculate period-specific metrics
        period_savings = total_potential_savings * (implementation_period_months / 12)
        net_benefit = period_savings - total_implementation_cost
        roi_percentage = (net_benefit / total_implementation_cost) * 100 if total_implementation_cost > 0 else 0
        
        # Calculate payback period
        monthly_savings = total_potential_savings / 12
        payback_months = total_implementation_cost / monthly_savings if monthly_savings > 0 else float('inf')
        
        return {
            'total_implementation_cost': total_implementation_cost,
            'annual_potential_savings': total_potential_savings,
            'period_savings': period_savings,
            'net_benefit': net_benefit,
            'roi_percentage': roi_percentage,
            'payback_period_months': payback_months,
            'break_even_point': payback_months <= implementation_period_months
        }
    
    def generate_waste_kpis(self, waste_data: pd.DataFrame,
                           inventory_data: pd.DataFrame = None) -> Dict[str, float]:
        """
        Generate key performance indicators for waste management.
        
        Args:
            waste_data: Historical waste data
            inventory_data: Current inventory data (optional)
            
        Returns:
            Dictionary of waste KPIs
        """
        kpis = {}
        
        # Basic waste metrics
        kpis['total_waste_value'] = waste_data['Waste_Value'].sum()
        kpis['total_waste_quantity'] = waste_data['Waste_Quantity'].sum()
        kpis['average_daily_waste'] = waste_data.groupby('Date')['Waste_Value'].sum().mean()
        
        # Waste efficiency metrics
        if inventory_data is not None:
            total_inventory_value = (inventory_data['Current_Stock'] * inventory_data['Unit_Cost']).sum()
            kpis['waste_percentage'] = (kpis['total_waste_value'] / total_inventory_value) * 100
        
        # Trend metrics
        daily_waste = waste_data.groupby('Date')['Waste_Value'].sum()
        if len(daily_waste) > 7:
            recent_week = daily_waste.tail(7).mean()
            previous_week = daily_waste.iloc[-14:-7].mean() if len(daily_waste) > 14 else recent_week
            kpis['week_over_week_change'] = ((recent_week - previous_week) / previous_week) * 100
        
        # Category performance
        waste_by_category = waste_data.groupby('Category')['Waste_Value'].sum()
        kpis['worst_category'] = waste_by_category.idxmax()
        kpis['worst_category_value'] = waste_by_category.max()
        kpis['best_category'] = waste_by_category.idxmin()
        kpis['best_category_value'] = waste_by_category.min()
        
        # Waste reason analysis
        waste_by_reason = waste_data.groupby('Waste_Reason')['Waste_Value'].sum()
        kpis['primary_waste_reason'] = waste_by_reason.idxmax()
        kpis['primary_waste_reason_percentage'] = (waste_by_reason.max() / kpis['total_waste_value']) * 100
        
        return kpis
    
    def benchmark_waste_performance(self, waste_data: pd.DataFrame,
                                   industry_benchmarks: Dict = None) -> Dict[str, any]:
        """
        Benchmark waste performance against industry standards.
        
        Args:
            waste_data: Organization's waste data
            industry_benchmarks: Industry benchmark data
            
        Returns:
            Dictionary with benchmark comparison
        """
        if industry_benchmarks is None:
            # Default industry benchmarks for food service
            industry_benchmarks = {
                'waste_percentage': 5.0,  # 5% of inventory value
                'waste_per_outlet': 1000,  # $1000 per outlet per month
                'expiry_waste_percentage': 40,  # 40% of total waste from expiry
                'controllable_waste_percentage': 70  # 70% of waste is controllable
            }
        
        # Calculate organization metrics
        org_kpis = self.generate_waste_kpis(waste_data)
        
        benchmark_results = {}
        
        # Compare against benchmarks
        for metric, benchmark_value in industry_benchmarks.items():
            if metric in org_kpis:
                org_value = org_kpis[metric]
                performance_ratio = org_value / benchmark_value
                
                if performance_ratio <= 0.8:
                    performance_level = 'Excellent'
                elif performance_ratio <= 1.0:
                    performance_level = 'Good'
                elif performance_ratio <= 1.2:
                    performance_level = 'Fair'
                else:
                    performance_level = 'Poor'
                
                benchmark_results[metric] = {
                    'organization_value': org_value,
                    'benchmark_value': benchmark_value,
                    'performance_ratio': performance_ratio,
                    'performance_level': performance_level,
                    'improvement_needed': max(0, org_value - benchmark_value)
                }
        
        return benchmark_results


# Utility functions for waste analysis
def simulate_waste_reduction_impact(current_waste_data: pd.DataFrame,
                                   reduction_strategies: List[Dict],
                                   simulation_periods: int = 12) -> pd.DataFrame:
    """
    Simulate the impact of waste reduction strategies over time.
    
    Args:
        current_waste_data: Current waste data
        reduction_strategies: List of strategies to simulate
        simulation_periods: Number of periods to simulate
        
    Returns:
        DataFrame with simulated waste reduction over time
    """
    baseline_waste = current_waste_data['Waste_Value'].sum()
    
    # Calculate combined reduction rate
    combined_reduction = 0
    for strategy in reduction_strategies:
        strategy_reduction = strategy['reduction_potential'] * strategy['success_rate']
        combined_reduction += strategy_reduction * 0.8  # Account for diminishing returns
    
    combined_reduction = min(combined_reduction, 0.80)  # Cap at 80% reduction
    
    # Simulate gradual implementation
    simulation_data = []
    for period in range(simulation_periods):
        # Gradual implementation curve (sigmoid-like)
        implementation_progress = 1 / (1 + np.exp(-0.5 * (period - 6)))
        current_reduction = combined_reduction * implementation_progress
        
        period_waste = baseline_waste * (1 - current_reduction)
        period_savings = baseline_waste - period_waste
        
        simulation_data.append({
            'Period': period + 1,
            'Baseline_Waste': baseline_waste,
            'Projected_Waste': period_waste,
            'Period_Savings': period_savings,
            'Cumulative_Savings': sum([row['Period_Savings'] for row in simulation_data]) + period_savings,
            'Reduction_Percentage': current_reduction * 100
        })
    
    return pd.DataFrame(simulation_data)


def calculate_waste_carbon_footprint(waste_data: pd.DataFrame,
                                    carbon_factors: Dict = None) -> Dict[str, float]:
    """
    Calculate carbon footprint of food waste.
    
    Args:
        waste_data: Waste data with categories
        carbon_factors: Carbon emission factors by category (kg CO2 per kg waste)
        
    Returns:
        Dictionary with carbon footprint analysis
    """
    if carbon_factors is None:
        # Default carbon factors (kg CO2 per kg food waste)
        carbon_factors = {
            'Meat': 25.0,
            'Dairy': 8.5,
            'Vegetables': 2.1,
            'Fruits': 1.8,
            'Grains': 1.4,
            'Beverages': 3.2
        }
    
    carbon_footprint = {}
    total_emissions = 0
    
    for category in waste_data['Category'].unique():
        category_waste = waste_data[waste_data['Category'] == category]
        waste_quantity = category_waste['Waste_Quantity'].sum()
        
        carbon_factor = carbon_factors.get(category, 2.0)  # Default factor
        category_emissions = waste_quantity * carbon_factor
        
        carbon_footprint[category] = {
            'waste_quantity_kg': waste_quantity,
            'carbon_factor': carbon_factor,
            'emissions_kg_co2': category_emissions
        }
        
        total_emissions += category_emissions
    
    carbon_footprint['total_emissions_kg_co2'] = total_emissions
    carbon_footprint['total_emissions_tonnes_co2'] = total_emissions / 1000
    
    return carbon_footprint


def generate_waste_alerts(inventory_data: pd.DataFrame,
                         waste_thresholds: Dict = None) -> List[Dict]:
    """
    Generate automated waste alerts based on inventory conditions.
    
    Args:
        inventory_data: Current inventory data
        waste_thresholds: Thresholds for generating alerts
        
    Returns:
        List of alert dictionaries
    """
    if waste_thresholds is None:
        waste_thresholds = {
            'critical_expiry_days': 1,
            'urgent_expiry_days': 3,
            'high_stock_multiplier': 3.0,
            'high_value_threshold': 5000
        }
    
    alerts = []
    current_time = datetime.now()
    
    for _, item in inventory_data.iterrows():
        # Expiry alerts
        expiry_date = pd.to_datetime(item['Expiry_Date'])
        days_until_expiry = (expiry_date - current_time).days
        
        if days_until_expiry <= waste_thresholds['critical_expiry_days']:
            alerts.append({
                'type': 'Critical Expiry',
                'item': item['Item_Name'],
                'outlet': item['Outlet'],
                'urgency': 'Critical',
                'message': f"Item expires in {days_until_expiry} days",
                'recommended_action': 'Use immediately or dispose',
                'potential_loss': item['Current_Stock'] * item['Unit_Cost']
            })
        elif days_until_expiry <= waste_thresholds['urgent_expiry_days']:
            alerts.append({
                'type': 'Urgent Expiry',
                'item': item['Item_Name'],
                'outlet': item['Outlet'],
                'urgency': 'High',
                'message': f"Item expires in {days_until_expiry} days",
                'recommended_action': 'Prioritize usage or discount',
                'potential_loss': item['Current_Stock'] * item['Unit_Cost']
            })
        
        # High stock alerts
        if 'Reorder_Level' in item and item['Current_Stock'] > item['Reorder_Level'] * waste_thresholds['high_stock_multiplier']:
            alerts.append({
                'type': 'Overstock',
                'item': item['Item_Name'],
                'outlet': item['Outlet'],
                'urgency': 'Medium',
                'message': f"Stock level {item['Current_Stock']} exceeds normal by {waste_thresholds['high_stock_multiplier']}x",
                'recommended_action': 'Reduce ordering or promote usage',
                'potential_loss': (item['Current_Stock'] - item['Reorder_Level']) * item['Unit_Cost']
            })
        
        # High value at risk alerts
        item_value = item['Current_Stock'] * item['Unit_Cost']
        if item_value > waste_thresholds['high_value_threshold'] and days_until_expiry <= 7:
            alerts.append({
                'type': 'High Value at Risk',
                'item': item['Item_Name'],
                'outlet': item['Outlet'],
                'urgency': 'High',
                'message': f"High value item (₹{item_value:,.0f}) at risk",
                'recommended_action': 'Immediate attention required',
                'potential_loss': item_value
            })
    
    # Sort alerts by urgency and potential loss
    urgency_order = {'Critical': 3, 'High': 2, 'Medium': 1, 'Low': 0}
    alerts.sort(key=lambda x: (urgency_order.get(x['urgency'], 0), x['potential_loss']), reverse=True)
    
    return alerts

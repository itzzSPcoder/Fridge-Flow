"""
Database models and initialization for Food Inventory Management System
"""

import os
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.sql import func
import pandas as pd
from datetime import datetime

# Database configuration with fallback
DATABASE_URL = os.environ.get('DATABASE_URL')
if not DATABASE_URL:
    # Fallback to SQLite for development
    DATABASE_URL = 'sqlite:///./food_inventory.db'
    print("⚠️  DATABASE_URL not found, using SQLite fallback")

try:
    engine = create_engine(DATABASE_URL)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
except Exception as e:
    print(f"❌ Database connection error: {e}")
    raise

Base = declarative_base()


class Outlet(Base):
    """University outlets (cafeterias, dining halls, etc.)"""
    __tablename__ = "outlets"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    location = Column(String, nullable=False)
    manager_name = Column(String)
    contact_email = Column(String)
    capacity = Column(Integer)
    created_at = Column(DateTime, server_default=func.now())
    
    # Relationships
    inventory_items = relationship("InventoryItem", back_populates="outlet")
    suppliers = relationship("Supplier", secondary="outlet_suppliers", back_populates="outlets")


class Category(Base):
    """Food categories"""
    __tablename__ = "categories"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    description = Column(Text)
    default_holding_cost_rate = Column(Float, default=0.2)
    created_at = Column(DateTime, server_default=func.now())
    
    # Relationships
    inventory_items = relationship("InventoryItem", back_populates="category")


class Supplier(Base):
    """Suppliers and vendors"""
    __tablename__ = "suppliers"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    contact_person = Column(String)
    email = Column(String)
    phone = Column(String)
    address = Column(Text)
    rating = Column(Float, default=5.0)
    lead_time_days = Column(Integer, default=7)
    created_at = Column(DateTime, server_default=func.now())
    
    # Relationships
    outlets = relationship("Outlet", secondary="outlet_suppliers", back_populates="suppliers")
    inventory_items = relationship("InventoryItem", back_populates="supplier")
    purchase_orders = relationship("PurchaseOrder", back_populates="supplier")


# Association table for many-to-many relationship between Outlets and Suppliers
from sqlalchemy import Table
outlet_suppliers = Table('outlet_suppliers', Base.metadata,
    Column('outlet_id', Integer, ForeignKey('outlets.id'), primary_key=True),
    Column('supplier_id', Integer, ForeignKey('suppliers.id'), primary_key=True)
)


class InventoryItem(Base):
    """Individual inventory items"""
    __tablename__ = "inventory_items"
    
    id = Column(Integer, primary_key=True, index=True)
    item_id = Column(String, unique=True, index=True, nullable=False)
    name = Column(String, nullable=False, index=True)
    description = Column(Text)
    
    # Foreign keys
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=False)
    outlet_id = Column(Integer, ForeignKey("outlets.id"), nullable=False)
    supplier_id = Column(Integer, ForeignKey("suppliers.id"), nullable=False)
    
    # Stock information
    current_stock = Column(Float, nullable=False, default=0.0)
    reorder_level = Column(Float, nullable=False)
    max_stock_level = Column(Float)
    unit_cost = Column(Float, nullable=False)
    selling_price = Column(Float)
    
    # Item characteristics
    item_type = Column(String, nullable=False)  # 'Packaged' or 'Raw'
    barcode = Column(String, unique=True)
    storage_location = Column(String)
    expiry_date = Column(DateTime)
    
    # Consumption and cost data
    daily_consumption = Column(Float, default=0.0)
    holding_cost_rate = Column(Float, default=0.2)
    
    # Timestamps
    created_at = Column(DateTime, server_default=func.now())
    last_updated = Column(DateTime, server_default=func.now(), onupdate=func.now())
    
    # Relationships
    category = relationship("Category", back_populates="inventory_items")
    outlet = relationship("Outlet", back_populates="inventory_items")
    supplier = relationship("Supplier", back_populates="inventory_items")
    
    stock_movements = relationship("StockMovement", back_populates="inventory_item")
    waste_records = relationship("WasteRecord", back_populates="inventory_item")
    consumption_history = relationship("ConsumptionHistory", back_populates="inventory_item")


class StockMovement(Base):
    """Track all stock movements (in/out)"""
    __tablename__ = "stock_movements"
    
    id = Column(Integer, primary_key=True, index=True)
    inventory_item_id = Column(Integer, ForeignKey("inventory_items.id"), nullable=False)
    
    movement_type = Column(String, nullable=False)  # 'IN', 'OUT', 'ADJUSTMENT', 'WASTE'
    quantity = Column(Float, nullable=False)
    unit_cost = Column(Float)
    reference_number = Column(String)  # PO number, invoice number, etc.
    reason = Column(String)
    
    timestamp = Column(DateTime, server_default=func.now())
    created_by = Column(String)  # User who made the entry
    
    # Relationships
    inventory_item = relationship("InventoryItem", back_populates="stock_movements")


class WasteRecord(Base):
    """Food waste tracking"""
    __tablename__ = "waste_records"
    
    id = Column(Integer, primary_key=True, index=True)
    inventory_item_id = Column(Integer, ForeignKey("inventory_items.id"), nullable=False)
    
    waste_quantity = Column(Float, nullable=False)
    waste_value = Column(Float, nullable=False)
    waste_reason = Column(String, nullable=False)  # 'Expiry', 'Spoilage', 'Damage', etc.
    
    date_recorded = Column(DateTime, server_default=func.now())
    notes = Column(Text)
    
    # Relationships
    inventory_item = relationship("InventoryItem", back_populates="waste_records")


class ConsumptionHistory(Base):
    """Daily consumption tracking"""
    __tablename__ = "consumption_history"
    
    id = Column(Integer, primary_key=True, index=True)
    inventory_item_id = Column(Integer, ForeignKey("inventory_items.id"), nullable=False)
    
    consumption_date = Column(DateTime, nullable=False, index=True)
    quantity_consumed = Column(Float, nullable=False)
    sales_value = Column(Float)
    
    # Context information
    day_of_week = Column(Integer)  # 0-6
    is_weekend = Column(Boolean, default=False)
    is_holiday = Column(Boolean, default=False)
    special_event = Column(String)  # Event name if applicable
    
    # Relationships
    inventory_item = relationship("InventoryItem", back_populates="consumption_history")


class PurchaseOrder(Base):
    """Purchase orders for procurement"""
    __tablename__ = "purchase_orders"
    
    id = Column(Integer, primary_key=True, index=True)
    po_number = Column(String, unique=True, nullable=False, index=True)
    supplier_id = Column(Integer, ForeignKey("suppliers.id"), nullable=False)
    
    status = Column(String, default='PENDING')  # PENDING, APPROVED, SENT, RECEIVED, CANCELLED
    order_date = Column(DateTime, server_default=func.now())
    expected_delivery_date = Column(DateTime)
    actual_delivery_date = Column(DateTime)
    
    total_amount = Column(Float, default=0.0)
    notes = Column(Text)
    
    # Auto-generation flags
    is_auto_generated = Column(Boolean, default=False)
    auto_generation_reason = Column(String)  # 'EOQ_REORDER', 'LOW_STOCK_ALERT', etc.
    
    # Relationships
    supplier = relationship("Supplier", back_populates="purchase_orders")
    po_items = relationship("PurchaseOrderItem", back_populates="purchase_order")


class PurchaseOrderItem(Base):
    """Items in a purchase order"""
    __tablename__ = "purchase_order_items"
    
    id = Column(Integer, primary_key=True, index=True)
    purchase_order_id = Column(Integer, ForeignKey("purchase_orders.id"), nullable=False)
    inventory_item_id = Column(Integer, ForeignKey("inventory_items.id"), nullable=False)
    
    quantity_ordered = Column(Float, nullable=False)
    unit_price = Column(Float, nullable=False)
    total_price = Column(Float, nullable=False)
    
    quantity_received = Column(Float, default=0.0)
    status = Column(String, default='PENDING')  # PENDING, PARTIAL, COMPLETE, CANCELLED
    
    # Relationships
    purchase_order = relationship("PurchaseOrder", back_populates="po_items")
    inventory_item = relationship("InventoryItem")


class UserPreferences(Base):
    """User preferences and settings"""
    __tablename__ = "user_preferences"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, unique=True, nullable=False)  # Can be session ID or user ID
    
    # Dashboard preferences
    default_outlets = Column(Text)  # JSON array of outlet IDs
    default_categories = Column(Text)  # JSON array of category IDs
    preferred_charts = Column(Text)  # JSON array of chart types
    
    # Notification preferences
    low_stock_alerts = Column(Boolean, default=True)
    expiry_alerts = Column(Boolean, default=True)
    waste_alerts = Column(Boolean, default=True)
    
    # System preferences
    date_format = Column(String, default='YYYY-MM-DD')
    currency_symbol = Column(String, default='₹')
    
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class ForecastModel(Base):
    """Store trained forecasting models and their parameters"""
    __tablename__ = "forecast_models"
    
    id = Column(Integer, primary_key=True, index=True)
    inventory_item_id = Column(Integer, ForeignKey("inventory_items.id"), nullable=False)
    
    model_name = Column(String, nullable=False)  # 'linear', 'polynomial', 'random_forest', etc.
    model_parameters = Column(Text)  # JSON serialized model parameters
    performance_metrics = Column(Text)  # JSON with MAE, RMSE, R2, etc.
    
    training_data_start = Column(DateTime)
    training_data_end = Column(DateTime)
    last_trained = Column(DateTime, server_default=func.now())
    
    is_active = Column(Boolean, default=True)
    
    # Relationships
    inventory_item = relationship("InventoryItem")


def init_database():
    """Initialize database tables"""
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables created successfully")
        return True
    except Exception as e:
        print(f"❌ Error creating database tables: {e}")
        return False


def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def seed_initial_data(force=False):
    """Seed database with initial data"""
    db = SessionLocal()
    
    # Check if data already exists
    if not force and db.query(Category).first():
        print("ℹ️  Database already seeded")
        db.close()
        return True
    
    try:
        # Create default categories
        categories = [
            {"name": "Vegetables", "description": "Fresh and processed vegetables", "default_holding_cost_rate": 0.25},
            {"name": "Fruits", "description": "Fresh and processed fruits", "default_holding_cost_rate": 0.30},
            {"name": "Dairy", "description": "Milk, cheese, yogurt and dairy products", "default_holding_cost_rate": 0.20},
            {"name": "Meat", "description": "Fresh meat and poultry", "default_holding_cost_rate": 0.35},
            {"name": "Grains", "description": "Rice, wheat, cereals and grain products", "default_holding_cost_rate": 0.15},
            {"name": "Beverages", "description": "Drinks, juices and beverages", "default_holding_cost_rate": 0.18}
        ]
        
        for cat_data in categories:
            if not db.query(Category).filter(Category.name == cat_data["name"]).first():
                category = Category(**cat_data)
                db.add(category)
        
        # Create default outlets
        outlets = [
            {"name": "Main Campus", "location": "Central Campus Building", "manager_name": "John Smith", "capacity": 500},
            {"name": "Engineering Block", "location": "Engineering Department", "manager_name": "Sarah Johnson", "capacity": 200},
            {"name": "Medical Campus", "location": "Medical School Building", "manager_name": "Dr. Michael Chen", "capacity": 300},
            {"name": "Hostel A", "location": "Student Housing Block A", "manager_name": "Emily Davis", "capacity": 150},
            {"name": "Hostel B", "location": "Student Housing Block B", "manager_name": "Robert Wilson", "capacity": 150}
        ]
        
        for outlet_data in outlets:
            if not db.query(Outlet).filter(Outlet.name == outlet_data["name"]).first():
                outlet = Outlet(**outlet_data)
                db.add(outlet)
        
        # Create default suppliers
        suppliers = [
            {"name": "Fresh Valley Farms", "contact_person": "Mark Thompson", "email": "mark@freshvalley.com", "rating": 4.5, "lead_time_days": 2},
            {"name": "Metro Food Distributors", "contact_person": "Lisa Anderson", "email": "lisa@metrofood.com", "rating": 4.2, "lead_time_days": 3},
            {"name": "Quality Meats Co.", "contact_person": "James Brown", "email": "james@qualitymeats.com", "rating": 4.7, "lead_time_days": 1},
            {"name": "Dairy Plus", "contact_person": "Anna Martinez", "email": "anna@dairyplus.com", "rating": 4.4, "lead_time_days": 1},
            {"name": "Grain Masters", "contact_person": "Tom Wilson", "email": "tom@grainmasters.com", "rating": 4.3, "lead_time_days": 5}
        ]
        
        for supplier_data in suppliers:
            if not db.query(Supplier).filter(Supplier.name == supplier_data["name"]).first():
                supplier = Supplier(**supplier_data)
                db.add(supplier)
        
        db.commit()
        print("Database seeded with initial data")
        
    except Exception as e:
        print(f"Error seeding database: {e}")
        db.rollback()
    finally:
        db.close()


def migrate_sample_data_to_db(df: pd.DataFrame):
    """Migrate DataFrame sample data to database"""
    db = SessionLocal()
    
    try:
        # Get categories, outlets, and suppliers
        categories = {cat.name: cat.id for cat in db.query(Category).all()}
        outlets = {outlet.name: outlet.id for outlet in db.query(Outlet).all()}
        suppliers = {sup.name: sup.id for sup in db.query(Supplier).all()}
        
        for _, row in df.iterrows():
            # Check if item already exists
            existing_item = db.query(InventoryItem).filter(InventoryItem.item_id == str(row['Item_ID'])).first()
            
            if not existing_item:
                # Get random supplier if not specified
                supplier_name = row.get('Supplier', list(suppliers.keys())[row['Item_ID'] % len(suppliers)])
                
                inventory_item = InventoryItem(
                    item_id=str(row['Item_ID']),
                    name=row['Item_Name'],
                    category_id=categories.get(row['Category'], 1),
                    outlet_id=outlets.get(row['Outlet'], 1),
                    supplier_id=suppliers.get(supplier_name, 1),
                    current_stock=row['Current_Stock'],
                    reorder_level=row['Reorder_Level'],
                    unit_cost=row['Unit_Cost'],
                    item_type=row['Type'],
                    expiry_date=pd.to_datetime(row['Expiry_Date']),
                    daily_consumption=row['Daily_Consumption'],
                    holding_cost_rate=row['Holding_Cost_Rate']
                )
                db.add(inventory_item)
        
        db.commit()
        print(f"Migrated {len(df)} items to database")
        
    except Exception as e:
        print(f"Error migrating data to database: {e}")
        db.rollback()
    finally:
        db.close()


# CRUD Operations
class InventoryRepository:
    """Repository for inventory CRUD operations"""
    
    @staticmethod
    def create_stock_movement(item_id: int, movement_type: str, quantity: float, 
                             unit_cost: float = None, reference: str = None, reason: str = None):
        """Create a stock movement record"""
        db = SessionLocal()
        try:
            movement = StockMovement(
                inventory_item_id=item_id,
                movement_type=movement_type,
                quantity=quantity,
                unit_cost=unit_cost,
                reference_number=reference,
                reason=reason
            )
            db.add(movement)
            db.commit()
            return movement
        except Exception as e:
            db.rollback()
            raise e
        finally:
            db.close()
    
    @staticmethod
    def create_waste_record(item_id: int, waste_quantity: float, waste_value: float, 
                           waste_reason: str, notes: str = None):
        """Create a waste record"""
        db = SessionLocal()
        try:
            waste_record = WasteRecord(
                inventory_item_id=item_id,
                waste_quantity=waste_quantity,
                waste_value=waste_value,
                waste_reason=waste_reason,
                notes=notes
            )
            db.add(waste_record)
            db.commit()
            return waste_record
        except Exception as e:
            db.rollback()
            raise e
        finally:
            db.close()
    
    @staticmethod
    def update_inventory_item(item_id: str, **kwargs):
        """Update an inventory item"""
        db = SessionLocal()
        try:
            item = db.query(InventoryItem).filter(InventoryItem.item_id == item_id).first()
            if item:
                for key, value in kwargs.items():
                    if hasattr(item, key):
                        setattr(item, key, value)
                item.last_updated = datetime.now()
                db.commit()
                return item
            return None
        except Exception as e:
            db.rollback()
            raise e
        finally:
            db.close()
    
    @staticmethod
    def save_user_preferences(user_id: str, preferences: dict):
        """Save or update user preferences"""
        db = SessionLocal()
        try:
            user_pref = db.query(UserPreferences).filter(UserPreferences.user_id == user_id).first()
            if user_pref:
                # Update existing
                for key, value in preferences.items():
                    if hasattr(user_pref, key):
                        setattr(user_pref, key, value)
                user_pref.updated_at = datetime.now()
            else:
                # Create new
                user_pref = UserPreferences(user_id=user_id, **preferences)
                db.add(user_pref)
            
            db.commit()
            return user_pref
        except Exception as e:
            db.rollback()
            raise e
        finally:
            db.close()


def ensure_database_ready():
    """Ensure database is initialized and seeded"""
    try:
        # Test database connection
        db = SessionLocal()
        db.execute('SELECT 1')
        db.close()
        
        # Initialize tables if needed
        init_database()
        
        # Seed initial data if needed
        seed_initial_data()
        
        return True
    except Exception as e:
        print(f"❌ Database setup failed: {e}")
        return False


if __name__ == "__main__":
    # Initialize database
    if ensure_database_ready():
        print("✅ Database initialization complete")
    else:
        print("❌ Database initialization failed")
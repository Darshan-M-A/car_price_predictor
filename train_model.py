import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

car = pd.read_csv('data/quikr_car.csv')

car = car[car['Price'] != 'Ask For Price']
car = car[car['Price'].notna()]
car['Price'] = car['Price'].astype(str).str.replace(',', '')
car = car[car['Price'].str.isnumeric()]
car['Price'] = car['Price'].astype(int)
car = car[car['kms_driven'].notna()]
car['kms_driven'] = car['kms_driven'].astype(str).str.split().str.get(0).str.replace(',', '')
car = car[car['kms_driven'].str.isnumeric()]
car['kms_driven'] = car['kms_driven'].astype(int)
car = car[car['year'].notna()]
car['year'] = car['year'].astype(str)
car = car[car['year'].str.isnumeric()]
car['year'] = car['year'].astype(int)
car = car[(car['year'] >= 1990) & (car['year'] <= 2026)]
car = car[car['fuel_type'].notna()]
car = car[(car['Price'] >= 50000) & (car['Price'] <= 5000000)]
car = car[car['kms_driven'] <= 500000]
car = car.reset_index(drop=True)

current_year = 2025
car['car_age'] = current_year - car['year']
def categorize_age(age):
    return ['New','Semi_New','Used','Old'][min(int(age/4.1),3)]
car['age_category'] = car['car_age'].apply(categorize_age)
def categorize_mileage(kms):
    return ['Low','Medium','High','Very_High'][min(int(kms/40001),3)]
car['mileage_category'] = car['kms_driven'].apply(categorize_mileage)
luxury_brands = ['Mercedes-Benz', 'BMW', 'Audi', 'Jaguar', 'Volvo', 'Land', 'Porsche']
premium_brands = ['Honda', 'Toyota', 'Skoda', 'Volkswagen', 'Nissan', 'Ford']
economy_brands = ['Maruti', 'Hyundai', 'Tata', 'Mahindra', 'Datsun']
def brand_category(company):
    company_str = str(company).title()
    if any(lux in company_str for lux in luxury_brands): return 'Luxury'
    elif any(prem in company_str for prem in premium_brands): return 'Premium'
    elif any(eco in company_str for eco in economy_brands): return 'Economy'
    else: return 'Other'
car['brand_category'] = car['company'].apply(brand_category)
car['price_per_year'] = car['Price'] / (car['car_age'] + 1)
car['usage_intensity'] = car['kms_driven'] / (car['car_age'] + 1)

feature_cols = ['name', 'company', 'car_age', 'kms_driven', 'fuel_type',
                'age_category', 'mileage_category', 'brand_category',
                'price_per_year', 'usage_intensity']
X = car[feature_cols]
y = car['Price']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb

cat_features = ['name', 'company', 'fuel_type', 'age_category', 'mileage_category', 'brand_category']
num_features = ['car_age', 'kms_driven', 'price_per_year', 'usage_intensity']

preprocessor = ColumnTransformer([
    ('num', RobustScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
])

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('xgb', xgb.XGBRegressor(
        n_estimators=60,
        max_depth=5,
        learning_rate=0.07,
        random_state=42,
        objective='reg:squarederror',
        n_jobs=-1
    ))
])


model_pipeline.fit(X_train, y_train)


from sklearn.metrics import r2_score, mean_absolute_error
y_pred = model_pipeline.predict(X_test)
print(f"Test R² score: {r2_score(y_test, y_pred):.4f}")
print(f"Test MAE: ₹{mean_absolute_error(y_test, y_pred):,.0f}")

import joblib
joblib.dump(model_pipeline, 'fast_car_price_model.joblib')
print("Model saved as fast_car_price_model.joblib")
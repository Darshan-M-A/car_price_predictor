import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')


car = pd.read_csv('data/quikr_car.csv')

try:
    model_pipeline = joblib.load('fast_car_price_model.joblib')
except Exception as e:
    st.warning('Model file not found: Train and save the model first!')


companies = sorted(car['company'].dropna().unique())
models = sorted(car['name'].dropna().unique())
years = sorted(car['year'].dropna().astype(str).unique())
fuel_types = sorted(car['fuel_type'].dropna().unique())

st.title("Car Price Predictor")
st.write("This app predicts the price of a car you want to sell. Try filling the details below:")

company = st.selectbox('Select the company:', companies)
model = st.selectbox('Select the model:', models)
year = st.selectbox('Select Year of Purchase:', years)
fuel_type = st.selectbox('Select the Fuel Type:', fuel_types)
kms = st.number_input('Enter the Number of Kilometres the car has travelled:', min_value=0, value=10000, step=100)

if st.button("Predict Price"):
   
    year_int = int(year)
    car_age = 2025 - year_int

    def categorize_age(age): return ['New','Semi_New','Used','Old'][min(int(age/4.1),3)]
    age_category = categorize_age(car_age)

    def categorize_mileage(kms): return ['Low','Medium','High','Very_High'][min(int(kms/40001),3)]
    mileage_category = categorize_mileage(kms)

    luxury_brands = ['Mercedes-Benz', 'BMW', 'Audi', 'Jaguar', 'Volvo', 'Land', 'Porsche']
    premium_brands = ['Honda', 'Toyota', 'Skoda', 'Volkswagen', 'Nissan', 'Ford']
    economy_brands = ['Maruti', 'Hyundai', 'Tata', 'Mahindra', 'Datsun']
    def brand_category_func(company):
        company_str = str(company).title()
        if any(lux in company_str for lux in luxury_brands): return 'Luxury'
        elif any(prem in company_str for prem in premium_brands): return 'Premium'
        elif any(eco in company_str for eco in economy_brands): return 'Economy'
        else: return 'Other'
    brand_category = brand_category_func(company)
    
    
    dummy_price = 100000  
    price_per_year = dummy_price/(car_age + 1)
    usage_intensity = kms/(car_age + 1)
    
    X_pred = pd.DataFrame([{
        'name': model,
        'company': company,
        'car_age': car_age,
        'kms_driven': kms,
        'fuel_type': fuel_type,
        'age_category': age_category,
        'mileage_category': mileage_category,
        'brand_category': brand_category,
        'price_per_year': price_per_year,
        'usage_intensity': usage_intensity
    }])
    
    
    try:
        pred = model_pipeline.predict(X_pred)[0]
        st.success(f"Prediction: ₹{pred:,.2f}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
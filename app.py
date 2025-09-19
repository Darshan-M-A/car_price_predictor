from flask import Flask, request, render_template, jsonify
import pandas as pd
import joblib
import numpy as np
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)


try:
    model_pipeline = joblib.load('fast_car_price_model.joblib')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model_pipeline = None


df = pd.read_csv('data/quikr_car.csv')


valid_companies = ['Audi', 'BMW', 'Chevrolet', 'Datsun', 'Fiat', 'Force', 'Ford', 
                  'Honda', 'Hyundai', 'Jaguar', 'Jeep', 'Land', 'Mahindra', 
                  'Maruti', 'Mercedes', 'Mini', 'Mitsubishi', 'Nissan', 'Renault', 
                  'Skoda', 'Tata', 'Toyota', 'Volkswagen', 'Volvo']

df_clean = df[df['company'].isin(valid_companies)]
df_clean = df_clean[df_clean['Price'] != 'Ask For Price']
df_clean = df_clean[df_clean['Price'].notna()]


companies = sorted(df_clean['company'].unique())
models = sorted(df_clean['name'].dropna().unique())
fuel_types = ['Petrol', 'Diesel', 'LPG']
years = list(range(1990, 2026))

@app.route('/')
def home():
    return render_template('index.html', 
                         companies=companies, 
                         models=models[:50],
                         fuel_types=fuel_types,
                         years=sorted(years, reverse=True))

@app.route('/get_models', methods=['POST'])
def get_models():
    """Get models for selected company via AJAX"""
    company = request.form.get('company', '')
    if company:
        company_models = sorted(df_clean[df_clean['company'] == company]['name'].dropna().unique())
        return jsonify(company_models[:100]) 
    return jsonify([])

@app.route('/predict', methods=['POST'])
def predict():
    try:
  
        company = request.form.get('company', '').strip()
        model_name = request.form.get('model', '').strip()
        year = int(request.form.get('year', 0))
        kms_driven = int(request.form.get('kms_driven', 0))
        fuel_type = request.form.get('fuel_type', '').strip()
        
        if not all([company, model_name, year, kms_driven, fuel_type]):
            return render_template('result.html', 
                                 prediction="Please fill all fields",
                                 company=company, model=model_name, 
                                 year=year, kms=kms_driven, fuel=fuel_type)
        
        car_age = 2025 - year
        
        def categorize_age(age):
            return ['New','Semi_New','Used','Old'][min(int(age/4.1),3)]
        
        age_category = categorize_age(car_age)
        
        def categorize_mileage(kms):
            return ['Low','Medium','High','Very_High'][min(int(kms/40001),3)]
        
        mileage_category = categorize_mileage(kms_driven)
        
        luxury_brands = ['Mercedes-Benz', 'BMW', 'Audi', 'Jaguar', 'Volvo', 'Land', 'Porsche']
        premium_brands = ['Honda', 'Toyota', 'Skoda', 'Volkswagen', 'Nissan', 'Ford']
        economy_brands = ['Maruti', 'Hyundai', 'Tata', 'Mahindra', 'Datsun']
        
        def brand_category_func(company):
            company_str = str(company).title()
            if any(lux in company_str for lux in luxury_brands): 
                return 'Luxury'
            elif any(prem in company_str for prem in premium_brands): 
                return 'Premium'
            elif any(eco in company_str for eco in economy_brands): 
                return 'Economy'
            else: 
                return 'Other'
        
        brand_category = brand_category_func(company)
        
        dummy_price = 100000 
        price_per_year = dummy_price / (car_age + 1)
        usage_intensity = kms_driven / (car_age + 1)

        X_pred = pd.DataFrame([{
            'name': model_name,
            'company': company, 
            'car_age': car_age,
            'kms_driven': kms_driven,
            'fuel_type': fuel_type,
            'age_category': age_category,
            'mileage_category': mileage_category,
            'brand_category': brand_category,
            'price_per_year': price_per_year,
            'usage_intensity': usage_intensity
        }])
        

        if model_pipeline:
            prediction = model_pipeline.predict(X_pred)[0]
            prediction_formatted = f"₹{prediction:,.0f}"
        else:
            prediction_formatted = "Model not available"
            
        return render_template('result.html', 
                             prediction=prediction_formatted,
                             company=company,
                             model=model_name,
                             year=year,
                             kms=kms_driven,
                             fuel=fuel_type)
    
    except Exception as e:
        return render_template('result.html', 
                             prediction=f"Error: {str(e)}")

if __name__ == "__main__":
    print("Car Price Predictor AI Starting...")
    print(f"Dataset loaded: {len(df)} rows")
    print(f"Available companies: {len(companies)}")
    print(f"Available models: {len(models)}")
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
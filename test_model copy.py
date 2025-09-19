import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

print(" Testing Car Price Predictor...")

try:
    model = joblib.load('fast_car_price_model.joblib')
    print(" Model loaded successfully")
except Exception as e:
    print(f" Model loading failed: {e}")
    exit(1)

try:
    df = pd.read_csv('data/quikr_car.csv')
    print(f" Dataset loaded: {len(df)} rows")
except Exception as e:
    print(f" Dataset loading failed: {e}")
    exit(1)

def predict_car_price(company, model_name, year, kms_driven, fuel_type):
    """Test prediction function"""
    
    car_age = 2025 - year
    
    def categorize_age(age):
        return ['New','Semi_New','Used','Old'][min(int(age/4.1),3)]
    
    def categorize_mileage(kms):
        return ['Low','Medium','High','Very_High'][min(int(kms/40001),3)]
    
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
    
    age_category = categorize_age(car_age)
    mileage_category = categorize_mileage(kms_driven)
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
    
    prediction = model.predict(X_pred)[0]
    return prediction


test_cases = [
    ("Maruti", "Maruti Suzuki Swift", 2018, 30000, "Petrol"),
    ("Honda", "Honda City", 2015, 50000, "Petrol"),
    ("BMW", "BMW 3 Series", 2012, 60000, "Petrol"),
]

print("\n Sample Predictions:")
for company, model_name, year, kms, fuel in test_cases:
    try:
        price = predict_car_price(company, model_name, year, kms, fuel)
        print(f"  {company} {model_name} ({year}): ₹{price:,.0f}")
    except Exception as e:
        print(f" Prediction failed for {company} {model_name}: {e}")

print("\n All tests completed!")
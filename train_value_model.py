import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.preprocessing import LabelEncoder

# Load and prepare data
dataset = pd.read_csv('./datasets/players.csv')

# Convert DOB to age
dataset['date_of_birth'] = pd.to_datetime(dataset['date_of_birth'])

def age_at_date(birth_date, season_year):
    if pd.isna(birth_date) or pd.isna(season_year):
        return np.nan
    reference_date = datetime(int(season_year), 7, 1)
    age = reference_date.year - birth_date.year
    if (reference_date.month, reference_date.day) < (birth_date.month, birth_date.day):
        age -= 1
    return age

dataset['age'] = dataset.apply(
    lambda row: age_at_date(row['date_of_birth'], row['last_season']),
    axis=1
)

# League mapping
league_mapping = {
    'IT1': 'Italian League', 'FR1': 'French League', 'SER1': 'Serbian League',
    'ES1': 'Spanish League', 'NL1': 'Dutch League', 'RU1': 'Russian League',
    'TR1': 'Turkish League', 'GB1': 'British League', 'BE1': 'Belgian League',
    'MLS1': 'American League', 'SA1': 'Saudi League', 'ARG1': 'Argentinian League',
    'MEX1': 'Mexican League', 'COL1': 'Colombian League', 'KR1': 'South Korean League',
    'BRA1': 'Brazilian League', 'GR1': 'German League', 'PO1': 'Polish League'
}

dataset = dataset.dropna(subset=['current_club_domestic_competition_id'])
dataset['league_renamed'] = dataset['current_club_domestic_competition_id'].map(league_mapping)
dataset = dataset.dropna(subset=['league_renamed'])
dataset = dataset.drop(columns=['current_club_domestic_competition_id'])
dataset = dataset[dataset['age'] < 40]
dataset = dataset.dropna(subset=['foot', 'market_value_in_eur', 'international_caps', 'height_in_cm'])

# Remove outliers
upper_bound = dataset['market_value_in_eur'].quantile(0.99)
dataset = dataset[dataset['market_value_in_eur'] <= upper_bound]

# Log transform target
dataset['market_value_log'] = np.log1p(dataset['market_value_in_eur'])

# Feature engineering
dataset['caps_per_year'] = dataset['international_caps'] / (dataset['age'] - 17 + 0.1)
dataset['height_squared'] = dataset['height_in_cm'] ** 2
dataset['age_squared'] = dataset['age'] ** 2
dataset['height_age_interaction'] = dataset['height_in_cm'] * dataset['age']

# Prepare features
feature_cols = [
    'age', 'height_in_cm', 'international_caps', 'caps_per_year',
    'height_squared', 'age_squared', 'height_age_interaction',
    'position', 'foot', 'league_renamed'
]

X = dataset[feature_cols]
y = dataset['market_value_log']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train CatBoost model
categorical_features = ['position', 'foot', 'league_renamed']

model = CatBoostRegressor(
    iterations=500,
    depth=6,
    learning_rate=0.05,
    cat_features=categorical_features,
    random_seed=42,
    verbose=False
)

model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'catboost_price_predictor.pkl')

# Save label encoders for reference
label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    le.fit(dataset[col].astype(str))
    label_encoders[col] = le

joblib.dump(label_encoders, 'label_encoders.pkl')

print("✅ Value model trained and saved successfully!")
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor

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
    'IT1': 'Italian_League', 'FR1': 'French_League', 'SER1': 'Serbian_League',
    'ES1': 'Spanish_League', 'NL1': 'Dutch_League', 'RU1': 'Russian_League',
    'TR1': 'Turkish_League', 'GB1': 'British_League', 'BE1': 'Belgian_League',
    'MLS1': 'American_League', 'SA1': 'Saudi_League', 'ARG1': 'Argentinian_League',
    'MEX1': 'Mexican_League', 'COL1': 'Colombian_League', 'KR1': 'South_Korean_League',
    'BRA1': 'Brazilian_League', 'GR1': 'German_League', 'PO1': 'Polish_League'
}

dataset = dataset.dropna(subset=['current_club_domestic_competition_id'])
dataset['league_renamed'] = dataset['current_club_domestic_competition_id'].map(league_mapping)
dataset = dataset.dropna(subset=['league_renamed'])
dataset = dataset.drop(columns=['current_club_domestic_competition_id'])
dataset = dataset[dataset['age'] < 30]
dataset = dataset.dropna(subset=['foot', 'international_caps', 'height_in_cm'])

# Filter players with at least 1 cap
dataset = dataset[dataset['international_caps'] >= 1]

print(f"Training data shape: {dataset.shape}")

# Prepare features
X = dataset[['height_in_cm', 'age', 'position', 'foot', 'league_renamed']]
y = dataset['international_caps']

# Log transform target
y_log = np.log1p(y)

# Create preprocessor
categorical_cols = ['position', 'foot', 'league_renamed']
numerical_cols = ['height_in_cm', 'age']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)
X_train_processed = preprocessor.fit_transform(X_train)

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_processed, y_train)

# Save model and preprocessor
joblib.dump(model, 'national_team_scout_model.pkl')
joblib.dump(preprocessor, 'scout_preprocessor.pkl')

# Save percentile thresholds
y_all_log = preprocessor.transform(X)
y_all_pred_log = model.predict(preprocessor.transform(X))
y_all_pred = np.expm1(y_all_pred_log)
percentile_thresholds = np.percentile(y_all_pred, np.linspace(0, 100, 101))
joblib.dump(percentile_thresholds, 'percentile_thresholds.pkl')

# Save training stats
training_stats = {
    'mean_caps': np.mean(y),
    'median_caps': np.median(y),
    'max_caps': np.max(y),
    'total_players': len(y)
}
joblib.dump(training_stats, 'training_stats.pkl')

print("✅ Caps model trained and saved successfully!")
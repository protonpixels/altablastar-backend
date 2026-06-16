import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.preprocessing import LabelEncoder


class CombinedScoutModel:
    """Combines International Caps Predictor and Market Value Predictor"""

    def __init__(self):
        # Load both models
        self.caps_model = None
        self.value_model = None
        self.preprocessor = None
        self.label_encoders = None
        self.training_stats = None
        self.percentile_thresholds = None

    def _to_native(self, obj):
        """Convert numpy types to Python native types for JSON serialization"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._to_native(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._to_native(item) for item in obj]
        elif isinstance(obj, pd.Series):
            return self._to_native(obj.tolist())
        elif isinstance(obj, pd.DataFrame):
            return self._to_native(obj.to_dict('records'))
        else:
            return obj

    def load_models(self):
        """Load both trained models"""
        try:
            # Load caps prediction model
            self.caps_model = joblib.load('national_team_scout_model.pkl')
            self.preprocessor = joblib.load('scout_preprocessor.pkl')
            self.training_stats = joblib.load('training_stats.pkl')
            self.percentile_thresholds = joblib.load('percentile_thresholds.pkl')

            # Load value prediction model
            self.value_model = joblib.load('catboost_price_predictor.pkl')
            self.label_encoders = joblib.load('label_encoders.pkl')

            print("✅ Both models loaded successfully")
            return True
        except Exception as e:
            print(f"⚠️ Model loading error: {e}")
            return False

    def predict_comprehensive(self, height, age, position, foot, league, international_caps=None):
        """
        Get comprehensive player assessment combining both models
        """
        # 1. Predict international caps potential
        caps_result = self._predict_caps(height, age, position, foot, league)

        # 2. Predict market value
        value_result = self._predict_value(height, age, position, foot, league, international_caps)

        # 3. Calculate combined score
        combined_score = self._calculate_combined_score(caps_result, value_result)

        # 4. Generate comprehensive recommendation
        recommendation = self._generate_recommendation(caps_result, value_result, combined_score)

        result = {
            'player_profile': {
                'height_cm': float(height),
                'age': int(age),
                'position': str(position),
                'foot': str(foot),
                'league': str(league)
            },
            'international_potential': caps_result,
            'market_value': value_result,
            'combined_score': combined_score,
            'recommendation': str(recommendation),
            'scouting_summary': self._generate_summary(caps_result, value_result)
        }

        # Convert all numpy types to native Python types
        return self._to_native(result)

    def _predict_caps(self, height, age, position, foot, league):
        """Predict international caps using the first model"""
        try:
            # Create player data for caps model
            player_data = pd.DataFrame({
                'height_in_cm': [float(height)],
                'age': [int(age)],
                'position': [str(position)],
                'foot': [str(foot)],
                'league_renamed': [str(league)]
            })

            # Preprocess and predict
            player_processed = self.preprocessor.transform(player_data)
            pred_log = self.caps_model.predict(player_processed)[0]
            predicted_caps = np.expm1(pred_log)

            # Calculate percentile
            percentile = np.searchsorted(self.percentile_thresholds, predicted_caps) - 1
            percentile = np.clip(percentile, 0, 100)

            # Convert to native types
            predicted_caps = float(round(predicted_caps, 1))
            percentile = float(round(percentile, 1))

            # Determine tier
            if percentile >= 95:
                tier = "🏆 Elite World-Class"
                tier_desc = "Among the very best in the world"
            elif percentile >= 85:
                tier = "💎 International Star"
                tier_desc = "Top-tier international player"
            elif percentile >= 70:
                tier = "⭐ Key Player"
                tier_desc = "Important first-team player"
            elif percentile >= 50:
                tier = "✅ Solid International"
                tier_desc = "Reliable squad player"
            elif percentile >= 25:
                tier = "🟡 Developing"
                tier_desc = "Shows promise, needs development"
            else:
                tier = "🔴 Fringe Player"
                tier_desc = "May struggle for minutes"

            return {
                'predicted_caps': predicted_caps,
                'percentile': percentile,
                'tier': str(tier),
                'tier_description': str(tier_desc),
                'ranking_text': f"Top {int(100 - percentile)}% of international players"
            }
        except Exception as e:
            return {'error': f"Caps prediction failed: {e}"}

    def _predict_value(self, height, age, position, foot, league, international_caps=None):
        """Predict market value using the second model"""
        try:
            # Prepare features for value model
            international_caps = international_caps or 0

            player_data = pd.DataFrame({
                'age': [int(age)],
                'height_in_cm': [float(height)],
                'international_caps': [int(international_caps)],
                'position': [str(position)],
                'foot': [str(foot)],
                'league_renamed': [str(league)]
            })

            # Add derived features
            player_data['caps_per_year'] = player_data['international_caps'] / (player_data['age'] - 17 + 0.1)
            player_data['height_squared'] = player_data['height_in_cm'] ** 2
            player_data['age_squared'] = player_data['age'] ** 2
            player_data['height_age_interaction'] = player_data['height_in_cm'] * player_data['age']

            # Ensure column order matches training
            feature_order = ['age', 'height_in_cm', 'international_caps', 'caps_per_year',
                             'height_squared', 'age_squared', 'height_age_interaction',
                             'position', 'foot', 'league_renamed']

            player_data = player_data[feature_order]

            # Predict (CatBoost handles categoricals natively)
            pred_log = self.value_model.predict(player_data)[0]
            predicted_value = np.expm1(pred_log)
            predicted_value = float(round(predicted_value))

            # Determine value tier
            if predicted_value >= 50_000_000:
                value_tier = "💰 Superstar"
                value_icon = "👑"
            elif predicted_value >= 20_000_000:
                value_tier = "⭐ Elite"
                value_icon = "🌟"
            elif predicted_value >= 10_000_000:
                value_tier = "📈 High Value"
                value_icon = "📈"
            elif predicted_value >= 5_000_000:
                value_tier = "✅ Established"
                value_icon = "✅"
            elif predicted_value >= 1_000_000:
                value_tier = "🟡 Promising"
                value_icon = "🟡"
            else:
                value_tier = "🔴 Developing"
                value_icon = "🔴"

            return {
                'predicted_value': predicted_value,
                'value_tier': str(value_tier),
                'value_icon': str(value_icon),
                'value_text': f"€{predicted_value:,.0f}"
            }
        except Exception as e:
            return {'error': f"Value prediction failed: {e}"}

    def _calculate_combined_score(self, caps_result, value_result):
        """Calculate a combined scouting score (0-100)"""
        if 'error' in caps_result or 'error' in value_result or caps_result is None or value_result is None:
            return {
                'score': 0,
                'tier': "Unable to calculate",
                'color': "#999999",
                'caps_contribution': 0,
                'value_contribution': 0
            }

        # Weighted average: 60% caps percentile, 40% value percentile
        caps_weight = 0.6
        value_weight = 0.4

        # Convert value to percentile (rough estimate based on typical distribution)
        value = value_result['predicted_value']
        if value >= 50_000_000:
            value_percentile = 98
        elif value >= 30_000_000:
            value_percentile = 90
        elif value >= 15_000_000:
            value_percentile = 80
        elif value >= 8_000_000:
            value_percentile = 65
        elif value >= 4_000_000:
            value_percentile = 45
        elif value >= 1_500_000:
            value_percentile = 25
        else:
            value_percentile = 10

        combined = (caps_result['percentile'] * caps_weight) + (value_percentile * value_weight)

        # Determine combined tier
        if combined >= 85:
            tier = "🏆 Elite Prospect - Priority Scouting Target"
            color = "#FFD700"
        elif combined >= 70:
            tier = "⭐ High-Value Target - Strongly Recommend"
            color = "#9B59B6"
        elif combined >= 50:
            tier = "✅ Solid Prospect - Monitor Progress"
            color = "#3498DB"
        elif combined >= 30:
            tier = "🟡 Developmental - Future Potential"
            color = "#F39C12"
        else:
            tier = "🔴 Low Priority - Further Evaluation Needed"
            color = "#E74C3C"

        return {
            'score': float(round(combined, 1)),
            'tier': str(tier),
            'color': str(color),
            'caps_contribution': float(round(caps_result['percentile'] * caps_weight, 1)),
            'value_contribution': float(round(value_percentile * value_weight, 1))
        }

    def _generate_recommendation(self, caps_result, value_result, combined_score):
        """Generate actionable scouting recommendation"""
        if 'error' in caps_result or 'error' in value_result:
            return "Unable to generate recommendation due to prediction errors."

        caps_potential = caps_result['percentile']
        value = value_result['predicted_value']

        if caps_potential >= 85 and value >= 20_000_000:
            return "🏆 ELITE PROSPECT: Exceptional international potential and high market value. Immediate first-team quality. Priority scouting target for any national team."
        elif caps_potential >= 85 and value < 20_000_000:
            return "⭐ VALUE SIGNING: Elite international potential at reasonable market value. Excellent investment opportunity. Strongly recommend immediate scouting."
        elif caps_potential >= 70 and value >= 15_000_000:
            return "📈 SOLID INVESTMENT: Good international potential with established market value. Worth pursuing for squad depth."
        elif caps_potential >= 70 and value < 15_000_000:
            return "🟢 RISING STAR: Strong international trajectory with undervalued market price. Monitor closely for breakthrough."
        elif caps_potential >= 50:
            return "🔍 DEVELOPMENTAL: Potential squad player. Value likely to increase with more caps. Regular monitoring recommended."
        else:
            return "⏳ LONG-TERM PROJECT: Significant development needed. Low immediate impact but potential future value."

    def _generate_summary(self, caps_result, value_result):
        """Generate a one-line scouting summary"""
        if 'error' in caps_result or 'error' in value_result:
            return "Scouting data unavailable"

        # Get the emoji from tier (first character/emoji)
        tier_parts = caps_result['tier'].split(' ')
        caps_emoji = tier_parts[0] if tier_parts else "⚽"
        value_icon = value_result['value_icon']

        return f"{caps_emoji} {caps_result['tier'].split(' ', 1)[1] if ' ' in caps_result['tier'] else caps_result['tier']} | {value_icon} {value_result['value_tier']}"


# Singleton instance
combined_model = CombinedScoutModel()
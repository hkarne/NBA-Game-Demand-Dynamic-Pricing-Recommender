"""
NBA Game Demand & Dynamic Pricing Recommender
Machine Learning Model Training Module

This module handles:
1. Loading processed data
2. Feature selection and preprocessing
3. Model training and validation
4. Model evaluation and saving
5. Feature importance analysis
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

class NBADemandPredictor:
    def __init__(self, data_path="../data/processed_data.csv"):
        """Initialize the demand predictor."""
        self.data_path = data_path
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.best_model = None
        self.label_encoders = {}
        
    def load_data(self):
        """Load the processed dataset."""
        print("Loading processed data...")
        self.data = pd.read_csv(self.data_path)
        print(f"Data loaded: {len(self.data)} records with {len(self.data.columns)} features")
        
        # Display basic info
        print(f"Target variable range: {self.data['Attendance'].min():,.0f} - {self.data['Attendance'].max():,.0f}")
        print(f"Average attendance: {self.data['Attendance'].mean():,.0f}")
        
    def prepare_features(self):
        """Prepare features for modeling."""
        print("Preparing features...")
        
        # Handle categorical variables (Arena) with label encoding
        categorical_columns = ['Arena']
        for col in categorical_columns:
            if col in self.data.columns:
                le = LabelEncoder()
                self.data[col + '_encoded'] = le.fit_transform(self.data[col].astype(str))
                self.label_encoders[col] = le
                print(f"Encoded {col}: {len(le.classes_)} unique values")
        
        # Define feature columns (exclude target and non-numeric columns)
        feature_columns = [
            'is_weekend',
            'winning_streak', 
            'opponent_star_power',
            'promotion_night',
            'enhanced_rivalry',
            'capacity_utilization',
            'home_win_rate',
            'competitive_game',
            'stadium_age',
            'season_month',
            'day_of_week_num',
            'month_num',
            'V Pop',
            'H Pop', 
            'Playoffs?',
            'Capacity_x',
            'Arena_encoded'
        ]
        
        # Filter to only include columns that exist in the data
        available_features = [col for col in feature_columns if col in self.data.columns]
        print(f"Available features for modeling: {len(available_features)}")
        
        # Prepare feature matrix and target
        self.X = self.data[available_features]
        self.y = self.data['Attendance']
        
        print(f"Feature matrix shape: {self.X.shape}")
        print(f"Target vector shape: {self.y.shape}")
        
        # Check for any missing values
        missing_values = self.X.isnull().sum().sum()
        if missing_values > 0:
            print(f"Warning: {missing_values} missing values found. Filling with median values.")
            self.X = self.X.fillna(self.X.median())
            
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        print(f"Splitting data: {100-test_size*100:.0f}% training, {test_size*100:.0f}% testing")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set: {len(self.X_train)} samples")
        print(f"Testing set: {len(self.X_test)} samples")
        
    def train_random_forest(self):
        """Train Random Forest model."""
        print("Training Random Forest model...")
        
        rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        rf_model.fit(self.X_train, self.y_train)
        self.models['random_forest'] = rf_model
        
        # Evaluate on training set
        train_pred = rf_model.predict(self.X_train)
        train_mae = mean_absolute_error(self.y_train, train_pred)
        train_r2 = r2_score(self.y_train, train_pred)
        
        print(f"Random Forest - Training MAE: {train_mae:,.0f}")
        print(f"Random Forest - Training R²: {train_r2:.3f}")
        
    def train_xgboost(self):
        """Train XGBoost model."""
        print("Training XGBoost model...")
        
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        xgb_model.fit(self.X_train, self.y_train)
        self.models['xgboost'] = xgb_model
        
        # Evaluate on training set
        train_pred = xgb_model.predict(self.X_train)
        train_mae = mean_absolute_error(self.y_train, train_pred)
        train_r2 = r2_score(self.y_train, train_pred)
        
        print(f"XGBoost - Training MAE: {train_mae:,.0f}")
        print(f"XGBoost - Training R²: {train_r2:.3f}")
        
    def evaluate_models(self):
        """Evaluate all trained models and select the best one."""
        print("\n" + "="*60)
        print("MODEL EVALUATION ON TEST SET")
        print("="*60)
        
        best_mae = float('inf')
        best_model_name = None
        
        evaluation_results = {}
        
        for model_name, model in self.models.items():
            # Make predictions
            y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(self.y_test, y_pred)
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(self.y_test, y_pred)
            
            # Calculate percentage error
            mape = np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
            
            evaluation_results[model_name] = {
                'MAE': mae,
                'RMSE': rmse,
                'R²': r2,
                'MAPE': mape
            }
            
            print(f"\n{model_name.upper()} Performance:")
            print(f"  Mean Absolute Error: {mae:,.0f} attendees")
            print(f"  Root Mean Square Error: {rmse:,.0f} attendees")
            print(f"  R² Score: {r2:.3f}")
            print(f"  Mean Absolute Percentage Error: {mape:.1f}%")
            
            # Track best model
            if mae < best_mae:
                best_mae = mae
                best_model_name = model_name
                self.best_model = model
                
        print(f"\n🏆 Best Model: {best_model_name.upper()} (MAE: {best_mae:,.0f})")
        return evaluation_results
        
    def analyze_feature_importance(self):
        """Analyze and display feature importance from the best model."""
        if self.best_model is None:
            print("No best model selected. Run evaluate_models() first.")
            return
            
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*60)
        
        # Get feature importance
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
        else:
            print("Model doesn't support feature importance analysis.")
            return
            
        # Create feature importance dataframe
        feature_importance_df = pd.DataFrame({
            'feature': self.X.columns,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        for i, (_, row) in enumerate(feature_importance_df.head(10).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:<25} {row['importance']:.3f}")
            
        return feature_importance_df
        
    def cross_validate_best_model(self, cv=5):
        """Perform cross-validation on the best model."""
        if self.best_model is None:
            print("No best model selected. Run evaluate_models() first.")
            return
            
        print(f"\nPerforming {cv}-fold cross-validation on best model...")
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            self.best_model, self.X, self.y, 
            cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1
        )
        
        # Convert to positive MAE scores
        cv_mae_scores = -cv_scores
        
        print(f"Cross-validation MAE scores: {cv_mae_scores}")
        print(f"Mean CV MAE: {cv_mae_scores.mean():,.0f} (±{cv_mae_scores.std()*2:,.0f})")
        
        return cv_mae_scores
        
    def generate_prediction_examples(self, n_examples=5):
        """Generate some prediction examples to showcase model performance."""
        if self.best_model is None:
            print("No best model selected. Run evaluate_models() first.")
            return
            
        print("\n" + "="*60)
        print("PREDICTION EXAMPLES")
        print("="*60)
        
        # Get random examples from test set
        sample_indices = np.random.choice(len(self.X_test), n_examples, replace=False)
        
        for i, idx in enumerate(sample_indices, 1):
            actual = self.y_test.iloc[idx]
            predicted = self.best_model.predict(self.X_test.iloc[idx:idx+1])[0]
            error = abs(actual - predicted)
            error_pct = (error / actual) * 100
            
            print(f"\nExample {i}:")
            print(f"  Actual Attendance:    {actual:,.0f}")
            print(f"  Predicted Attendance: {predicted:,.0f}")
            print(f"  Error:                {error:,.0f} ({error_pct:.1f}%)")
            
            # Show some key features for this example
            features = self.X_test.iloc[idx]
            print(f"  Weekend Game:         {'Yes' if features['is_weekend'] else 'No'}")
            print(f"  Winning Streak:       {features['winning_streak']:.0f}")
            print(f"  Promotion Night:      {'Yes' if features['promotion_night'] else 'No'}")
            print(f"  Rivalry Game:         {'Yes' if features['enhanced_rivalry'] else 'No'}")
            
    def save_model(self, model_path="../models/demand_model.pkl"):
        """Save the best model and label encoders."""
        if self.best_model is None:
            print("No best model to save. Run evaluate_models() first.")
            return
            
        print(f"Saving best model to: {model_path}")
        
        # Create model package with everything needed for prediction
        model_package = {
            'model': self.best_model,
            'feature_columns': list(self.X.columns),
            'label_encoders': self.label_encoders,
            'model_type': type(self.best_model).__name__
        }
        
        joblib.dump(model_package, model_path)
        print("Model saved successfully!")
        
    def train_complete_pipeline(self):
        """Execute the complete training pipeline."""
        print("Starting NBA Demand Prediction Model Training...")
        print("="*60)
        
        # Execute all training steps
        self.load_data()
        self.prepare_features()
        self.split_data()
        self.train_random_forest()
        self.train_xgboost()
        evaluation_results = self.evaluate_models()
        feature_importance = self.analyze_feature_importance()
        cv_scores = self.cross_validate_best_model()
        self.generate_prediction_examples()
        self.save_model()
        
        print("\n" + "="*60)
        print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return {
            'evaluation_results': evaluation_results,
            'feature_importance': feature_importance,
            'cv_scores': cv_scores
        }

def main():
    """Main execution function."""
    trainer = NBADemandPredictor()
    results = trainer.train_complete_pipeline()
    return trainer, results

if __name__ == "__main__":
    main()

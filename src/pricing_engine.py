"""
NBA Game Demand & Dynamic Pricing Recommender
Pricing and Revenue Simulation Engine

This module handles:
1. Price elasticity modeling
2. Revenue calculation and optimization
3. Ticket pricing strategies
4. Business scenario analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class PricingEngine:
    def __init__(self, model_path=None):
        """Initialize the pricing engine with a trained demand model."""
        if model_path is None:
            # Try different possible paths for the model
            possible_paths = [
                "../models/demand_model.pkl",
                "models/demand_model.pkl", 
                "./models/demand_model.pkl"
            ]
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            if model_path is None:
                model_path = "../models/demand_model.pkl"  # Default fallback
        self.model_path = model_path
        self.model_package = None
        self.demand_model = None
        self.feature_columns = None
        self.label_encoders = None
        
        # Price elasticity parameters (business assumptions)
        self.price_elasticity = -1.6  # 8% demand increase per 5% price decrease
        self.base_prices = {
            'lower_bowl': 85,
            'upper_bowl': 45,
            'club_level': 150,
            'premium': 250
        }
        
        # Seating distribution (percentage of capacity)
        self.seating_distribution = {
            'lower_bowl': 0.40,
            'upper_bowl': 0.45,
            'club_level': 0.10,
            'premium': 0.05
        }
        
        self.load_model()
        
    def load_model(self):
        """Load the trained demand prediction model."""
        try:
            self.model_package = joblib.load(self.model_path)
            self.demand_model = self.model_package['model']
            self.feature_columns = self.model_package['feature_columns']
            self.label_encoders = self.model_package['label_encoders']
            print(f"Demand model loaded successfully: {self.model_package['model_type']}")
        except FileNotFoundError:
            print(f"Model file not found: {self.model_path}")
            print("Please train the model first using model_training.py")
        except Exception as e:
            print(f"Error loading model: {e}")
            
    def predict_base_attendance(self, game_features: Dict) -> float:
        """Predict base attendance for a game using the trained model."""
        if self.demand_model is None:
            raise ValueError("Model not loaded. Cannot make predictions.")
            
        # Create feature vector matching the trained model
        feature_vector = self._create_feature_vector(game_features)
        
        # Make prediction
        predicted_attendance = self.demand_model.predict([feature_vector])[0]
        
        return max(0, predicted_attendance)  # Ensure non-negative
        
    def _create_feature_vector(self, game_features: Dict) -> List:
        """Create a feature vector from game features dictionary."""
        # Initialize with default values
        feature_vector = [0] * len(self.feature_columns)
        
        # Map input features to model features
        feature_mapping = {
            'is_weekend': game_features.get('is_weekend', 0),
            'winning_streak': game_features.get('winning_streak', 0),
            'opponent_star_power': game_features.get('opponent_star_power', 5),
            'promotion_night': game_features.get('promotion_night', 0),
            'enhanced_rivalry': game_features.get('rivalry', 0),
            'capacity_utilization': 0.85,  # Will be recalculated based on pricing
            'home_win_rate': game_features.get('home_win_rate', 0.5),
            'competitive_game': game_features.get('competitive_game', 1),
            'stadium_age': game_features.get('stadium_age', 20),
            'season_month': game_features.get('season_month', 1),
            'day_of_week_num': game_features.get('day_of_week', 0),
            'month_num': game_features.get('month', 1),
            'V Pop': game_features.get('visitor_popularity', 5),
            'H Pop': game_features.get('home_popularity', 5),
            'Playoffs?': game_features.get('playoffs', 0),
            'Capacity_x': game_features.get('capacity', 18000),
            'Arena_encoded': self._encode_arena(game_features.get('arena', 'Default Arena'))
        }
        
        # Fill feature vector
        for i, feature_name in enumerate(self.feature_columns):
            if feature_name in feature_mapping:
                feature_vector[i] = feature_mapping[feature_name]
                
        return feature_vector
        
    def _encode_arena(self, arena_name: str) -> int:
        """Encode arena name using the trained label encoder."""
        if 'Arena' in self.label_encoders:
            try:
                return self.label_encoders['Arena'].transform([arena_name])[0]
            except ValueError:
                # Return a default encoding if arena not seen during training
                return 0
        return 0
        
    def apply_price_elasticity(self, base_attendance: float, price_change_pct: float) -> float:
        """Apply price elasticity to adjust attendance based on price changes."""
        # Price elasticity formula: % change in quantity = elasticity × % change in price
        demand_change_pct = self.price_elasticity * price_change_pct
        
        # Calculate new attendance
        adjusted_attendance = base_attendance * (1 + demand_change_pct / 100)
        
        return max(0, adjusted_attendance)
        
    def calculate_revenue(self, 
                         attendance: float, 
                         prices: Dict[str, float], 
                         capacity: float) -> Dict:
        """Calculate total revenue based on attendance and ticket prices."""
        
        # Ensure attendance doesn't exceed capacity
        actual_attendance = min(attendance, capacity)
        
        # Calculate attendance by seating section
        section_attendance = {}
        total_revenue = 0
        
        for section, distribution in self.seating_distribution.items():
            section_capacity = capacity * distribution
            section_attendance[section] = min(actual_attendance * distribution, section_capacity)
            section_revenue = section_attendance[section] * prices.get(section, self.base_prices[section])
            total_revenue += section_revenue
            
        return {
            'total_revenue': total_revenue,
            'total_attendance': actual_attendance,
            'section_attendance': section_attendance,
            'average_ticket_price': total_revenue / actual_attendance if actual_attendance > 0 else 0
        }
        
    def optimize_pricing(self, 
                        game_features: Dict, 
                        price_range: Tuple[float, float] = (0.7, 1.5),
                        price_steps: int = 20) -> Dict:
        """Find optimal pricing to maximize revenue."""
        
        # Get base attendance prediction
        base_attendance = self.predict_base_attendance(game_features)
        capacity = game_features.get('capacity', 18000)
        
        # Test different price multipliers
        price_multipliers = np.linspace(price_range[0], price_range[1], price_steps)
        
        best_revenue = 0
        best_multiplier = 1.0
        best_scenario = None
        
        scenarios = []
        
        for multiplier in price_multipliers:
            # Calculate price change percentage
            price_change_pct = (multiplier - 1) * 100
            
            # Apply price elasticity
            adjusted_attendance = self.apply_price_elasticity(base_attendance, price_change_pct)
            
            # Create adjusted prices
            adjusted_prices = {
                section: price * multiplier 
                for section, price in self.base_prices.items()
            }
            
            # Calculate revenue
            revenue_result = self.calculate_revenue(adjusted_attendance, adjusted_prices, capacity)
            
            scenario = {
                'price_multiplier': multiplier,
                'price_change_pct': price_change_pct,
                'predicted_attendance': adjusted_attendance,
                'total_revenue': revenue_result['total_revenue'],
                'average_ticket_price': revenue_result['average_ticket_price'],
                'capacity_utilization': revenue_result['total_attendance'] / capacity,
                'prices': adjusted_prices
            }
            
            scenarios.append(scenario)
            
            # Track best scenario
            if revenue_result['total_revenue'] > best_revenue:
                best_revenue = revenue_result['total_revenue']
                best_multiplier = multiplier
                best_scenario = scenario
                
        return {
            'base_attendance': base_attendance,
            'optimal_scenario': best_scenario,
            'all_scenarios': scenarios,
            'recommendation': self._generate_recommendation(best_scenario, game_features)
        }
        
    def _generate_recommendation(self, best_scenario: Dict, game_features: Dict) -> str:
        """Generate a business recommendation based on optimal pricing."""
        
        multiplier = best_scenario['price_multiplier']
        attendance = best_scenario['predicted_attendance']
        revenue = best_scenario['total_revenue']
        utilization = best_scenario['capacity_utilization']
        
        if multiplier > 1.2:
            strategy = "Premium Pricing"
            reason = "High demand game - maximize revenue per seat"
        elif multiplier < 0.9:
            strategy = "Value Pricing"
            reason = "Boost attendance with discounted prices"
        else:
            strategy = "Standard Pricing"
            reason = "Balanced approach for optimal revenue"
            
        recommendation = f"""
PRICING RECOMMENDATION: {strategy}

Price Adjustment: {(multiplier - 1) * 100:+.1f}%
Expected Attendance: {attendance:,.0f} ({utilization:.1%} capacity)
Projected Revenue: ${revenue:,.0f}

Strategy: {reason}

Key Game Factors:
- Weekend Game: {'Yes' if game_features.get('is_weekend') else 'No'}
- Promotion Night: {'Yes' if game_features.get('promotion_night') else 'No'}
- Rivalry Game: {'Yes' if game_features.get('rivalry') else 'No'}
- Team Winning Streak: {game_features.get('winning_streak', 0)} games
        """.strip()
        
        return recommendation
        
    def compare_pricing_strategies(self, game_features: Dict) -> Dict:
        """Compare different pricing strategies."""
        
        strategies = {
            'aggressive_discount': 0.75,
            'modest_discount': 0.90,
            'standard_pricing': 1.00,
            'premium_pricing': 1.25,
            'maximum_premium': 1.50
        }
        
        base_attendance = self.predict_base_attendance(game_features)
        capacity = game_features.get('capacity', 18000)
        
        strategy_results = {}
        
        for strategy_name, multiplier in strategies.items():
            price_change_pct = (multiplier - 1) * 100
            adjusted_attendance = self.apply_price_elasticity(base_attendance, price_change_pct)
            
            adjusted_prices = {
                section: price * multiplier 
                for section, price in self.base_prices.items()
            }
            
            revenue_result = self.calculate_revenue(adjusted_attendance, adjusted_prices, capacity)
            
            strategy_results[strategy_name] = {
                'price_multiplier': multiplier,
                'attendance': adjusted_attendance,
                'revenue': revenue_result['total_revenue'],
                'capacity_utilization': revenue_result['total_attendance'] / capacity,
                'avg_price': revenue_result['average_ticket_price']
            }
            
        return strategy_results
        
    def seasonal_pricing_analysis(self, games_data: List[Dict]) -> pd.DataFrame:
        """Analyze optimal pricing across multiple games."""
        
        results = []
        
        for game in games_data:
            optimization_result = self.optimize_pricing(game)
            
            results.append({
                'game_id': game.get('game_id', len(results)),
                'date': game.get('date', 'Unknown'),
                'home_team': game.get('home_team', 'Unknown'),
                'visitor_team': game.get('visitor_team', 'Unknown'),
                'optimal_multiplier': optimization_result['optimal_scenario']['price_multiplier'],
                'optimal_revenue': optimization_result['optimal_scenario']['total_revenue'],
                'predicted_attendance': optimization_result['optimal_scenario']['predicted_attendance'],
                'capacity_utilization': optimization_result['optimal_scenario']['capacity_utilization'],
                'is_weekend': game.get('is_weekend', False),
                'promotion_night': game.get('promotion_night', False),
                'rivalry': game.get('rivalry', False)
            })
            
        return pd.DataFrame(results)

def demo_pricing_engine():
    """Demonstrate the pricing engine capabilities."""
    print("NBA Pricing Engine Demo")
    print("=" * 50)
    
    # Initialize pricing engine
    engine = PricingEngine()
    
    if engine.demand_model is None:
        print("Cannot run demo - model not loaded.")
        return
    
    # Example game scenario
    example_game = {
        'is_weekend': 1,
        'winning_streak': 5,
        'opponent_star_power': 15,
        'promotion_night': 0,
        'rivalry': 1,
        'home_win_rate': 0.65,
        'competitive_game': 1,
        'stadium_age': 15,
        'season_month': 1,
        'day_of_week': 5,  # Saturday
        'month': 2,  # February
        'visitor_popularity': 12,
        'home_popularity': 8,
        'playoffs': 0,
        'capacity': 19000,
        'arena': 'Test Arena'
    }
    
    print("\nExample Game Scenario:")
    print(f"Weekend: {'Yes' if example_game['is_weekend'] else 'No'}")
    print(f"Home Team Winning Streak: {example_game['winning_streak']} games")
    print(f"Opponent Star Power: {example_game['opponent_star_power']}")
    print(f"Rivalry Game: {'Yes' if example_game['rivalry'] else 'No'}")
    print(f"Stadium Capacity: {example_game['capacity']:,}")
    
    # Run optimization
    result = engine.optimize_pricing(example_game)
    
    print(f"\nBase Attendance Prediction: {result['base_attendance']:,.0f}")
    print(f"\n{result['recommendation']}")
    
    # Show pricing breakdown
    optimal_prices = result['optimal_scenario']['prices']
    print(f"\nOptimal Ticket Prices:")
    for section, price in optimal_prices.items():
        print(f"  {section.replace('_', ' ').title()}: ${price:.0f}")
        
    return result

if __name__ == "__main__":
    demo_pricing_engine()

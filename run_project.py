#!/usr/bin/env python3
"""
NBA Pricing Recommender - Project Runner
Quick test and launch script for the complete project
"""

import sys
import os
import subprocess
import time

def test_components():
    """Test all project components."""
    print("🏀 NBA Pricing Recommender - Component Test")
    print("=" * 50)
    
    # Test 1: Check if data exists
    print("📊 Checking data files...")
    data_files = [
        'data/game_data.csv',
        'data/stadiums_data.csv', 
        'data/popularity_data.csv',
        'data/processed_data.csv'
    ]
    
    for file in data_files:
        if os.path.exists(file):
            print(f"  ✅ {file}")
        else:
            print(f"  ❌ {file} - MISSING")
            return False
    
    # Test 2: Check if model exists
    print("\n🤖 Checking trained model...")
    if os.path.exists('models/demand_model.pkl'):
        print("  ✅ models/demand_model.pkl")
    else:
        print("  ❌ models/demand_model.pkl - MISSING")
        return False
    
    # Test 3: Test pricing engine
    print("\n💰 Testing pricing engine...")
    try:
        sys.path.append('src')
        from pricing_engine import PricingEngine
        
        engine = PricingEngine()
        if engine.demand_model is not None:
            print("  ✅ Pricing engine loaded successfully")
            
            # Quick prediction test
            test_game = {
                'is_weekend': 1,
                'winning_streak': 3,
                'opponent_star_power': 20,
                'promotion_night': 0,
                'rivalry': 1,
                'home_win_rate': 0.6,
                'competitive_game': 1,
                'stadium_age': 15,
                'season_month': 1,
                'day_of_week': 5,
                'month': 2,
                'visitor_popularity': 15,
                'home_popularity': 10,
                'playoffs': 0,
                'capacity': 18000,
                'arena': 'Test Arena'
            }
            
            result = engine.optimize_pricing(test_game)
            attendance = result['optimal_scenario']['predicted_attendance']
            revenue = result['optimal_scenario']['total_revenue']
            
            print(f"  ✅ Prediction test: {attendance:,.0f} attendance, ${revenue:,.0f} revenue")
            return True
            
        else:
            print("  ❌ Pricing engine failed to load model")
            return False
            
    except Exception as e:
        print(f"  ❌ Pricing engine error: {e}")
        return False

def launch_dashboard():
    """Launch the Streamlit dashboard."""
    print("\n🚀 Launching dashboard...")
    print("Dashboard will open at: http://localhost:8501")
    print("Press Ctrl+C to stop the dashboard")
    print("-" * 50)
    
    try:
        # Change to src directory and run streamlit
        os.chdir('src')
        subprocess.run(['streamlit', 'run', 'dashboard.py', '--server.port', '8501'])
    except KeyboardInterrupt:
        print("\n\n👋 Dashboard stopped by user")
    except Exception as e:
        print(f"\n❌ Error launching dashboard: {e}")
        print("\nTry running manually:")
        print("cd src && streamlit run dashboard.py")

def main():
    """Main function."""
    print("🏀 NBA Game Demand & Dynamic Pricing Recommender")
    print("=" * 60)
    print("Testing project components before launch...")
    print()
    
    # Test all components
    if test_components():
        print("\n" + "=" * 50)
        print("✅ ALL TESTS PASSED!")
        print("The NBA Pricing Recommender is ready to run!")
        print("=" * 50)
        
        # Ask user if they want to launch dashboard
        print("\nOptions:")
        print("1. Launch interactive dashboard")
        print("2. Run quick demo")
        print("3. Exit")
        
        try:
            choice = input("\nEnter your choice (1-3): ").strip()
            
            if choice == '1':
                launch_dashboard()
            elif choice == '2':
                print("\n🎮 Running quick demo...")
                os.chdir('src')
                subprocess.run(['python3', 'pricing_engine.py'])
            else:
                print("\n👋 Goodbye!")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            
    else:
        print("\n" + "=" * 50)
        print("❌ SOME TESTS FAILED!")
        print("Please check the error messages above.")
        print("=" * 50)
        
        print("\nTo fix issues, try running:")
        print("1. cd src && python3 data_processing.py")
        print("2. cd src && python3 model_training.py")
        print("3. python3 run_project.py")

if __name__ == "__main__":
    main()

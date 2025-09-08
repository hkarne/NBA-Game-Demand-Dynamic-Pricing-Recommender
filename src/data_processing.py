"""
NBA Game Demand & Dynamic Pricing Recommender
Data Processing and Feature Engineering Module

This module handles:
1. Data loading and validation
2. Feature engineering for business insights
3. Data consolidation and preprocessing
4. Export of processed dataset for modeling
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class NBADataProcessor:
    def __init__(self, data_path="../data/"):
        """Initialize the data processor with file paths."""
        self.data_path = data_path
        self.game_data = None
        self.stadium_data = None
        self.popularity_data = None
        self.processed_data = None
        
    def load_data(self):
        """Load all three datasets and perform initial validation."""
        print("Loading datasets...")
        
        # Load game data
        self.game_data = pd.read_csv(f"{self.data_path}game_data.csv", index_col=0)
        print(f"Game data loaded: {len(self.game_data)} records")
        
        # Load stadium data
        self.stadium_data = pd.read_csv(f"{self.data_path}stadiums_data.csv", index_col=0)
        # Set team names as index for easier merging
        if 'Home' in self.stadium_data.columns:
            self.stadium_data = self.stadium_data.set_index('Home')
        print(f"Stadium data loaded: {len(self.stadium_data)} stadiums")
        
        # Load popularity data
        self.popularity_data = pd.read_csv(f"{self.data_path}popularity_data.csv", index_col=0)
        print(f"Popularity data loaded: {len(self.popularity_data)} teams")
        
        # Basic validation
        self._validate_data()
        
    def _validate_data(self):
        """Perform basic data validation."""
        # Check for required columns in game data
        required_game_cols = ['Attendance', 'Time', 'Visitor', 'Home', 'Rivalry?']
        missing_cols = [col for col in required_game_cols if col not in self.game_data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in game data: {missing_cols}")
            
        # Check team name consistency (sample a few teams)
        game_teams = set(self.game_data['Home'].unique()) | set(self.game_data['Visitor'].unique())
        stadium_teams = set(self.stadium_data.index)
        popularity_teams = set(self.popularity_data.index)
        
        print(f"Unique teams in game data: {len(game_teams)}")
        print(f"Teams in stadium data: {len(stadium_teams)}")
        print(f"Teams in popularity data: {len(popularity_teams)}")
        
    def create_temporal_features(self):
        """Create time-based features from game dates."""
        print("Creating temporal features...")
        
        # Convert Time column to datetime (handle mixed formats)
        self.game_data['Time'] = pd.to_datetime(self.game_data['Time'], format='mixed')
        
        # Extract day of week (0=Monday, 6=Sunday)
        self.game_data['day_of_week_num'] = self.game_data['Time'].dt.dayofweek
        
        # Create weekend flag (Friday=4, Saturday=5, Sunday=6)
        self.game_data['is_weekend'] = (self.game_data['day_of_week_num'] >= 4).astype(int)
        
        # Extract month for seasonal effects
        self.game_data['month_num'] = self.game_data['Time'].dt.month
        
        # Create season feature (October-April is basketball season)
        self.game_data['season_month'] = self.game_data['month_num'].apply(
            lambda x: 1 if x in [10, 11, 12, 1, 2, 3, 4] else 0
        )
        
        print(f"Weekend games: {self.game_data['is_weekend'].sum()} ({self.game_data['is_weekend'].mean():.1%})")
        
    def create_winning_streak_feature(self):
        """Calculate winning streak for home teams leading up to each game."""
        print("Calculating winning streaks...")
        
        # Sort by home team and time
        df_sorted = self.game_data.sort_values(['Home', 'Time']).copy()
        
        # Initialize winning streak column
        df_sorted['winning_streak'] = 0
        
        # Process each team separately
        for team in df_sorted['Home'].unique():
            team_mask = df_sorted['Home'] == team
            team_games = df_sorted[team_mask].copy()
            
            # Calculate if home team won each game
            team_games['home_won'] = (team_games['H PTS'] > team_games['V PTS']).astype(int)
            
            # Calculate winning streak before each game
            winning_streaks = []
            current_streak = 0
            
            for i, won in enumerate(team_games['home_won']):
                winning_streaks.append(current_streak)
                if won:
                    current_streak += 1
                else:
                    current_streak = 0
                    
            # Assign back to main dataframe
            df_sorted.loc[team_mask, 'winning_streak'] = winning_streaks
            
        # Merge back to original dataframe
        self.game_data = self.game_data.merge(
            df_sorted[['winning_streak']], 
            left_index=True, 
            right_index=True, 
            how='left'
        )
        
        print(f"Average winning streak: {self.game_data['winning_streak'].mean():.2f}")
        print(f"Max winning streak: {self.game_data['winning_streak'].max()}")
        
    def create_opponent_star_power_feature(self):
        """Create opponent star power feature from popularity data."""
        print("Creating opponent star power feature...")
        
        # Prepare popularity data - transpose to have dates as index
        popularity_df = self.popularity_data.T
        popularity_df.index = pd.to_datetime(popularity_df.index)
        
        # Initialize opponent star power column
        self.game_data['opponent_star_power'] = 0
        
        # For each game, find the visitor team's popularity in the corresponding month
        for idx, row in self.game_data.iterrows():
            game_date = row['Time']
            visitor_team = row['Visitor']
            
            if visitor_team in popularity_df.columns:
                # Find the closest date in popularity data
                try:
                    # Get year-month string for matching
                    year_month = game_date.strftime('%Y-%m-01')
                    month_date = pd.to_datetime(year_month)
                    
                    if month_date in popularity_df.index:
                        popularity_score = popularity_df.loc[month_date, visitor_team]
                        self.game_data.loc[idx, 'opponent_star_power'] = popularity_score
                    else:
                        # Use average popularity if exact month not found
                        avg_popularity = popularity_df[visitor_team].mean()
                        self.game_data.loc[idx, 'opponent_star_power'] = avg_popularity
                        
                except Exception as e:
                    # Default to average if any error
                    avg_popularity = popularity_df[visitor_team].mean()
                    self.game_data.loc[idx, 'opponent_star_power'] = avg_popularity
        
        print(f"Average opponent star power: {self.game_data['opponent_star_power'].mean():.2f}")
        print(f"Max opponent star power: {self.game_data['opponent_star_power'].max()}")
        
    def create_promotion_night_feature(self, promotion_rate=0.12):
        """Simulate promotion nights (business strategy feature)."""
        print(f"Creating promotion night feature (rate: {promotion_rate:.1%})...")
        
        # Set random seed for reproducible results
        np.random.seed(42)
        
        # Randomly assign promotion nights to games
        n_games = len(self.game_data)
        n_promotions = int(n_games * promotion_rate)
        
        promotion_indices = np.random.choice(n_games, n_promotions, replace=False)
        self.game_data['promotion_night'] = 0
        self.game_data.iloc[promotion_indices, self.game_data.columns.get_loc('promotion_night')] = 1
        
        print(f"Promotion nights assigned: {self.game_data['promotion_night'].sum()} games")
        
    def enhance_rivalry_feature(self):
        """Enhance the existing rivalry feature with additional logic."""
        print("Enhancing rivalry feature...")
        
        # Define additional rivalry pairs based on NBA knowledge
        additional_rivalries = [
            ('Los Angeles Lakers', 'Boston Celtics'),
            ('Chicago Bulls', 'Detroit Pistons'),
            ('Miami Heat', 'Boston Celtics'),
            ('Golden State Warriors', 'Cleveland Cavaliers'),
            ('San Antonio Spurs', 'Phoenix Suns'),
            ('Portland Trail Blazers', 'Seattle SuperSonics'),
            ('New York Knicks', 'Miami Heat'),
            ('Utah Jazz', 'Houston Rockets')
        ]
        
        # Create enhanced rivalry column
        self.game_data['enhanced_rivalry'] = self.game_data['Rivalry?'].copy()
        
        # Add additional rivalries
        for team1, team2 in additional_rivalries:
            rivalry_mask = (
                ((self.game_data['Home'] == team1) & (self.game_data['Visitor'] == team2)) |
                ((self.game_data['Home'] == team2) & (self.game_data['Visitor'] == team1))
            )
            self.game_data.loc[rivalry_mask, 'enhanced_rivalry'] = 1
            
        rivalry_increase = self.game_data['enhanced_rivalry'].sum() - self.game_data['Rivalry?'].sum()
        print(f"Enhanced rivalry games: +{rivalry_increase} additional rivalries identified")
        
    def create_stadium_features(self):
        """Add stadium-related features."""
        print("Adding stadium features...")
        
        # Merge stadium capacity and other stadium info
        stadium_features = self.stadium_data[['Capacity', 'Opened', 'Arena']].copy()
        
        # Calculate stadium age (as of 2019, the latest year in our data)
        stadium_features['stadium_age'] = 2019 - stadium_features['Opened']
        
        # Merge with game data
        self.game_data = self.game_data.merge(
            stadium_features, 
            left_on='Home', 
            right_index=True, 
            how='left'
        )
        
        # Debug: Print available columns after merge
        print("Available columns after merge:", list(self.game_data.columns))
        
        # Calculate capacity utilization using the original Capacity column from game data
        capacity_col = 'Capacity_x' if 'Capacity_x' in self.game_data.columns else 'Capacity'
        self.game_data['capacity_utilization'] = (
            self.game_data['Attendance'] / self.game_data[capacity_col]
        ).clip(0, 1)  # Cap at 100% in case of data inconsistencies
        
        print(f"Average capacity utilization: {self.game_data['capacity_utilization'].mean():.1%}")
        
    def create_team_performance_features(self):
        """Create additional team performance features."""
        print("Creating team performance features...")
        
        # Home team recent performance (existing feature: Curr Win %)
        self.game_data['home_win_rate'] = self.game_data['Curr Win %']
        
        # Calculate point differential
        self.game_data['expected_point_diff'] = (
            self.game_data['H PTS'] - self.game_data['V PTS']
        )
        
        # Create competitive game indicator (close games are more exciting)
        self.game_data['competitive_game'] = (
            abs(self.game_data['expected_point_diff']) <= 10
        ).astype(int)
        
        print(f"Competitive games (≤10 pts): {self.game_data['competitive_game'].sum()} games")
        
    def clean_and_finalize_data(self):
        """Clean the data and prepare final feature set."""
        print("Cleaning and finalizing dataset...")
        
        # Select relevant features for modeling
        feature_columns = [
            'Attendance',  # Target variable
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
            'V Pop',  # Visitor team popularity from original data
            'H Pop',  # Home team popularity from original data
            'Playoffs?',
            'Capacity_x',  # Original capacity from game data
            'Arena'  # Stadium name for potential future analysis
        ]
        
        # Create final dataset
        self.processed_data = self.game_data[feature_columns].copy()
        
        # Handle missing values
        print(f"Missing values before cleaning:")
        print(self.processed_data.isnull().sum())
        
        # Fill missing values with appropriate defaults
        self.processed_data['opponent_star_power'] = self.processed_data['opponent_star_power'].fillna(
            self.processed_data['opponent_star_power'].median()
        )
        
        # Remove any remaining rows with missing attendance (target variable)
        initial_rows = len(self.processed_data)
        self.processed_data = self.processed_data.dropna(subset=['Attendance'])
        final_rows = len(self.processed_data)
        
        print(f"Dataset cleaned: {initial_rows} → {final_rows} records")
        print(f"Final feature set: {len(self.processed_data.columns)} features")
        
    def generate_summary_statistics(self):
        """Generate and display summary statistics."""
        print("\n" + "="*60)
        print("DATASET SUMMARY STATISTICS")
        print("="*60)
        
        print(f"Total games: {len(self.processed_data):,}")
        print(f"Date range: {self.game_data['Time'].min()} to {self.game_data['Time'].max()}")
        print(f"Average attendance: {self.processed_data['Attendance'].mean():,.0f}")
        print(f"Attendance range: {self.processed_data['Attendance'].min():,.0f} - {self.processed_data['Attendance'].max():,.0f}")
        
        print("\nKey Feature Statistics:")
        print(f"Weekend games: {self.processed_data['is_weekend'].mean():.1%}")
        print(f"Promotion nights: {self.processed_data['promotion_night'].mean():.1%}")
        print(f"Rivalry games: {self.processed_data['enhanced_rivalry'].mean():.1%}")
        print(f"Playoff games: {self.processed_data['Playoffs?'].mean():.1%}")
        print(f"Average capacity utilization: {self.processed_data['capacity_utilization'].mean():.1%}")
        
        print("\nFeature Correlations with Attendance:")
        # Only include numeric columns for correlation analysis
        numeric_data = self.processed_data.select_dtypes(include=[np.number])
        correlations = numeric_data.corr()['Attendance'].sort_values(ascending=False)
        for feature, corr in correlations.head(10).items():
            if feature != 'Attendance':
                print(f"  {feature}: {corr:.3f}")
                
    def save_processed_data(self):
        """Save the processed dataset."""
        output_path = f"{self.data_path}processed_data.csv"
        self.processed_data.to_csv(output_path, index=False)
        print(f"\nProcessed data saved to: {output_path}")
        
    def process_all(self):
        """Execute the complete data processing pipeline."""
        print("Starting NBA Data Processing Pipeline...")
        print("="*60)
        
        # Execute all processing steps
        self.load_data()
        self.create_temporal_features()
        self.create_winning_streak_feature()
        self.create_opponent_star_power_feature()
        self.create_promotion_night_feature()
        self.enhance_rivalry_feature()
        self.create_stadium_features()
        self.create_team_performance_features()
        self.clean_and_finalize_data()
        self.generate_summary_statistics()
        self.save_processed_data()
        
        print("\n" + "="*60)
        print("DATA PROCESSING COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return self.processed_data

def main():
    """Main execution function."""
    processor = NBADataProcessor()
    processed_data = processor.process_all()
    return processed_data

if __name__ == "__main__":
    main()

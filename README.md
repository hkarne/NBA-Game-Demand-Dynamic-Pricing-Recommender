# NBA Game Demand & Dynamic Pricing Recommender

An interactive machine learning application that predicts attendance for basketball games and recommends optimal ticket prices to maximize revenue.

## Features

- **Demand Prediction**: ML model predicts game attendance based on multiple factors
- **Dynamic Pricing**: Revenue optimization engine recommends optimal ticket prices
- **Interactive Dashboard**: User-friendly Streamlit interface for exploring scenarios
- **Business Intelligence**: Analyze impact of promotions, rivalries, and team performance

## Project Structure

```
├── data/
│   ├── game_data.csv          # Historical game data
│   ├── stadiums_data.csv      # Stadium information
│   ├── popularity_data.csv    # Team popularity over time
│   └── processed_data.csv     # Consolidated dataset (generated)
├── src/
│   ├── data_processing.py     # Data cleaning and feature engineering
│   ├── model_training.py      # ML model development
│   ├── pricing_engine.py      # Revenue optimization logic
│   └── dashboard.py           # Streamlit application
├── models/
│   └── demand_model.pkl       # Trained ML model (generated)
├── requirements.txt
└── README.md
```

## Setup Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run data processing:**
   ```bash
   python src/data_processing.py
   ```

3. **Train the model:**
   ```bash
   python src/model_training.py
   ```

4. **Launch the dashboard:**
   ```bash
   streamlit run src/dashboard.py
   ```

## Dataset Overview

### Game Data (30,743 records, 1990-2019)
- **Attendance**: Target variable for prediction
- **Time**: Game date and time
- **Teams**: Visitor and Home teams
- **Performance**: Scores, win percentages, winning streaks
- **Context**: Playoffs, rivalries, day of week

### Stadium Data (30 teams)
- **Capacity**: Maximum attendance per venue
- **Location**: Geographic information
- **Opening Year**: Stadium age

### Popularity Data (2004-2019)
- **Monthly Search Trends**: Team popularity over time
- **Market Interest**: Public attention metrics

## Key Features Engineered

1. **Temporal Features**:
   - `is_weekend`: Games on Friday/Saturday/Sunday
   - `day_of_week`: Categorical day feature
   - `month`: Seasonal effects

2. **Performance Features**:
   - `winning_streak`: Consecutive wins before game
   - `team_momentum`: Recent performance indicators

3. **Popularity Features**:
   - `opponent_star_power`: Visiting team's popularity
   - `home_popularity`: Home team's market appeal

4. **Business Features**:
   - `promotion_night`: Simulated special events
   - `rivalry_game`: Enhanced rivalry detection

## Model Performance

The XGBoost regression model achieves:
- **Mean Absolute Error**: ~1,200 attendees
- **R² Score**: ~0.85
- **Feature Importance**: Weekend games and team popularity are top predictors

## Pricing Strategy

The revenue optimization engine uses:
- **Price Elasticity**: -1.6 (8% demand increase per 5% price decrease)
- **Multiple Price Points**: Different seating sections
- **Revenue Maximization**: Balances price and attendance

## Business Applications

1. **Revenue Optimization**: Maximize ticket sales revenue
2. **Promotion Planning**: Identify games needing promotional support
3. **Capacity Management**: Predict high-demand games
4. **Market Analysis**: Understand fan behavior patterns

## Future Enhancements

- Real-time weather integration
- Social media sentiment analysis
- Dynamic pricing by seating section
- Competitor game impact analysis
- Player injury/availability factors

---

*This project demonstrates end-to-end machine learning pipeline development, from data engineering to business application deployment.*

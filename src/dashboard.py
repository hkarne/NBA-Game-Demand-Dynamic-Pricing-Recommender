"""
NBA Game Demand & Dynamic Pricing Recommender
Interactive Streamlit Dashboard

This dashboard provides:
1. Game demand prediction
2. Dynamic pricing recommendations
3. Revenue optimization scenarios
4. Business insights and analytics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import datetime
from pricing_engine import PricingEngine
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="NBA Pricing Recommender",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-box {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.75rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize the pricing engine
@st.cache_resource
def load_pricing_engine():
    """Load the pricing engine with caching for better performance."""
    return PricingEngine()

def main():
    """Main dashboard function."""
    
    # Header
    st.markdown('<div class="main-header">🏀 NBA Game Demand & Dynamic Pricing Recommender</div>', 
                unsafe_allow_html=True)
    
    # Load pricing engine
    engine = load_pricing_engine()
    
    if engine.demand_model is None:
        st.error("❌ Could not load the trained model. Please run `python model_training.py` first.")
        st.stop()
    
    # Sidebar for inputs
    st.sidebar.title("🎮 Game Configuration")
    st.sidebar.markdown("Configure the game parameters to get demand predictions and pricing recommendations.")
    
    # Game details
    st.sidebar.subheader("📅 Game Details")
    
    # Team information
    nba_teams = [
        'Atlanta Hawks', 'Boston Celtics', 'Brooklyn Nets', 'Charlotte Hornets',
        'Chicago Bulls', 'Cleveland Cavaliers', 'Dallas Mavericks', 'Denver Nuggets',
        'Detroit Pistons', 'Golden State Warriors', 'Houston Rockets', 'Indiana Pacers',
        'Los Angeles Clippers', 'Los Angeles Lakers', 'Memphis Grizzlies', 'Miami Heat',
        'Milwaukee Bucks', 'Minnesota Timberwolves', 'New Orleans Pelicans', 'New York Knicks',
        'Oklahoma City Thunder', 'Orlando Magic', 'Philadelphia 76ers', 'Phoenix Suns',
        'Portland Trail Blazers', 'Sacramento Kings', 'San Antonio Spurs', 'Toronto Raptors',
        'Utah Jazz', 'Washington Wizards'
    ]
    
    home_team = st.sidebar.selectbox("🏠 Home Team", nba_teams, index=9)  # Default: Golden State Warriors
    visitor_team = st.sidebar.selectbox("✈️ Visiting Team", nba_teams, index=14)  # Default: Los Angeles Lakers
    
    # Game date and time
    game_date = st.sidebar.date_input("📅 Game Date", datetime.date.today())
    is_weekend = game_date.weekday() >= 4  # Friday=4, Saturday=5, Sunday=6
    
    # Game characteristics
    st.sidebar.subheader("🏆 Game Characteristics")
    
    winning_streak = st.sidebar.slider("🔥 Home Team Winning Streak", 0, 20, 3, 
                                      help="Number of consecutive wins for the home team")
    
    home_win_rate = st.sidebar.slider("📊 Home Team Win Rate", 0.0, 1.0, 0.55, 0.05,
                                     help="Home team's current season win percentage")
    
    opponent_star_power = st.sidebar.slider("⭐ Opponent Star Power", 1, 100, 25,
                                           help="Visiting team's popularity/star power rating")
    
    visitor_popularity = st.sidebar.slider("📈 Visitor Team Popularity", 1, 50, 15,
                                          help="Visiting team's market popularity")
    
    home_popularity = st.sidebar.slider("🏟️ Home Team Popularity", 1, 50, 20,
                                       help="Home team's local market popularity")
    
    # Special game features
    st.sidebar.subheader("🎉 Special Features")
    
    promotion_night = st.sidebar.checkbox("🎁 Promotion Night", 
                                         help="Special promotional event or giveaway")
    
    rivalry = st.sidebar.checkbox("⚔️ Rivalry Game", 
                                 help="Historic rivalry between teams")
    
    playoffs = st.sidebar.checkbox("🏆 Playoff Game", 
                                  help="Playoff or high-stakes game")
    
    # Stadium information
    st.sidebar.subheader("🏟️ Stadium Info")
    
    capacity = st.sidebar.number_input("👥 Stadium Capacity", 15000, 25000, 19000,
                                      help="Maximum seating capacity")
    
    stadium_age = st.sidebar.slider("🏗️ Stadium Age (years)", 1, 50, 20,
                                   help="Age of the stadium in years")
    
    # Build game features dictionary
    game_features = {
        'is_weekend': int(is_weekend),
        'winning_streak': winning_streak,
        'opponent_star_power': opponent_star_power,
        'promotion_night': int(promotion_night),
        'rivalry': int(rivalry),
        'home_win_rate': home_win_rate,
        'competitive_game': 1,  # Assume competitive
        'stadium_age': stadium_age,
        'season_month': 1,  # Assume regular season
        'day_of_week': game_date.weekday(),
        'month': game_date.month,
        'visitor_popularity': visitor_popularity,
        'home_popularity': home_popularity,
        'playoffs': int(playoffs),
        'capacity': capacity,
        'arena': f"{home_team} Arena",
        'home_team': home_team,
        'visitor_team': visitor_team,
        'date': game_date.strftime('%Y-%m-%d')
    }
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Demand Prediction & Pricing Analysis")
        
        # Run pricing optimization
        with st.spinner("🔄 Analyzing optimal pricing strategy..."):
            optimization_result = engine.optimize_pricing(game_features)
        
        # Display key metrics
        base_attendance = optimization_result['base_attendance']
        optimal_scenario = optimization_result['optimal_scenario']
        
        # Metrics row
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric(
                "🎯 Predicted Attendance",
                f"{optimal_scenario['predicted_attendance']:,.0f}",
                f"{optimal_scenario['predicted_attendance'] - base_attendance:+,.0f}"
            )
        
        with metric_col2:
            st.metric(
                "💰 Projected Revenue",
                f"${optimal_scenario['total_revenue']:,.0f}",
                f"{optimal_scenario['price_change_pct']:+.1f}% pricing"
            )
        
        with metric_col3:
            st.metric(
                "🏟️ Capacity Utilization",
                f"{optimal_scenario['capacity_utilization']:.1%}",
                f"vs {base_attendance/capacity:.1%} base"
            )
        
        with metric_col4:
            st.metric(
                "🎫 Avg Ticket Price",
                f"${optimal_scenario['average_ticket_price']:.0f}",
                f"{optimal_scenario['price_multiplier'] - 1:+.1%}"
            )
        
        # Revenue optimization chart
        scenarios_df = pd.DataFrame(optimization_result['all_scenarios'])
        
        fig_revenue = px.line(
            scenarios_df, 
            x='price_multiplier', 
            y='total_revenue',
            title="💰 Revenue vs Price Multiplier",
            labels={
                'price_multiplier': 'Price Multiplier',
                'total_revenue': 'Total Revenue ($)'
            }
        )
        
        # Add optimal point
        optimal_point = optimal_scenario
        fig_revenue.add_scatter(
            x=[optimal_point['price_multiplier']], 
            y=[optimal_point['total_revenue']],
            mode='markers',
            marker=dict(color='red', size=12),
            name='Optimal Point'
        )
        
        fig_revenue.update_layout(height=400)
        st.plotly_chart(fig_revenue, use_container_width=True)
        
        # Attendance vs pricing chart
        fig_attendance = make_subplots(
            rows=1, cols=2,
            subplot_titles=('🎫 Attendance vs Price Multiplier', '📈 Capacity Utilization'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        fig_attendance.add_trace(
            go.Scatter(
                x=scenarios_df['price_multiplier'],
                y=scenarios_df['predicted_attendance'],
                mode='lines',
                name='Attendance',
                line=dict(color='blue')
            ),
            row=1, col=1
        )
        
        fig_attendance.add_trace(
            go.Scatter(
                x=scenarios_df['price_multiplier'],
                y=scenarios_df['capacity_utilization'],
                mode='lines',
                name='Utilization',
                line=dict(color='green')
            ),
            row=1, col=2
        )
        
        fig_attendance.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_attendance, use_container_width=True)
        
    with col2:
        st.subheader("🎯 Pricing Recommendation")
        
        # Display recommendation in a styled box
        st.markdown(
            f'<div class="recommendation-box">{optimization_result["recommendation"]}</div>',
            unsafe_allow_html=True
        )
        
        # Pricing breakdown
        st.subheader("🎫 Optimal Ticket Prices")
        
        optimal_prices = optimal_scenario['prices']
        base_prices = engine.base_prices
        
        pricing_data = []
        for section, price in optimal_prices.items():
            base_price = base_prices[section]
            change = (price - base_price) / base_price * 100
            pricing_data.append({
                'Section': section.replace('_', ' ').title(),
                'Base Price': f"${base_price:.0f}",
                'Optimal Price': f"${price:.0f}",
                'Change': f"{change:+.1f}%"
            })
        
        pricing_df = pd.DataFrame(pricing_data)
        st.dataframe(pricing_df, hide_index=True, use_container_width=True)
        
        # Game summary
        st.subheader("📋 Game Summary")
        
        summary_info = f"""
        **🏠 {home_team}** vs **✈️ {visitor_team}**
        
        📅 **Date:** {game_date.strftime('%B %d, %Y')}
        
        📊 **Key Factors:**
        - Weekend Game: {'✅' if is_weekend else '❌'}
        - Promotion Night: {'✅' if promotion_night else '❌'}
        - Rivalry Game: {'✅' if rivalry else '❌'}
        - Playoff Game: {'✅' if playoffs else '❌'}
        - Winning Streak: {winning_streak} games
        - Home Win Rate: {home_win_rate:.1%}
        """
        
        st.markdown(summary_info)
    
    # Strategy comparison section
    st.subheader("📈 Pricing Strategy Comparison")
    
    strategy_results = engine.compare_pricing_strategies(game_features)
    
    strategy_data = []
    for strategy, results in strategy_results.items():
        strategy_data.append({
            'Strategy': strategy.replace('_', ' ').title(),
            'Price Multiplier': f"{results['price_multiplier']:.2f}",
            'Attendance': f"{results['attendance']:,.0f}",
            'Revenue': f"${results['revenue']:,.0f}",
            'Capacity Utilization': f"{results['capacity_utilization']:.1%}",
            'Avg Ticket Price': f"${results['avg_price']:.0f}"
        })
    
    strategy_df = pd.DataFrame(strategy_data)
    
    # Color code the optimal strategy
    def highlight_optimal(row):
        if 'Standard Pricing' in row['Strategy']:
            return ['background-color: #e8f4fd'] * len(row)
        return [''] * len(row)
    
    st.dataframe(
        strategy_df.style.apply(highlight_optimal, axis=1),
        hide_index=True,
        use_container_width=True
    )
    
    # Business insights
    st.subheader("💡 Business Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **💰 Revenue Optimization**
        
        The optimal pricing strategy balances ticket price and attendance to maximize total revenue. 
        Small price adjustments can significantly impact profitability.
        """)
    
    with col2:
        st.info("""
        **📊 Demand Drivers**
        
        Weekend games, rivalries, winning streaks, and promotions are key factors that influence attendance. 
        Use these insights for scheduling and marketing.
        """)
    
    with col3:
        st.info("""
        **🎯 Capacity Management**
        
        High-demand games can support premium pricing, while lower-demand games benefit from promotional pricing to boost attendance.
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9rem;'>
        🏀 NBA Game Demand & Dynamic Pricing Recommender | 
        Built with Streamlit, scikit-learn, and XGBoost | 
        Data-driven ticket pricing for maximum revenue
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from regression_analyzer import RegressionAnalyzer
from utils import *

# Page configuration
st.set_page_config(
    page_title="Latin America Historical Data Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data_loader' not in st.session_state:
    st.session_state.data_loader = DataLoader()
if 'regression_analyzer' not in st.session_state:
    st.session_state.regression_analyzer = RegressionAnalyzer()

def main():
    st.title("📊 Latin America Historical Data Analysis")
    st.markdown("**Created by: Brandon Yuquilema**")
    st.markdown("### Polynomial Regression Analysis of Historical Data from Latin American Countries")
    
    # Sidebar controls
    st.sidebar.header("Analysis Controls")
    
    # Data category selection
    categories = [
        "Population",
        "Unemployment Rate",
        "Education Levels",
        "Life Expectancy",
        "Average Wealth",
        "Average Income",
        "Birth Rate",
        "Immigration Rate",
        "Murder Rate"
    ]
    
    selected_category = st.sidebar.selectbox(
        "Select Data Category:",
        categories,
        help="Choose the type of historical data to analyze"
    )
    
    # Country selection
    countries = ["Brazil", "Mexico", "Argentina"]
    selected_countries = st.sidebar.multiselect(
        "Select Countries:",
        countries,
        default=["Brazil", "Mexico", "Argentina"],
        help="Choose one or more countries for analysis"
    )
    
    if not selected_countries:
        st.warning("Please select at least one country to proceed.")
        return
    
    # Time increment selection
    time_increment = st.sidebar.selectbox(
        "Time Increment (years):",
        list(range(1, 11)),
        index=4,
        help="Select the time increment for regression analysis"
    )
    
    # Polynomial degree selection
    poly_degree = st.sidebar.selectbox(
        "Polynomial Degree:",
        list(range(3, 16)),
        index=0,
        help="Select the degree of polynomial regression (3 or higher). Higher degrees fit more complex patterns but may overfit."
    )
    
    # Extrapolation years
    extrapolation_years = st.sidebar.number_input(
        "Extrapolation Years:",
        min_value=0,
        max_value=100,
        value=10,
        step=5,
        help="Number of years to extrapolate into the future (0-100 years)"
    )
    
    # Load data
    with st.spinner("Loading historical data..."):
        data = st.session_state.data_loader.load_data(selected_category, selected_countries)
    
    if data is None or data.empty:
        st.error("Failed to load data. Please try again or select different parameters.")
        return
    
    # Display raw data table
    st.header("📋 Raw Historical Data")
    
    # Make data editable
    edited_data = st.data_editor(
        data,
        width='stretch',
        hide_index=True,
        column_config={
            "Year": st.column_config.NumberColumn("Year", format="%d"),
            **{country: st.column_config.NumberColumn(
                country, 
                format="%.2f",
                help=f"{selected_category} data for {country}"
            ) for country in selected_countries}
        }
    )
    
    # Analysis for each country
    for country in selected_countries:
        st.header(f"🔍 Analysis for {country}")
        
        # Filter data for current country
        country_data = edited_data[['Year', country]].dropna()
        
        if len(country_data) < 4:
            st.warning(f"Insufficient data for {country}. Need at least 4 data points.")
            continue
        
        # Apply time increment filter
        if time_increment > 1:
            country_data = country_data[country_data['Year'] % time_increment == 0]
        
        if len(country_data) < 4:
            st.warning(f"Insufficient data for {country} with {time_increment}-year increment.")
            continue
        
        # Perform regression analysis
        analyzer = st.session_state.regression_analyzer
        results = analyzer.analyze(
            country_data['Year'].values,
            country_data[country].values,
            poly_degree,
            extrapolation_years,
            selected_category,
            country
        )
        
        if results is None:
            st.error(f"Failed to perform regression analysis for {country}")
            continue
        
        # Display results
        display_analysis_results(results, selected_category, country)
    
    # Multi-country comparison
    if len(selected_countries) > 1:
        st.header("🔄 Multi-Country Comparison")
        display_multi_country_comparison(
            edited_data, selected_countries, selected_category, 
            poly_degree, time_increment, extrapolation_years
        )
    
    # US Latin groups comparison (placeholder section)
    st.header("🇺🇸 US Latin Groups Comparison")
    st.info("This section would compare data for different Latin groups in the US. Due to data availability constraints, this feature requires specialized datasets.")
    
    # Print-friendly format option
    if st.button("📄 Generate Print-Friendly Report"):
        generate_print_report(edited_data, selected_countries, selected_category)

def display_analysis_results(results, category, country):
    """Display comprehensive analysis results for a single country"""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Plot the regression
        fig = create_regression_plot(results, category, country)
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        # Display equation and statistics
        st.subheader("Model Statistics")
        st.write(f"**Equation:** {results['equation']}")
        
        # R² Score with interpretation
        r2 = results['r2_score']
        st.write(f"**R² Score:** {r2:.4f}")
        if r2 >= 0.95:
            st.success("✓ Excellent fit - Model explains the data very well")
        elif r2 >= 0.85:
            st.info("✓ Good fit - Model captures most patterns")
        elif r2 >= 0.70:
            st.warning("⚠ Moderate fit - Some patterns may not be captured")
        else:
            st.error("⚠ Poor fit - Consider different degree or more data")
        
        st.write(f"**Polynomial Degree:** {results['degree']}")
        st.write(f"**Data Points:** {len(results['x_data'])}")
        
        # Domain and Range
        st.write(f"**Domain:** [{results['domain'][0]:.0f}, {results['domain'][1]:.0f}]")
        st.write(f"**Range:** [{results['range'][0]:.2f}, {results['range'][1]:.2f}]")
    
    # Function analysis
    st.subheader("📈 Function Analysis")
    
    analysis_col1, analysis_col2 = st.columns(2)
    
    with analysis_col1:
        st.write("**Critical Points:**")
        for point in results['critical_points']:
            st.write(f"- {point}")
        
        st.write("**Increasing/Decreasing Analysis:**")
        for interval in results['monotonic_intervals']:
            st.write(f"- {interval}")
    
    with analysis_col2:
        st.write("**Rate Analysis:**")
        for rate in results['rate_analysis']:
            st.write(f"- {rate}")
        
        st.write("**Historical Conjectures:**")
        for conjecture in results['historical_conjectures']:
            st.write(f"- {conjecture}")
    
    # Extrapolation results
    if results['extrapolation']:
        st.subheader("🔮 Future Predictions")
        st.write(results['extrapolation'])
    
    # Interactive analysis tools
    st.subheader("🛠️ Interactive Analysis Tools")
    
    tool_col1, tool_col2 = st.columns(2)
    
    with tool_col1:
        # Interpolation/Extrapolation tool
        st.write("**Find Value for Specific Year:**")
        target_year = st.number_input(
            f"Enter year for {country}:",
            min_value=1950,
            max_value=2100,
            value=2030,
            key=f"target_year_{country}"
        )
        
        if st.button(f"Calculate for {target_year}", key=f"calc_{country}"):
            predicted_value = results['model'](target_year)
            prediction_type = "interpolation" if results['domain'][0] <= target_year <= results['domain'][1] else "extrapolation"
            st.write(f"**{prediction_type.title()}:** {predicted_value:.2f} ({get_category_unit(category)})")
    
    with tool_col2:
        # Average rate of change tool
        st.write("**Average Rate of Change:**")
        year1 = st.number_input(
            "Start year:",
            min_value=1950,
            max_value=2100,
            value=2000,
            key=f"year1_{country}"
        )
        year2 = st.number_input(
            "End year:",
            min_value=1950,
            max_value=2100,
            value=2020,
            key=f"year2_{country}"
        )
        
        if st.button(f"Calculate Rate", key=f"rate_{country}"):
            if year1 != year2:
                val1 = results['model'](year1)
                val2 = results['model'](year2)
                rate = (val2 - val1) / (year2 - year1)
                st.write(f"**Average Rate:** {rate:.4f} {get_category_unit(category)}/year")
            else:
                st.warning("Please select different years.")

def create_regression_plot(results, category, country):
    """Create an interactive regression plot"""
    
    fig = go.Figure()
    
    # Original data points
    fig.add_trace(go.Scatter(
        x=results['x_data'],
        y=results['y_data'],
        mode='markers',
        name='Historical Data',
        marker=dict(size=8, color='blue'),
        hovertemplate=f'Year: %{{x}}<br>{category}: %{{y:.2f}}<extra></extra>'
    ))
    
    # Regression curve (fitted range)
    fig.add_trace(go.Scatter(
        x=results['x_fitted'],
        y=results['y_fitted'],
        mode='lines',
        name='Regression Model',
        line=dict(color='red', width=3),
        hovertemplate=f'Year: %{{x}}<br>Predicted {category}: %{{y:.2f}}<extra></extra>'
    ))
    
    # Extrapolated curve (if any)
    if len(results['x_extrapolated']) > 0:
        fig.add_trace(go.Scatter(
            x=results['x_extrapolated'],
            y=results['y_extrapolated'],
            mode='lines',
            name='Future Projection',
            line=dict(color='orange', width=3, dash='dash'),
            hovertemplate=f'Year: %{{x}}<br>Projected {category}: %{{y:.2f}}<extra></extra>'
        ))
    
    # Mark critical points
    if results['critical_points_coords']:
        crit_x, crit_y = zip(*results['critical_points_coords'])
        fig.add_trace(go.Scatter(
            x=crit_x,
            y=crit_y,
            mode='markers',
            name='Critical Points',
            marker=dict(size=12, color='green', symbol='diamond'),
            hovertemplate=f'Critical Point<br>Year: %{{x}}<br>{category}: %{{y:.2f}}<extra></extra>'
        ))
    
    fig.update_layout(
        title=f"{category} in {country} - Polynomial Regression Analysis",
        xaxis_title="Year",
        yaxis_title=f"{category} ({get_category_unit(category)})",
        hovermode='x unified',
        showlegend=True,
        height=500
    )
    
    return fig

def display_multi_country_comparison(data, countries, category, degree, time_increment, extrapolation_years):
    """Display multi-country comparison analysis"""
    
    fig = go.Figure()
    colors = ['blue', 'red', 'green', 'purple', 'orange']
    
    analyzer = st.session_state.regression_analyzer
    
    for i, country in enumerate(countries):
        country_data = data[['Year', country]].dropna()
        
        if len(country_data) < 4:
            continue
        
        if time_increment > 1:
            country_data = country_data[country_data['Year'] % time_increment == 0]
        
        if len(country_data) < 4:
            continue
        
        # Analyze each country
        results = analyzer.analyze(
            country_data['Year'].values,
            country_data[country].values,
            degree,
            extrapolation_years,
            category,
            country
        )
        
        if results is None:
            continue
        
        color = colors[i % len(colors)]
        
        # Add data points
        fig.add_trace(go.Scatter(
            x=results['x_data'],
            y=results['y_data'],
            mode='markers',
            name=f'{country} (Data)',
            marker=dict(size=6, color=color),
            showlegend=True
        ))
        
        # Add regression curve
        fig.add_trace(go.Scatter(
            x=results['x_fitted'],
            y=results['y_fitted'],
            mode='lines',
            name=f'{country} (Model)',
            line=dict(color=color, width=2),
            showlegend=True
        ))
        
        # Add extrapolation
        if len(results['x_extrapolated']) > 0:
            fig.add_trace(go.Scatter(
                x=results['x_extrapolated'],
                y=results['y_extrapolated'],
                mode='lines',
                name=f'{country} (Projection)',
                line=dict(color=color, width=2, dash='dash'),
                showlegend=True
            ))
    
    fig.update_layout(
        title=f"Multi-Country Comparison: {category}",
        xaxis_title="Year",
        yaxis_title=f"{category} ({get_category_unit(category)})",
        hovermode='x unified',
        height=600
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Comparison statistics
    st.subheader("Comparison Statistics")
    comparison_stats = []
    
    for country in countries:
        country_data = data[['Year', country]].dropna()
        if len(country_data) >= 4:
            results = analyzer.analyze(
                country_data['Year'].values,
                country_data[country].values,
                degree,
                0,  # No extrapolation for stats
                category,
                country
            )
            if results:
                comparison_stats.append({
                    'Country': country,
                    'R² Score': f"{results['r2_score']:.4f}",
                    'Current Trend': 'Increasing' if results['y_fitted'][-1] > results['y_fitted'][-2] else 'Decreasing',
                    'Data Points': len(results['x_data'])
                })
    
    if comparison_stats:
        st.table(pd.DataFrame(comparison_stats))

def generate_print_report(data, countries, category):
    """Generate a print-friendly report"""
    
    st.header("📄 Print-Friendly Report")
    
    # Report header
    st.markdown(f"""
    ## Historical Data Analysis Report
    
    **Analysis Date:** {pd.Timestamp.now().strftime('%Y-%m-%d')}
    
    **Data Category:** {category}
    
    **Countries Analyzed:** {', '.join(countries)}
    
    **Time Period:** {data['Year'].min():.0f} - {data['Year'].max():.0f}
    
    ---
    """)
    
    # Data summary
    st.subheader("Data Summary")
    summary_stats = data.describe()
    st.table(summary_stats)
    
    # Individual country summaries
    for country in countries:
        country_data = data[['Year', country]].dropna()
        if len(country_data) >= 4:
            st.subheader(f"Summary for {country}")
            
            analyzer = st.session_state.regression_analyzer
            results = analyzer.analyze(
                country_data['Year'].values,
                country_data[country].values,
                3,  # Default degree for report
                10,  # Default extrapolation
                category,
                country
            )
            
            if results:
                st.markdown(f"""
                **Regression Equation:** {results['equation']}
                
                **Model Accuracy (R²):** {results['r2_score']:.4f}
                
                **Key Findings:**
                """)
                
                for point in results['critical_points'][:3]:  # Limit to 3 key points
                    st.markdown(f"- {point}")
                
                st.markdown("---")
    
    st.info("💡 Tip: Use your browser's print function (Ctrl+P) to print this report.")

if __name__ == "__main__":
    main()

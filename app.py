import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# --- Page Configuration ---
st.set_page_config(page_title="Salary Predictor Pro", page_icon="💰", layout="wide")

# --- Custom CSS for Design ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .predict-box {
        background-color: #4F8BF9;
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("⚙️ Model Settings")
st.sidebar.info("Adjust the parameters to see how the model adapts.")
poly_degree = st.sidebar.slider("Polynomial Degree", min_value=1, max_value=6, value=2)

# --- App Title ---
st.title("💰 Salary vs Experience Dashboard")
st.markdown("### Interactive Polynomial Regression Analysis")

# --- Data Loading Logic ---
@st.cache_data
def load_data():
    # In a real scenario, we'd use a file uploader. 
    # Here we create a dummy dataset or expect 'Salary Data.csv'
    try:
        df = pd.read_csv('Salary Data.csv')
        return df
    except:
        # Create dummy data if file is missing for demonstration
        np.random.seed(42)
        X = np.linspace(23, 53, 200).reshape(-1, 1)
        y = 100 * X**2 - 2000 * X + 30000 + np.random.normal(0, 15000, X.shape)
        df = pd.DataFrame({'YearsExperience': X.flatten(), 'Salary': y.flatten()})
        return df

df = load_data()

# --- Data Preprocessing (As per your PDF) ---
# Column 0: X (Experience), Column 1 (or 5 based on your code): y (Salary)
# Note: I'm using the first and last columns based on the logic in your screenshots
X_raw = df.iloc[:, 0:1].values
y_raw = df.iloc[:, -1].values # Using last column as salary

# Handle NaNs as per your code
nan_mask = np.isnan(X_raw).any(axis=1)
X_cleaned = X_raw[~nan_mask]
y_cleaned = y_raw[~nan_mask]

# --- Model Training ---
poly_features = PolynomialFeatures(degree=poly_degree)
X_poly = poly_features.fit_transform(X_cleaned)

model = LinearRegression()
model.fit(X_poly, y_cleaned)

# --- Layout: Main Dashboard ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Regression Visualizer")
    
    # Create Prediction Line
    X_grid = np.arange(min(X_cleaned), max(X_cleaned), 0.1).reshape(-1, 1)
    y_grid_pred = model.predict(poly_features.transform(X_grid))
    
    # Plotly Chart
    fig = go.Figure()
    # Actual Data
    fig.add_trace(go.Scatter(x=X_cleaned.flatten(), y=y_cleaned, 
                             mode='markers', name='Actual Data',
                             marker=dict(color='#FF4B4B', opacity=0.6)))
    # Prediction Curve
    fig.add_trace(go.Scatter(x=X_grid.flatten(), y=y_grid_pred, 
                             mode='lines', name=f'Degree {poly_degree} Fit',
                             line=dict(color='#1F77B4', width=3)))
    
    fig.update_layout(
        xaxis_title="Experience / Level",
        yaxis_title="Salary",
        template="plotly_white",
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🔮 Make a Prediction")
    user_input = st.number_input("Enter Years of Experience:", 
                                 min_value=0.0, max_value=60.0, value=25.0)
    
    # Predict
    prediction_input = poly_features.transform([[user_input]])
    salary_pred = model.predict(prediction_input)[0]
    
    st.markdown("---")
    st.markdown('<div class="predict-box">Estimated Salary</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="predict-box" style="background:none; color:#1F77B4; font-size:40px;">${salary_pred:,.2f}</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.write("**Model Insights:**")
    st.metric("Polynomial Degree", poly_degree)
    st.metric("Data Points", len(X_cleaned))

# --- Data Preview ---
with st.expander("📂 View Raw Data"):
    st.dataframe(df.head(20), use_container_width=True)

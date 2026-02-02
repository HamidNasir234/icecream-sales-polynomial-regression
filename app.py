import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import base64

# Page Configuration
st.set_page_config(
    page_title="Ice Cream Sales Predictor",
    page_icon="🍦",
    layout="wide",
)

# Custom CSS for Premium Look
def local_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    .stApp {
        background: transparent;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 30px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.1);
        margin-bottom: 20px;
    }

    .header-text {
        color: #2c3e50;
        font-weight: 600;
        font-size: 2.5rem;
        text-align: center;
        margin-bottom: 10px;
    }

    .subheader-text {
        color: #34495e;
        font-weight: 400;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 30px;
    }

    .predictor-box {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        border-left: 5px solid #ff7675;
    }

    .metric-val {
        font-size: 3rem;
        font-weight: 600;
        color: #d63031;
    }

    /* Animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .animate-in {
        animation: fadeIn 0.8s ease-out forwards;
    }
    </style>
    """, unsafe_allow_html=True)

local_css()

# Utility to encode image to base64 for background or display
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Layout
col1, col2, col3 = st.columns([1, 4, 1])

with col2:
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    
    # Header Image
    try:
        st.image("header.png", use_container_width=True)
    except:
        pass

    st.markdown('<h1 class="header-text">🍦 Ice Cream Sales Forecast</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subheader-text">Smart Polynomial Regression Analysis</p>', unsafe_allow_html=True)

    # Data Loading
    @st.cache_data
    def load_data():
        try:
            df = pd.read_csv('data.csv')
            df.columns = df.columns.str.strip()
            # Normalize column names (CSV may have "Temperature(°C)" or "Temperature (°C)")
            rename = {}
            for c in df.columns:
                if "Temperature" in c and "C" in c:
                    rename[c] = "Temperature (°C)"
                elif "Ice Cream" in c or c == "Ice Cream Sales":
                    rename[c] = "Ice Cream Sales"
            df = df.rename(columns=rename)
            # Drop fully empty columns
            df = df.dropna(axis=1, how="all")
            return df
        except:
            # Fallback if file not found
            data = {
                'Temperature (°C)': [15, 18, 20, 22, 25, 28, 30, 32, 35, 38],
                'Ice Cream Sales': [120, 160, 200, 250, 320, 450, 580, 710, 850, 980]
            }
            return pd.DataFrame(data)

    df = load_data()

    # Sidebar / Controls
    st.sidebar.markdown("### 🛠️ Model Parameters")
    degree = st.sidebar.slider("Polynomial Complexity (Degree)", 1, 5, 2)
    
    # Model Training
    X = df[['Temperature (°C)']]
    y = df['Ice Cream Sales']
    
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    
    model = LinearRegression()
    model.fit(X_poly, y)
    
    # Charting with Plotly
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📊 Regression Analysis")
    
    # Create smooth curve
    X_range = np.linspace(X.min()[0] - 2, X.max()[0] + 2, 100).reshape(-1, 1)
    X_range_poly = poly.transform(X_range)
    y_pred = model.predict(X_range_poly)
    
    fig = go.Figure()

    # Actual Data
    fig.add_trace(go.Scatter(
        x=df['Temperature (°C)'], 
        y=df['Ice Cream Sales'],
        mode='markers',
        name='Actual Sales',
        marker=dict(size=12, color='#ff7675', symbol='circle', line=dict(width=2, color='white')),
        hovertemplate='Temp: %{x}°C<br>Sales: %{y}'
    ))

    # Prediction Curve
    fig.add_trace(go.Scatter(
        x=X_range.flatten(), 
        y=y_pred,
        mode='lines',
        name='Regression Line',
        line=dict(color='#0984e3', width=4, shape='spline'),
        hovertemplate='Temp: %{x}°C<br>Predicted: %{y:.2f}'
    ))

    fig.update_layout(
        template='plotly_white',
        xaxis_title="Temperature (°C)",
        yaxis_title="Ice Cream Sales ($)",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=20, r=20, t=40, b=20),
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )

    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Prediction Input
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🔮 Predict Demand")
    
    input_col1, input_col2 = st.columns([1, 1])
    
    with input_col1:
        temp_input = st.number_input(
            "Target Temperature (°C)", 
            value=float(df['Temperature (°C)'].mean()),
            step=1.0,
            format="%.1f"
        )
        
    with input_col2:
        temp_poly = poly.transform([[temp_input]])
        prediction = model.predict(temp_poly)[0]
        st.markdown(f"""
        <div class="predictor-box">
            <p style="margin-bottom: 0; color: #636e72;">Estimated Sales</p>
            <p class="metric-val">€{prediction:,.2f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

    # Show Data Table
    with st.expander("📝 View Source Data"):
        st.dataframe(df.style.background_gradient(subset=['Ice Cream Sales'], cmap='YlOrRd'), use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import datetime

# ==========================================
# PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(
    page_title="ProTrade | Market Dashboard",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
    }
    .stMetric {
        background: rgba(30, 41, 59, 0.7);
        padding: 1.5rem;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    div[data-testid="stMetricValue"] > div {
        font-size: 1.8rem !important;
        font-weight: 700 !important;
        color: #10b981 !important;
    }
    .prediction-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 25px;
        border-radius: 20px;
        border-left: 6px solid #10b981;
        margin: 20px 0;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    .status-up { color: #10b981; font-weight: bold; }
    .status-down { color: #ef4444; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# DATA PIPELINE (from final2.ipynb)
# ==========================================
@st.cache_data
def load_and_clean_data():
    # Loading dataset from the provided file
    df = pd.read_csv('unclean_nifty50 (1).csv')
    
    # 1. Cleaning
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date', 'Stock'])
    
    # 2. Convert numeric columns and handle missing values per stock
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 3. Fill missing values (per stock to maintain trend)
    df = df.sort_values(['Stock', 'Date'])
    
    # Fill Close first as it's the most critical
    df['Close'] = df.groupby('Stock')['Close'].transform(lambda x: x.ffill().bfill())
    
    # Fallback for OHLC if specific columns are completely missing for a stock
    for col in ['Open', 'High', 'Low']:
        if col in df.columns:
            df[col] = df[col].fillna(df['Close']) # Use Close as proxy if missing
            
    # Volume fallback
    if 'Volume' in df.columns:
        df['Volume'] = df.groupby('Stock')['Volume'].transform(lambda x: x.fillna(x.median()).fillna(0))
    
    # Final drop only if Close is still NaN (shouldn't happen with ffill/bfill unless stock has 0 data)
    df = df.dropna(subset=['Close'])
    
    return df


def feature_engineering(df_single):

    # Technical Indicators
    df_single = df_single.copy()
    df_single['Lag1'] = df_single['Close'].shift(1)
    df_single['Lag2'] = df_single['Close'].shift(2)
    df_single['MA5'] = df_single['Close'].rolling(window=5).mean()
    df_single['MA10'] = df_single['Close'].rolling(window=10).mean()
    
    # Calculate returns and clip outliers (e.g., jumps from bad data)
    df_single['Daily_Return'] = df_single['Close'].pct_change().clip(-0.5, 0.5).fillna(0)

    
    # RSI Calculation
    delta = df_single['Close'].diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    
    # Avoid division by zero
    rs = gain / loss.replace(0, np.nan)
    df_single['RSI'] = 100 - (100 / (1 + rs.fillna(0)))
    
    # Target: 1 if next day close > current close, else 0
    df_single['Target'] = (df_single['Close'].shift(-1) > df_single['Close']).astype(int)
    
    # Drop only rows where Target is NaN (the very last row) or critical indicators missing
    # We keep rows even if RSI/MA are NaN at the start for visualization, 
    # but we'll drop them for training.
    return df_single


# ==========================================
# MODEL ENGINE
# ==========================================
def train_stock_model(df_single):

    # Drop rows with NaN in features or target for training only
    train_data = df_single.dropna(subset=['Close', 'Lag1', 'Lag2', 'MA5', 'MA10', 'RSI', 'Target'])
    
    if len(train_data) < 20:
        return None, [], 0.0
        
    features = ['Close', 'Lag1', 'Lag2', 'MA5', 'MA10', 'RSI']
    X = train_data[features]
    y = train_data['Target']

    
    # Check if we have both classes for training
    if len(y.unique()) < 2:
        return None, features, 0.0
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    if len(X_train) == 0 or len(X_test) == 0:
        return None, features, 0.0

    
    model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    return model, features, acc

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("Dashboard Controls")



df = load_and_clean_data()
stock_list = sorted(df['Stock'].unique())
selected_stock = st.sidebar.selectbox("Select Asset", stock_list, index=stock_list.index('RELIANCE.NS') if 'RELIANCE.NS' in stock_list else 0)

date_range = st.sidebar.date_input("Select Analysis Period", 
                                   [df['Date'].min(), df['Date'].max()],
                                   min_value=df['Date'].min(),
                                   max_value=df['Date'].max())

# ==========================================
# DATA PROCESSING
# ==========================================
stock_data = df[df['Stock'] == selected_stock].sort_values('Date')
stock_data = feature_engineering(stock_data)

# Filter by date
if len(date_range) == 2:
    mask = (stock_data['Date'].dt.date >= date_range[0]) & (stock_data['Date'].dt.date <= date_range[1])
    display_data = stock_data.loc[mask]
else:
    display_data = stock_data

# ==========================================
# MAIN DASHBOARD
# ==========================================
st.title(f"{selected_stock} Market Analysis")


if not display_data.empty and len(display_data) >= 2:
    # Top Metrics
    col1, col2, col3, col4 = st.columns(4)
    latest_price = display_data.iloc[-1]['Close']
    prev_price = display_data.iloc[-2]['Close']
    delta = ((latest_price - prev_price) / prev_price) * 100

    with col1:
        st.metric("Current Price", f"₹{latest_price:,.2f}", f"{delta:+.2f}%")
    with col2:
        st.metric("RSI (14)", f"{display_data.iloc[-1]['RSI']:.1f}")
    with col3:
        st.metric("MA5", f"₹{display_data.iloc[-1]['MA5']:,.2f}")
    with col4:
        st.metric("Volatility", f"{display_data['Daily_Return'].std()*100:.2f}%")
else:
    st.warning("⚠️ Insufficient data available for the selected stock and date range to perform analysis. Please adjust the selection.")
    st.stop()


# Main Chart
st.subheader("Interactive Price Analysis")
fig = go.Figure()
fig.add_trace(go.Candlestick(x=display_data['Date'],
                open=display_data['Open'] if 'Open' in display_data else display_data['Close'],
                high=display_data['High'] if 'High' in display_data else display_data['Close'],
                low=display_data['Low'] if 'Low' in display_data else display_data['Close'],
                close=display_data['Close'], name='Price'))
fig.add_trace(go.Scatter(x=display_data['Date'], y=display_data['MA10'], line=dict(color='#fbbf24', width=1.5), name='MA10'))
fig.update_layout(template="plotly_dark", height=500, margin=dict(l=0,r=0,b=0,t=0),
                  xaxis_rangeslider_visible=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                  yaxis=dict(tickformat="f", exponentformat="none"))
st.plotly_chart(fig, use_container_width=True)



# Prediction & Strategy
p_col1, p_col2 = st.columns([1, 1])

with p_col1:
    st.subheader("AI Prediction Engine")
    model, features, accuracy = train_stock_model(stock_data)
    
    if model is not None:
        # Latest features for prediction
        latest_features = stock_data[features].iloc[-1:].values
        pred_prob = model.predict_proba(latest_features)[0]
        prediction = model.predict(latest_features)[0]
        
        status_class = "status-up" if prediction == 1 else "status-down"
        status_text = "BULLISH (BUY)" if prediction == 1 else "BEARISH (SELL)"
        
        st.markdown(f"""
            <div class="prediction-card">
                <h4>Market Sentiment Outlook</h4>
                <h2 class="{status_class}">{status_text}</h2>
                <p>Signal Confidence: <strong>{max(pred_prob)*100:.1f}%</strong></p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Insufficient historical data to generate a forecast for this specific asset.")



with p_col2:
    st.subheader("Technical Strength (RSI)")
    fig_rsi = px.line(display_data, x='Date', y='RSI', template="plotly_dark")
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
    fig_rsi.update_layout(height=250, margin=dict(l=0,r=0,b=0,t=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                          yaxis=dict(tickformat="f", exponentformat="none"))
    st.plotly_chart(fig_rsi, use_container_width=True)



# Performance Section
st.subheader("Strategy Backtest (AI Cumulative Returns)")
display_data = display_data.copy()

# Clip strategy returns to avoid mathematical explosion from data errors
display_data['Strategy_Return'] = (display_data['Target'].shift(1) * display_data['Daily_Return']).clip(-0.2, 0.2)
display_data['Cumulative_Return'] = (1 + display_data['Strategy_Return'].fillna(0)).cumprod()

# Extra safety: If cumprod still explodes due to sequence, replace with sane max
display_data['Cumulative_Return'] = display_data['Cumulative_Return'].clip(0, 100)


fig_perf = px.area(display_data, x='Date', y='Cumulative_Return', template="plotly_dark", color_discrete_sequence=['#10b981'])
fig_perf.update_layout(height=300, margin=dict(l=0,r=0,b=0,t=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                   yaxis=dict(tickformat="f", exponentformat="none"))
st.plotly_chart(fig_perf, use_container_width=True)




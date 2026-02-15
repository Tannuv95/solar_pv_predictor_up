#!/usr/bin/env python3
"""
Universal Solar/Energy Power Prediction Dashboard
==================================================
This version automatically adapts to ANY dataset structure!

Features:
- Auto-detects columns in your CSV
- Works with any number of features (5 to 100+)
- Automatically identifies target column
- Trains models on whatever features you have
- Dynamic slider generation
- No code changes needed for new datasets!

Author: ML Analysis Team
Date: February 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Universal Power Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B35;
        text-align: center;
        font-weight: bold;
        padding: 1rem;
        background: linear-gradient(90deg, #FFA500, #FFD700);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_custom_data(uploaded_file):
    """Load any CSV file and auto-detect structure"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # Auto-detect numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove any ID or index-like columns
        numeric_cols = [col for col in numeric_cols if not any(
            keyword in col.lower() for keyword in ['id', 'index', 'unnamed', 'date', 'time']
        )]
        
        return df, numeric_cols
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None, None

def auto_detect_target(df, numeric_cols):
    """Automatically detect the most likely target column"""
    
    # Common target column keywords
    target_keywords = ['power', 'output', 'generation', 'energy', 'target', 
                       'main', 'total', 'kwh', 'mw', 'production', 'yield']
    
    # Check for keyword matches
    for col in numeric_cols:
        if any(keyword in col.lower() for keyword in target_keywords):
            return col
    
    # If no keyword match, use the last numeric column
    return numeric_cols[-1] if numeric_cols else None

@st.cache_resource
def train_models_universal(X_train, y_train, X_test, y_test):
    """Train all models on any dataset"""
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Random Forest': {
            'model': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'scaled': False,
            'color': '#2ecc71'
        },
        'Gradient Boosting': {
            'model': GradientBoostingRegressor(n_estimators=100, max_depth=5, 
                                              learning_rate=0.1, random_state=42),
            'scaled': False,
            'color': '#3498db'
        },
        'Linear Regression': {
            'model': LinearRegression(),
            'scaled': True,
            'color': '#e74c3c'
        },
        'Ridge Regression': {
            'model': Ridge(alpha=1.0),
            'scaled': True,
            'color': '#9b59b6'
        },
        'Lasso Regression': {
            'model': Lasso(alpha=1.0),
            'scaled': True,
            'color': '#f39c12'
        },
        'Decision Tree': {
            'model': DecisionTreeRegressor(max_depth=10, random_state=42),
            'scaled': False,
            'color': '#1abc9c'
        },
        'AdaBoost': {
            'model': AdaBoostRegressor(n_estimators=50, learning_rate=1.0, random_state=42),
            'scaled': False,
            'color': '#34495e'
        },
        'K-Nearest Neighbors': {
            'model': KNeighborsRegressor(n_neighbors=5),
            'scaled': True,
            'color': '#e67e22'
        },
        'Support Vector Machine': {
            'model': SVR(kernel='rbf', C=100, gamma=0.1),
            'scaled': True,
            'color': '#95a5a6'
        }
    }
    
    results = {}
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, (name, config) in enumerate(models.items()):
        status_text.text(f"Training {name}...")
        
        model = config['model']
        
        try:
            if config['scaled']:
                model.fit(X_train_scaled, y_train)
                y_pred_train = model.predict(X_train_scaled)
                y_pred_test = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
            
            r2_train = r2_score(y_train, y_pred_train)
            r2_test = r2_score(y_test, y_pred_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            mae = mean_absolute_error(y_test, y_pred_test)
            
            results[name] = {
                'model': model,
                'scaler': scaler if config['scaled'] else None,
                'scaled': config['scaled'],
                'y_pred_train': y_pred_train,
                'y_pred_test': y_pred_test,
                'r2_train': r2_train,
                'r2_test': r2_test,
                'rmse': rmse,
                'mae': mae,
                'color': config['color']
            }
        except Exception as e:
            st.warning(f"Could not train {name}: {e}")
        
        progress_bar.progress((idx + 1) / len(models))
    
    status_text.text("✅ Training complete!")
    progress_bar.empty()
    status_text.empty()
    
    return results, scaler

def create_dynamic_sliders(feature_cols, df):
    """Create sliders dynamically based on dataset columns"""
    
    input_values = {}
    
    st.subheader("📊 Input Features")
    st.markdown("*Adjust the parameters below to make predictions*")
    
    # Create columns for better layout
    num_cols = min(3, len(feature_cols))
    cols = st.columns(num_cols)
    
    for idx, feature in enumerate(feature_cols):
        col_idx = idx % num_cols
        
        with cols[col_idx]:
            # Get min, max, and default values
            min_val = float(df[feature].min())
            max_val = float(df[feature].max())
            mean_val = float(df[feature].mean())
            
            # Handle edge cases
            if min_val == max_val:
                input_values[feature] = st.number_input(
                    feature,
                    value=mean_val,
                    help=f"Constant value: {mean_val:.2f}"
                )
            else:
                input_values[feature] = st.slider(
                    feature,
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    help=f"Range: {min_val:.2f} to {max_val:.2f}"
                )
    
    return input_values

def main():
    # Header
    st.markdown('<h1 class="main-header">⚡ Universal Power Prediction Dashboard</h1>', 
                unsafe_allow_html=True)
    st.markdown("### 🤖 Works with ANY Dataset - Upload Your Data and Predict!")
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # File uploader
    st.sidebar.markdown("### 📁 Upload Your Dataset")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload any CSV file with numeric columns. One column should be your target (what you want to predict)."
    )
    
    # Instructions
    if not uploaded_file:
        st.info("👈 **Upload your CSV file** in the sidebar to get started!")
        
        st.markdown("""
        ## 📋 How to Use This App
        
        ### Step 1: Prepare Your Data
        Your CSV file should have:
        - ✅ At least one **numeric target column** (what you want to predict)
        - ✅ Multiple **numeric feature columns** (your input variables)
        - ✅ No missing values (or minimal missing data)
        
        ### Step 2: Upload
        - Click "Browse files" in the sidebar
        - Select your CSV file
        - The app will automatically detect your columns
        
        ### Step 3: Configure
        - Select your target column (what to predict)
        - Choose your feature columns (what to predict from)
        - Adjust train/test split
        
        ### Step 4: Train & Predict
        - Click "Train Models"
        - Adjust sliders to make predictions
        - Compare 9 different ML models!
        
        ---
        
        ## 📊 Supported Dataset Examples
        
        ### Solar Power Datasets
        - Power generation with weather data
        - Irradiance, temperature, humidity
        - Any solar-related measurements
        
        ### Energy Datasets  
        - Wind power generation
        - Hydroelectric output
        - Battery performance
        - Energy consumption
        
        ### Any Regression Problem
        - Sales forecasting
        - Price prediction
        - Demand forecasting
        - Performance metrics
        
        ---
        
        ## 🎯 Example CSV Structure
        
        ```
        Temperature,Humidity,WindSpeed,Irradiance,Power
        25.5,60,3.2,800,450
        28.3,55,2.8,850,480
        22.1,70,4.1,750,420
        ...
        ```
        
        The app will:
        - Auto-detect "Power" as target
        - Use other columns as features
        - Create sliders for each feature
        - Train 9 models automatically!
        """)
        
        st.stop()
    
    # Load data
    df, numeric_cols = load_custom_data(uploaded_file)
    
    if df is None or not numeric_cols:
        st.error("Could not load data or no numeric columns found!")
        st.stop()
    
    # Display data info
    st.success(f"✅ Data loaded successfully! {len(df)} rows, {len(numeric_cols)} numeric columns")
    
    with st.expander("📊 View Raw Data"):
        st.dataframe(df.head(20))
        st.write(f"**Shape**: {df.shape}")
        st.write(f"**Columns**: {', '.join(df.columns.tolist())}")
    
    # Column selection
    st.sidebar.markdown("### 🎯 Select Columns")
    
    # Auto-detect target
    auto_target = auto_detect_target(df, numeric_cols)
    target_index = numeric_cols.index(auto_target) if auto_target in numeric_cols else 0
    
    target_col = st.sidebar.selectbox(
        "Target Column (what to predict)",
        numeric_cols,
        index=target_index,
        help="This is what the models will try to predict"
    )
    
    # Feature columns (all except target)
    available_features = [col for col in numeric_cols if col != target_col]
    
    feature_cols = st.sidebar.multiselect(
        "Feature Columns (inputs for prediction)",
        available_features,
        default=available_features,
        help="Select the columns to use as inputs"
    )
    
    if not feature_cols:
        st.warning("⚠️ Please select at least one feature column!")
        st.stop()
    
    # Data split settings
    st.sidebar.markdown("### ⚙️ Model Settings")
    test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100
    random_state = st.sidebar.number_input("Random Seed", 0, 100, 42)
    
    # Prepare data
    X = df[feature_cols].dropna()
    y = df.loc[X.index, target_col]
    
    st.sidebar.success(f"✅ Using {len(feature_cols)} features\n\n✅ {len(X)} samples ready")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    st.sidebar.info(f"📊 Training: {len(X_train)} samples\n\n📊 Testing: {len(X_test)} samples")
    
    # Train button
    if st.sidebar.button("🚀 Train All Models", type="primary"):
        with st.spinner("Training 9 ML models..."):
            results, scaler = train_models_universal(X_train, y_train, X_test, y_test)
            st.session_state['models'] = results
            st.session_state['scaler'] = scaler
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test
            st.session_state['feature_cols'] = feature_cols
            st.session_state['target_col'] = target_col
            st.session_state['df'] = df
    
    # Check if models trained
    if 'models' not in st.session_state:
        st.info("👈 Click '🚀 Train All Models' in the sidebar to begin!")
        
        # Show data statistics
        st.subheader("📊 Dataset Statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(df))
        col2.metric("Features", len(feature_cols))
        col3.metric("Target Column", target_col)
        col4.metric(f"Avg {target_col}", f"{df[target_col].mean():.2f}")
        
        st.dataframe(df[feature_cols + [target_col]].describe())
        st.stop()
    
    # Retrieve from session state
    results = st.session_state['models']
    scaler = st.session_state['scaler']
    X_test = st.session_state['X_test']
    y_test = st.session_state['y_test']
    feature_cols = st.session_state['feature_cols']
    target_col = st.session_state['target_col']
    df = st.session_state['df']
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Live Predictions", 
        "📊 Model Comparison",
        "📈 Performance Analysis",
        "🔍 Feature Importance"
    ])
    
    # Tab 1: Live Predictions
    with tab1:
        st.markdown("## 🎯 Interactive Prediction")
        st.markdown(f"*Adjust parameters to predict **{target_col}***")
        
        # Create dynamic sliders
        input_values = create_dynamic_sliders(feature_cols, df)
        
        # Create input array
        input_data = np.array([[input_values[col] for col in feature_cols]])
        
        # Make predictions
        st.markdown("---")
        st.markdown("### 🔮 Model Predictions")
        
        predictions = {}
        for name, data in results.items():
            try:
                if data['scaled']:
                    input_scaled = data['scaler'].transform(input_data)
                    pred = data['model'].predict(input_scaled)[0]
                else:
                    pred = data['model'].predict(input_data)[0]
                predictions[name] = max(0, pred)
            except:
                predictions[name] = 0
        
        # Display predictions
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Bar chart
            fig = go.Figure()
            
            sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
            models = [p[0] for p in sorted_preds]
            values = [p[1] for p in sorted_preds]
            colors = [results[m]['color'] for m in models]
            
            fig.add_trace(go.Bar(
                y=models,
                x=values,
                orientation='h',
                marker=dict(color=colors),
                text=[f"{v:.2f}" for v in values],
                textposition='outside'
            ))
            
            fig.update_layout(
                title=f"<b>Predicted {target_col} by Model</b>",
                xaxis_title=f"{target_col}",
                yaxis_title="Model",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 Summary")
            
            avg_pred = np.mean(list(predictions.values()))
            
            st.markdown(f"""
            <div class="prediction-box">
                {avg_pred:.2f}<br>
                <span style="font-size: 1rem;">Average Prediction</span>
            </div>
            """, unsafe_allow_html=True)
            
            st.metric("Maximum", f"{max(predictions.values()):.2f}")
            st.metric("Minimum", f"{min(predictions.values()):.2f}")
            st.metric("Range", f"{max(predictions.values()) - min(predictions.values()):.2f}")
            
            best_model = max(predictions.items(), key=lambda x: results[x[0]]['r2_test'])
            st.success(f"🏆 **Best Model**: {best_model[0]}\n\n**Prediction**: {best_model[1]:.2f}")
    
    # Tab 2: Model Comparison
    with tab2:
        st.markdown("## 📊 Model Performance Comparison")
        
        # Metrics table
        metrics_df = pd.DataFrame({
            'Model': list(results.keys()),
            'R² Score': [f"{d['r2_test']:.4f}" for d in results.values()],
            'RMSE': [f"{d['rmse']:.2f}" for d in results.values()],
            'MAE': [f"{d['mae']:.2f}" for d in results.values()]
        }).sort_values('R² Score', ascending=False)
        
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        # Performance charts
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('R² Score', 'RMSE', 'MAE')
        )
        
        models_list = list(results.keys())
        r2_scores = [results[m]['r2_test'] for m in models_list]
        rmse_scores = [results[m]['rmse'] for m in models_list]
        mae_scores = [results[m]['mae'] for m in models_list]
        colors_list = [results[m]['color'] for m in models_list]
        
        fig.add_trace(go.Bar(x=models_list, y=r2_scores, marker_color=colors_list), row=1, col=1)
        fig.add_trace(go.Bar(x=models_list, y=rmse_scores, marker_color=colors_list), row=1, col=2)
        fig.add_trace(go.Bar(x=models_list, y=mae_scores, marker_color=colors_list), row=1, col=3)
        
        fig.update_xaxes(tickangle=45)
        fig.update_layout(height=400, showlegend=False)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Tab 3: Performance Analysis
    with tab3:
        st.markdown("## 📈 Actual vs Predicted Analysis")
        
        best_model_name = max(results.items(), key=lambda x: x[1]['r2_test'])[0]
        
        selected_model = st.selectbox("Select Model", list(results.keys()), 
                                     index=list(results.keys()).index(best_model_name))
        
        model_data = results[selected_model]
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Scatter plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=y_test,
                y=model_data['y_pred_test'],
                mode='markers',
                marker=dict(color=model_data['color'], size=8),
                name='Predictions'
            ))
            fig.add_trace(go.Scatter(
                x=[y_test.min(), y_test.max()],
                y=[y_test.min(), y_test.max()],
                mode='lines',
                line=dict(color='red', dash='dash'),
                name='Perfect Prediction'
            ))
            fig.update_layout(
                title=f"<b>{selected_model}: Actual vs Predicted</b>",
                xaxis_title=f"Actual {target_col}",
                yaxis_title=f"Predicted {target_col}",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Residuals
            residuals = y_test.values - model_data['y_pred_test']
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=residuals,
                marker_color=model_data['color'],
                nbinsx=30
            ))
            fig.update_layout(
                title=f"<b>Residual Distribution</b>",
                xaxis_title="Residual",
                yaxis_title="Frequency",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("R² Score", f"{model_data['r2_test']:.4f}")
        col2.metric("RMSE", f"{model_data['rmse']:.2f}")
        col3.metric("MAE", f"{model_data['mae']:.2f}")
        col4.metric("Mean Residual", f"{np.mean(residuals):.2f}")
    
    # Tab 4: Feature Importance
    with tab4:
        st.markdown("## 🔍 Feature Importance Analysis")
        
        tree_models = [name for name, data in results.items() 
                      if hasattr(data['model'], 'feature_importances_')]
        
        if tree_models:
            selected_model = st.selectbox(
                "Select Model",
                tree_models,
                key='importance_model'
            )
            
            importance = results[selected_model]['model'].feature_importances_
            
            df_importance = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': importance,
                'Importance (%)': importance * 100
            }).sort_values('Importance', ascending=True)
            
            fig = go.Figure(go.Bar(
                x=df_importance['Importance'],
                y=df_importance['Feature'],
                orientation='h',
                marker=dict(
                    color=df_importance['Importance'],
                    colorscale='Viridis'
                )
            ))
            
            fig.update_layout(
                title=f"<b>Feature Importance - {selected_model}</b>",
                xaxis_title="Importance Score",
                yaxis_title="Feature",
                height=max(400, len(feature_cols) * 25)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(df_importance.sort_values('Importance', ascending=False), 
                        use_container_width=True, hide_index=True)
        else:
            st.info("Feature importance is only available for tree-based models (Random Forest, Gradient Boosting, Decision Tree, AdaBoost)")

if __name__ == "__main__":
    main()

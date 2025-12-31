# app.py - Data Analysis App
# A professional Streamlit application for CSV data analysis
# Tech Stack: Streamlit, Pandas, NumPy, Matplotlib, Seaborn

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
from datetime import datetime

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Data Analysis App",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CSS STYLING ====================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3B82F6;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #D1FAE5;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #10B981;
    }
    .info-box {
        background-color: #DBEAFE;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3B82F6;
    }
    .stDataFrame {
        border-radius: 0.5rem;
        overflow: hidden;
    }
    .css-1d391kg {
        padding-top: 2rem;
    }
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        .sub-header {
            font-size: 1.2rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# ==================== HELPER FUNCTIONS ====================
@st.cache_data
def load_data(uploaded_file):
    """Load CSV file with encoding detection"""
    try:
        # Try multiple encodings
        for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding=encoding)
            except UnicodeDecodeError:
                continue
        # If all encodings fail, try without specifying encoding
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None

def clean_data(df):
    """Perform data cleaning operations"""
    if df is None or df.empty:
        return df
    
    original_shape = df.shape
    
    # Remove duplicate rows
    df_clean = df.drop_duplicates()
    duplicates_removed = original_shape[0] - df_clean.shape[0]
    
    # Fix data types - try to convert object columns to datetime or numeric
    for col in df_clean.select_dtypes(include=['object']).columns:
        # Try to convert to datetime
        try:
            df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
            # If conversion successful but all are NaT, revert
            if df_clean[col].isna().all():
                df_clean[col] = df[col].astype(str)
        except:
            # Try to convert to numeric
            try:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            except:
                pass
    
    # Handle missing values based on data type
    for col in df_clean.columns:
        if df_clean[col].isna().any():
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            elif pd.api.types.is_datetime64_any_dtype(df_clean[col]):
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else pd.NaT)
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown')
    
    return df_clean, original_shape, duplicates_removed

def get_column_types(df):
    """Categorize columns by data type"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime', 'datetimetz']).columns.tolist()
    
    return numeric_cols, categorical_cols, datetime_cols

def generate_visualizations(df, numeric_cols, categorical_cols, datetime_cols):
    """Generate automatic visualizations based on data types"""
    figures = []
    
    # Create tabs for different visualization sections
    if numeric_cols:
        # Histograms for numeric columns (limit to first 6)
        fig1, axes1 = plt.subplots(2, 3, figsize=(15, 10))
        axes1 = axes1.flatten()
        for idx, col in enumerate(numeric_cols[:6]):
            axes1[idx].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
            axes1[idx].set_title(f'Histogram of {col}')
            axes1[idx].set_xlabel(col)
            axes1[idx].set_ylabel('Frequency')
        plt.tight_layout()
        figures.append(("Histograms (Numeric Data)", fig1))
        
        # Box plots for numeric columns
        fig2, axes2 = plt.subplots(1, min(3, len(numeric_cols)), figsize=(15, 5))
        if len(numeric_cols) == 1:
            axes2 = [axes2]
        for idx, col in enumerate(numeric_cols[:3]):
            axes2[idx].boxplot(df[col].dropna())
            axes2[idx].set_title(f'Box Plot of {col}')
            axes2[idx].set_ylabel(col)
        plt.tight_layout()
        figures.append(("Box Plots (Numeric Data)", fig2))
    
    if categorical_cols:
        # Bar charts for categorical columns (limit to first 3)
        fig3, axes3 = plt.subplots(1, min(3, len(categorical_cols)), figsize=(15, 5))
        if len(categorical_cols) == 1:
            axes3 = [axes3]
        for idx, col in enumerate(categorical_cols[:3]):
            top_categories = df[col].value_counts().head(10)
            axes3[idx].bar(top_categories.index.astype(str), top_categories.values)
            axes3[idx].set_title(f'Top 10 Categories in {col}')
            axes3[idx].set_xlabel(col)
            axes3[idx].set_ylabel('Count')
            axes3[idx].tick_params(axis='x', rotation=45)
        plt.tight_layout()
        figures.append(("Bar Charts (Categorical Data)", fig3))
    
    if len(numeric_cols) > 1:
        # Correlation heatmap
        fig4, ax4 = plt.subplots(figsize=(10, 8))
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, ax=ax4, square=True, cbar_kws={"shrink": 0.8})
        ax4.set_title('Correlation Heatmap')
        figures.append(("Correlation Heatmap", fig4))
    
    if datetime_cols and numeric_cols:
        # Time series plot (first datetime column vs first numeric column)
        fig5, ax5 = plt.subplots(figsize=(12, 6))
        datetime_col = datetime_cols[0]
        numeric_col = numeric_cols[0]
        ax5.plot(df[datetime_col], df[numeric_col], marker='o', markersize=3, linewidth=1)
        ax5.set_xlabel(datetime_col)
        ax5.set_ylabel(numeric_col)
        ax5.set_title(f'{numeric_col} over Time')
        ax5.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        figures.append(("Time Series Plot", fig5))
    
    return figures

# ==================== SIDEBAR ====================
with st.sidebar:
    st.title("📊 Data Analysis App")
    st.markdown("---")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload CSV File", 
        type=['csv'],
        help="Upload any CSV file for analysis"
    )
    
    st.markdown("---")
    st.markdown("### Data Cleaning Options")
    
    auto_clean = st.checkbox("Auto-clean data", value=True, 
                           help="Automatically handle missing values, duplicates, and data types")
    
    st.markdown("---")
    st.markdown("### Visualization Settings")
    
    plot_theme = st.selectbox(
        "Plot Theme",
        ["default", "darkgrid", "whitegrid", "dark", "white", "ticks"],
        index=0
    )
    
    color_palette = st.selectbox(
        "Color Palette",
        ["viridis", "plasma", "coolwarm", "Set2", "tab20c"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This app provides:
    - CSV file upload & preview
    - Automatic data cleaning
    - Exploratory Data Analysis (EDA)
    - Interactive visualizations
    - Professional reporting
    """)

# ==================== MAIN CONTENT ====================
st.markdown('<h1 class="main-header">📊 Data Analysis App</h1>', unsafe_allow_html=True)
st.markdown("Upload a CSV file to perform automated data analysis and visualization")

# Initialize session state for data
if 'df_clean' not in st.session_state:
    st.session_state.df_clean = None
if 'df_original' not in st.session_state:
    st.session_state.df_original = None

# File upload and processing
if uploaded_file is not None:
    # Load data
    with st.spinner("Loading data..."):
        df = load_data(uploaded_file)
    
    if df is not None and not df.empty:
        st.session_state.df_original = df.copy()
        
        # Store file info
        file_details = {
            "Filename": uploaded_file.name,
            "File size": f"{uploaded_file.size / 1024:.2f} KB",
            "Upload time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Data preview section
        with st.expander("📁 File Details & Data Preview", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", df.shape[0])
            with col2:
                st.metric("Columns", df.shape[1])
            with col3:
                st.metric("Missing Values", df.isna().sum().sum())
            
            st.dataframe(df.head(100), use_container_width=True)
        
        # Data cleaning section
        if auto_clean:
            with st.spinner("Cleaning data..."):
                df_clean, original_shape, duplicates_removed = clean_data(df)
                st.session_state.df_clean = df_clean
            
            with st.expander("🔧 Data Cleaning Report", expanded=True):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Original Rows", original_shape[0])
                    st.metric("Columns", original_shape[1])
                with col2:
                    st.metric("Cleaned Rows", df_clean.shape[0])
                    st.metric("Duplicates Removed", duplicates_removed)
                with col3:
                    st.metric("Missing Values Before", df.isna().sum().sum())
                    st.metric("Missing Values After", df_clean.isna().sum().sum())
                
                if duplicates_removed > 0:
                    st.success(f"✅ Removed {duplicates_removed} duplicate rows")
                
                # Show sample of cleaned data
                st.markdown("#### Cleaned Data Sample")
                st.dataframe(df_clean.head(10), use_container_width=True)
        else:
            df_clean = df
            st.session_state.df_clean = df_clean
        
        # EDA Section
        st.markdown('<h2 class="sub-header">📈 Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        # Create tabs for different EDA sections
        eda_tabs = st.tabs(["Dataset Overview", "Column Analysis", "Statistics"])
        
        with eda_tabs[0]:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Rows", df_clean.shape[0])
                st.metric("Total Columns", df_clean.shape[1])
            with col2:
                st.metric("Memory Usage", f"{df_clean.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
                st.metric("Unique Rows", df_clean.drop_duplicates().shape[0])
            
            # Column data types
            st.markdown("#### Column Data Types")
            dtype_summary = pd.DataFrame({
                'Column': df_clean.columns,
                'Data Type': df_clean.dtypes.astype(str),
                'Non-Null Count': df_clean.count().values,
                'Null Count': df_clean.isnull().sum().values
            })
            st.dataframe(dtype_summary, use_container_width=True)
        
        with eda_tabs[1]:
            # Column selector for detailed analysis
            selected_column = st.selectbox("Select a column for detailed analysis:", df_clean.columns)
            
            if selected_column:
                col = df_clean[selected_column]
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Data Type", str(col.dtype))
                    st.metric("Unique Values", col.nunique())
                
                with col2:
                    st.metric("Missing Values", col.isna().sum())
                    if pd.api.types.is_numeric_dtype(col):
                        st.metric("Mean", f"{col.mean():.2f}")
                
                with col3:
                    if pd.api.types.is_numeric_dtype(col):
                        st.metric("Min", f"{col.min():.2f}")
                        st.metric("Max", f"{col.max():.2f}")
                
                # Value counts for categorical
                if pd.api.types.is_object_dtype(col) or pd.api.types.is_categorical_dtype(col):
                    st.markdown("#### Value Counts (Top 10)")
                    value_counts = col.value_counts().head(10)
                    st.dataframe(value_counts)
                elif pd.api.types.is_numeric_dtype(col):
                    st.markdown("#### Distribution Summary")
                    st.dataframe(col.describe())
        
        with eda_tabs[2]:
            st.markdown("#### Summary Statistics")
            st.dataframe(df_clean.describe(include='all').T.round(2), use_container_width=True)
            
            # Additional statistics for numeric columns
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                st.markdown("#### Correlation Matrix")
                corr_matrix = df_clean[numeric_cols].corr().round(2)
                st.dataframe(corr_matrix, use_container_width=True)
        
        # Visualization Section
        st.markdown('<h2 class="sub-header">📊 Visualizations</h2>', unsafe_allow_html=True)
        
        # Set plot style
        sns.set_style(plot_theme)
        sns.set_palette(color_palette)
        
        # Automatic visualizations
        numeric_cols, categorical_cols, datetime_cols = get_column_types(df_clean)
        
        if numeric_cols or categorical_cols or datetime_cols:
            with st.spinner("Generating visualizations..."):
                figures = generate_visualizations(df_clean, numeric_cols, categorical_cols, datetime_cols)
            
            if figures:
                # Display figures in tabs
                viz_tabs = st.tabs([title for title, _ in figures])
                
                for tab_idx, (title, fig) in enumerate(figures):
                    with viz_tabs[tab_idx]:
                        st.pyplot(fig)
                        # Add download button for figure
                        buf = io.BytesIO()
                        fig.savefig(buf, format="png", dpi=300, bbox_inches='tight')
                        st.download_button(
                            label=f"Download {title}",
                            data=buf.getvalue(),
                            file_name=f"{title.lower().replace(' ', '_')}.png",
                            mime="image/png",
                            key=f"download_{tab_idx}"
                        )
            else:
                st.info("No visualizations could be generated. Please check your data.")
        
        # Custom Visualization Section
        st.markdown('<h3 class="sub-header">🎨 Custom Visualization</h3>', unsafe_allow_html=True)
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            x_axis = st.selectbox("Select X-axis column:", df_clean.columns, key="x_axis")
            plot_type = st.selectbox("Select plot type:", 
                                    ["Histogram", "Bar Plot", "Line Plot", "Scatter Plot", "Box Plot"])
        
        with viz_col2:
            if plot_type in ["Scatter Plot", "Line Plot"]:
                y_axis = st.selectbox("Select Y-axis column:", 
                                     numeric_cols if numeric_cols else df_clean.columns, 
                                     key="y_axis")
            else:
                y_axis = None
        
        if st.button("Generate Custom Plot", type="primary"):
            fig, ax = plt.subplots(figsize=(10, 6))
            
            try:
                if plot_type == "Histogram" and pd.api.types.is_numeric_dtype(df_clean[x_axis]):
                    ax.hist(df_clean[x_axis].dropna(), bins=30, edgecolor='black', alpha=0.7)
                    ax.set_xlabel(x_axis)
                    ax.set_ylabel('Frequency')
                    ax.set_title(f'Histogram of {x_axis}')
                
                elif plot_type == "Bar Plot":
                    top_values = df_clean[x_axis].value_counts().head(15)
                    ax.bar(top_values.index.astype(str), top_values.values)
                    ax.set_xlabel(x_axis)
                    ax.set_ylabel('Count')
                    ax.set_title(f'Bar Plot of {x_axis}')
                    plt.xticks(rotation=45, ha='right')
                
                elif plot_type == "Line Plot" and y_axis:
                    if pd.api.types.is_datetime64_any_dtype(df_clean[x_axis]):
                        ax.plot(df_clean[x_axis], df_clean[y_axis], marker='o', markersize=3)
                    else:
                        ax.plot(df_clean[x_axis], df_clean[y_axis], marker='o', markersize=3)
                    ax.set_xlabel(x_axis)
                    ax.set_ylabel(y_axis)
                    ax.set_title(f'{y_axis} vs {x_axis}')
                    plt.xticks(rotation=45, ha='right')
                
                elif plot_type == "Scatter Plot" and y_axis:
                    ax.scatter(df_clean[x_axis], df_clean[y_axis], alpha=0.6)
                    ax.set_xlabel(x_axis)
                    ax.set_ylabel(y_axis)
                    ax.set_title(f'{y_axis} vs {x_axis} (Scatter)')
                
                elif plot_type == "Box Plot" and pd.api.types.is_numeric_dtype(df_clean[x_axis]):
                    ax.boxplot(df_clean[x_axis].dropna())
                    ax.set_ylabel(x_axis)
                    ax.set_title(f'Box Plot of {x_axis}')
                
                else:
                    st.warning(f"Plot type '{plot_type}' is not suitable for the selected data.")
                    st.stop()
                
                plt.tight_layout()
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error generating plot: {str(e)}")
        
        # Data Export Section
        st.markdown('<h2 class="sub-header">📥 Export Results</h2>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Export cleaned data
            if st.session_state.df_clean is not None:
                csv = df_clean.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Cleaned Data (CSV)",
                    data=csv,
                    file_name="cleaned_data.csv",
                    mime="text/csv",
                    type="primary"
                )
        
        with col2:
            # Export statistics
            if numeric_cols:
                stats = df_clean[numeric_cols].describe().round(2)
                csv_stats = stats.to_csv().encode('utf-8')
                st.download_button(
                    label="Download Statistics (CSV)",
                    data=csv_stats,
                    file_name="data_statistics.csv",
                    mime="text/csv"
                )
        
        with col3:
            # Export summary report
            if st.button("Generate Analysis Report"):
                report = f"""
                Data Analysis Report
                ====================
                
                File: {uploaded_file.name}
                Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                
                Dataset Summary:
                - Original Shape: {df.shape}
                - Cleaned Shape: {df_clean.shape}
                - Columns: {', '.join(df_clean.columns.tolist())}
                
                Data Types:
                - Numeric Columns: {len(numeric_cols)}
                - Categorical Columns: {len(categorical_cols)}
                - Datetime Columns: {len(datetime_cols)}
                
                Missing Values:
                - Before Cleaning: {df.isna().sum().sum()}
                - After Cleaning: {df_clean.isna().sum().sum()}
                
                Key Statistics:
                {df_clean.describe().to_string()}
                """
                
                st.download_button(
                    label="Download Report (TXT)",
                    data=report,
                    file_name="analysis_report.txt",
                    mime="text/plain"
                )
    
    else:
        st.error("The uploaded file is empty or could not be loaded. Please upload a valid CSV file.")

else:
    # Welcome screen when no file is uploaded
    st.markdown("""
    <div class="info-box">
        <h3>📤 Upload a CSV file to get started!</h3>
        <p>This app will automatically:</p>
        <ul>
            <li>Clean your data (handle missing values, remove duplicates)</li>
            <li>Perform exploratory data analysis (EDA)</li>
            <li>Generate insightful visualizations</li>
            <li>Provide downloadable reports</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Sample data demonstration
    st.markdown("### 🎯 Try with Sample Data")
    
    if st.button("Load Sample Dataset"):
        # Create sample data
        np.random.seed(42)
        sample_data = pd.DataFrame({
            'Date': pd.date_range('2023-01-01', periods=100),
            'Sales': np.random.normal(1000, 200, 100).cumsum(),
            'Customers': np.random.randint(50, 200, 100),
            'Product_Category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Books'], 100),
            'Region': np.random.choice(['North', 'South', 'East', 'West'], 100),
            'Rating': np.random.uniform(1, 5, 100),
            'Temperature': np.random.normal(25, 5, 100),
            'Revenue': np.random.exponential(500, 100)
        })
        
        # Add some missing values for demonstration
        sample_data.loc[10:15, 'Sales'] = np.nan
        sample_data.loc[20:25, 'Customers'] = np.nan
        
        # Display sample data
        st.dataframe(sample_data.head(10), use_container_width=True)
        
        st.info("This is sample data. Upload your own CSV file to analyze your data!")

# ==================== FOOTER ====================
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #6B7280; padding: 1rem;">
        <p>Data Analysis App • Built with Streamlit • Professional Data Analysis Tool</p>
        <p>Supports any CSV file • Automatic cleaning • Interactive visualizations</p>
    </div>
    """,
    unsafe_allow_html=True
)
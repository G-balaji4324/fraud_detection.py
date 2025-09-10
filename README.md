# fraud_detection.py
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import random
import time
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    .alert-high {
        background-color: #ffcccc;
        padding: 0.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ff4b4b;
    }
    .alert-medium {
        background-color: #fff6cc;
        padding: 0.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
    }
    .fraud-transaction {
        background-color: #ffcccc !important;
    }
    .suspicious-transaction {
        background-color: #fff6cc !important;
    }
</style>
""", unsafe_allow_html=True)

class FraudDetectionSystem:
    def __init__(self):
        self.transactions = pd.DataFrame()
        self.model = IsolationForest(contamination=0.1, random_state=42)
        self.scaler = StandardScaler()
        self.initialize_data()
        
    def initialize_data(self):
        """Generate synthetic transaction data for demonstration"""
        np.random.seed(42)
        n_transactions = 1000
        
        # Generate transaction data
        transactions = {
            'transaction_id': range(1, n_transactions + 1),
            'timestamp': [datetime.now() - timedelta(minutes=random.randint(1, 10000)) for _ in range(n_transactions)],
            'amount': np.round(np.random.exponential(100, n_transactions), 2),
            'merchant': [f"Merchant_{random.randint(1, 50)}" for _ in range(n_transactions)],
            'category': [random.choice(['Retail', 'Food', 'Travel', 'Entertainment', 'Services']) for _ in range(n_transactions)],
            'customer_id': [f"CUST_{random.randint(1000, 9999)}" for _ in range(n_transactions)],
            'location': [random.choice(['New York', 'London', 'Tokyo', 'Sydney', 'Paris']) for _ in range(n_transactions)],
            'device': [random.choice(['Mobile', 'Desktop', 'Tablet']) for _ in range(n_transactions)],
            'ip_address': [f"{random.randint(100, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}" for _ in range(n_transactions)],
        }
        
        self.transactions = pd.DataFrame(transactions)
        
        # Mark some transactions as fraudulent (about 5%)
        fraud_indices = random.sample(range(n_transactions), 50)
        self.transactions['is_fraud'] = 0
        self.transactions.loc[fraud_indices, 'is_fraud'] = 1
        
        # Make fraudulent transactions have unusual patterns
        self.transactions.loc[fraud_indices, 'amount'] = np.round(
            self.transactions.loc[fraud_indices, 'amount'] * random.uniform(2, 10), 2
        )
        
        # Add some velocity features (number of transactions in last hour)
        self.transactions = self.transactions.sort_values('timestamp').reset_index(drop=True)
        self.transactions['transactions_last_hour'] = 0
        
        for i, row in self.transactions.iterrows():
            time_threshold = row['timestamp'] - timedelta(hours=1)
            recent_count = self.transactions[
                (self.transactions['customer_id'] == row['customer_id']) &
                (self.transactions['timestamp'] > time_threshold) &
                (self.transactions['timestamp'] < row['timestamp'])
            ].shape[0]
            self.transactions.at[i, 'transactions_last_hour'] = recent_count
            
        # Train the model
        self.train_model()
    
    def train_model(self):
        """Train the fraud detection model"""
        # Prepare features
        features = self.transactions[['amount', 'transactions_last_hour']].copy()
        features['amount'] = np.log1p(features['amount'])
        
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Train model
        self.model.fit(features_scaled)
        
        # Predict anomalies
        predictions = self.model.predict(features_scaled)
        self.transactions['anomaly_score'] = self.model.decision_function(features_scaled)
        self.transactions['fraud_probability'] = 1 / (1 + np.exp(-self.transactions['anomaly_score'] * 10))
        
        # Mark high probability as predicted fraud
        self.transactions['predicted_fraud'] = (self.transactions['fraud_probability'] > 0.7).astype(int)
    
    def get_dashboard_metrics(self):
        """Calculate metrics for the dashboard"""
        total_transactions = len(self.transactions)
        fraud_transactions = self.transactions['is_fraud'].sum()
        detected_fraud = self.transactions[(self.transactions['is_fraud'] == 1) & 
                                          (self.transactions['predicted_fraud'] == 1)].shape[0]
        false_positives = self.transactions[(self.transactions['is_fraud'] == 0) & 
                                           (self.transactions['predicted_fraud'] == 1)].shape[0]
        
        precision = detected_fraud / (detected_fraud + false_positives) if (detected_fraud + false_positives) > 0 else 0
        recall = detected_fraud / fraud_transactions if fraud_transactions > 0 else 0
        
        return {
            'total_transactions': total_transactions,
            'fraud_transactions': fraud_transactions,
            'detected_fraud': detected_fraud,
            'false_positives': false_positives,
            'precision': precision,
            'recall': recall
        }
    
    def get_recent_transactions(self, n=10):
        """Get most recent transactions"""
        return self.transactions.sort_values('timestamp', ascending=False).head(n)
    
    def get_high_risk_transactions(self, n=10):
        """Get transactions with highest fraud probability"""
        return self.transactions.sort_values('fraud_probability', ascending=False).head(n)

# Initialize the fraud detection system
if 'fds' not in st.session_state:
    st.session_state.fds = FraudDetectionSystem()

fds = st.session_state.fds

# Sidebar
st.sidebar.title("Fraud Detection Settings")
st.sidebar.subheader("Detection Sensitivity")
sensitivity = st.sidebar.slider("Fraud threshold", 0.1, 1.0, 0.7, 0.05)

st.sidebar.subheader("Filters")
show_fraud_only = st.sidebar.checkbox("Show only fraudulent transactions")
min_amount = st.sidebar.number_input("Minimum amount", value=0)
max_amount = st.sidebar.number_input("Maximum amount", value=1000)

# Main content
st.markdown('<h1 class="main-header">Fraud Detection System</h1>', unsafe_allow_html=True)

# Dashboard metrics
metrics = fds.get_dashboard_metrics()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Total Transactions", metrics['total_transactions'])
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Fraudulent Transactions", metrics['fraud_transactions'], 
              f"{metrics['fraud_transactions']/metrics['total_transactions']*100:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Detected Fraud", metrics['detected_fraud'], 
              f"Recall: {metrics['recall']*100:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("False Positives", metrics['false_positives'], 
              f"Precision: {metrics['precision']*100:.2f}%")
    st.markdown('</div>', unsafe_allow_html=True)

# Charts and visualizations
st.subheader("Transaction Analysis")

col1, col2 = st.columns(2)

with col1:
    # Fraud by category
    fraud_by_category = fds.transactions[fds.transactions['is_fraud'] == 1]['category'].value_counts()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(fraud_by_category.values, labels=fraud_by_category.index, autopct='%1.1f%%')
    ax.set_title('Fraud Distribution by Category')
    st.pyplot(fig)

with col2:
    # Amount distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(data=fds.transactions, x='amount', hue='is_fraud', bins=30, ax=ax, kde=True)
    ax.set_xlim(0, 500)
    ax.set_title('Transaction Amount Distribution (Fraud vs Normal)')
    st.pyplot(fig)

# Recent transactions
st.subheader("Recent Transactions")
recent_transactions = fds.get_recent_transactions(20)

# Apply filters
if show_fraud_only:
    recent_transactions = recent_transactions[recent_transactions['predicted_fraud'] == 1]
recent_transactions = recent_transactions[
    (recent_transactions['amount'] >= min_amount) & 
    (recent_transactions['amount'] <= max_amount)
]

# Style the dataframe
def color_fraudulent_rows(row):
    if row['is_fraud'] == 1:
        return ['background-color: #ffcccc'] * len(row)
    elif row['predicted_fraud'] == 1:
        return ['background-color: #fff6cc'] * len(row)
    else:
        return [''] * len(row)

styled_recent = recent_transactions[['timestamp', 'amount', 'merchant', 'category', 
                                     'customer_id', 'fraud_probability', 'is_fraud', 'predicted_fraud']].style.apply(
    color_fraudulent_rows, axis=1
).format({'fraud_probability': '{:.2%}', 'amount': '${:.2f}'})

st.dataframe(styled_recent, use_container_width=True)

# High-risk transactions
st.subheader("High-Risk Transactions")
high_risk = fds.get_high_risk_transactions(10)

for _, transaction in high_risk.iterrows():
    if transaction['predicted_fraud'] == 1:
        if transaction['is_fraud'] == 1:
            alert_class = "alert-high"
            status = "CONFIRMED FRAUD"
        else:
            alert_class = "alert-medium"
            status = "SUSPICIOUS TRANSACTION"
        
        st.markdown(f"""
        <div class="{alert_class}">
            <h4>{status} - Probability: {transaction['fraud_probability']:.2%}</h4>
            <p><strong>Amount:</strong> ${transaction['amount']:.2f} | <strong>Merchant:</strong> {transaction['merchant']} | 
            <strong>Category:</strong> {transaction['category']} | <strong>Customer:</strong> {transaction['customer_id']}</p>
            <p><strong>Time:</strong> {transaction['timestamp'].strftime('%Y-%m-%d %H:%M:%S')} | 
            <strong>Location:</strong> {transaction['location']} | <strong>Device:</strong> {transaction['device']}</p>
        </div>
        """, unsafe_allow_html=True)

# Real-time monitoring
st.subheader("Real-time Monitoring")
if st.button("Simulate Real-time Transactions"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(10):
        # Simulate new transactions
        new_transaction = {
            'transaction_id': len(fds.transactions) + i + 1,
            'timestamp': datetime.now(),
            'amount': np.round(np.random.exponential(100), 2),
            'merchant': f"Merchant_{random.randint(1, 50)}",
            'category': random.choice(['Retail', 'Food', 'Travel', 'Entertainment', 'Services']),
            'customer_id': f"CUST_{random.randint(1000, 9999)}",
            'location': random.choice(['New York', 'London', 'Tokyo', 'Sydney', 'Paris']),
            'device': random.choice(['Mobile', 'Desktop', 'Tablet']),
            'ip_address': f"{random.randint(100, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}",
            'is_fraud': 0,
            'transactions_last_hour': 0
        }
        
        # Occasionally make it fraudulent
        if random.random() < 0.2:
            new_transaction['is_fraud'] = 1
            new_transaction['amount'] = new_transaction['amount'] * random.uniform(3, 8)
        
        # Add to transactions
        fds.transactions = pd.concat([fds.transactions, pd.DataFrame([new_transaction])], ignore_index=True)
        
        # Update model
        fds.train_model()
        
        # Update progress
        progress_bar.progress((i + 1) / 10)
        status_text.text(f"Processing transaction {i+1}/10...")
        time.sleep(0.5)
    
    status_text.text("Real-time simulation complete!")
    st.rerun()

# Model performance
st.subheader("Model Performance")
col1, col2 = st.columns(2)

with col1:
    # Confusion matrix
    cm_data = pd.crosstab(
        fds.transactions['is_fraud'], 
        fds.transactions['predicted_fraud'],
        rownames=['Actual'], 
        colnames=['Predicted']
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title('Confusion Matrix')
    st.pyplot(fig)

with col2:
    # ROC curve (simplified)
    fraud_probs = fds.transactions['fraud_probability']
    actual_fraud = fds.transactions['is_fraud']
    
    thresholds = np.linspace(0, 1, 100)
    tpr = []
    fpr = []
    
    for threshold in thresholds:
        predicted = (fraud_probs > threshold).astype(int)
        tp = ((predicted == 1) & (actual_fraud == 1)).sum()
        fn = ((predicted == 0) & (actual_fraud == 1)).sum()
        fp = ((predicted == 1) & (actual_fraud == 0)).sum()
        tn = ((predicted == 0) & (actual_fraud == 0)).sum()
        
        tpr.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
        fpr.append(fp / (fp + tn) if (fp + tn) > 0 else 0)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label='ROC Curve')
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**Fraud Detection System** v1.0 | Powered by Machine Learning")

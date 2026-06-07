import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Supply Chain Analytics", layout="wide")

@st.cache_data
def load_data():
    return pd.read_parquet('cleaned_data.parquet')

st.title("📦 Supply Chain Analytics Dashboard")
st.markdown("Analyze sales performance, delivery risks, and potential fraud from the DataCo Supply Chain dataset.")

with st.spinner("Loading Data..."):
    df = load_data()

tabs = st.tabs(["📊 Sales Overview", "🚚 Delivery & Risks", "⚠️ Fraud Analysis"])

with tabs[0]:
    st.header("Sales Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sales", f"${df['sales'].sum():,.2f}")
    col2.metric("Total Orders", f"{df['order_id'].nunique():,}")
    col3.metric("Avg Benefit Per Order", f"${df['benefit_per_order'].mean():,.2f}")
    col4.metric("Unique Customers", f"{df['customer_id'].nunique():,}")

    st.markdown("---")
    
    col_a, col_b = st.columns(2)
    with col_a:
        sales_by_cat = df.groupby('category_name')['sales'].sum().reset_index().sort_values('sales', ascending=False).head(10)
        fig = px.bar(sales_by_cat, x='sales', y='category_name', orientation='h', title='Top 10 Categories by Sales')
        st.plotly_chart(fig, use_container_width=True)
    
    with col_b:
        sales_by_region = df.groupby('order_region')['sales'].sum().reset_index().sort_values('sales', ascending=False).head(10)
        fig2 = px.bar(sales_by_region, x='sales', y='order_region', orientation='h', title='Top 10 Regions by Sales')
        st.plotly_chart(fig2, use_container_width=True)

with tabs[1]:
    st.header("Delivery & Shipping Risks")
    
    col1, col2 = st.columns(2)
    with col1:
        delivery_status = df['delivery_status'].value_counts().reset_index()
        delivery_status.columns = ['Status', 'Count']
        fig3 = px.pie(delivery_status, values='Count', names='Status', title='Delivery Status Distribution', hole=0.4)
        st.plotly_chart(fig3, use_container_width=True)
        
    with col2:
        late_risk = df['late_delivery_risk'].value_counts().reset_index()
        late_risk.columns = ['Late Risk', 'Count']
        late_risk['Late Risk'] = late_risk['Late Risk'].map({0: 'No Risk', 1: 'Late Risk'})
        fig4 = px.pie(late_risk, values='Count', names='Late Risk', title='Late Delivery Risk Proportion', hole=0.4)
        st.plotly_chart(fig4, use_container_width=True)
        
    st.markdown("### Average Shipping Days by Mode")
    shipping_days = df.groupby('shipping_mode')[['shipping_days_scheduled', 'shipping_days_real']].mean().reset_index()
    fig5 = px.bar(shipping_days, x='shipping_mode', y=['shipping_days_scheduled', 'shipping_days_real'], barmode='group', title='Scheduled vs Real Shipping Days')
    st.plotly_chart(fig5, use_container_width=True)

with tabs[2]:
    st.header("Fraud Analysis")
    
    fraud_df = df[df['order_status'] == 'SUSPECTED_FRAUD']
    st.warning(f"Found {len(fraud_df):,} suspected fraud transactions out of {len(df):,} total.")
    
    col1, col2 = st.columns(2)
    with col1:
        fraud_by_region = fraud_df['order_region'].value_counts().reset_index().head(10)
        fraud_by_region.columns = ['Region', 'Fraud Cases']
        fig6 = px.bar(fraud_by_region, x='Region', y='Fraud Cases', title='Top 10 Regions with Suspected Fraud')
        st.plotly_chart(fig6, use_container_width=True)
        
    with col2:
        fraud_by_type = fraud_df['transaction_type'].value_counts().reset_index()
        fraud_by_type.columns = ['Transaction Type', 'Fraud Cases']
        fig7 = px.pie(fraud_by_type, values='Fraud Cases', names='Transaction Type', title='Fraud by Transaction Type')
        st.plotly_chart(fig7, use_container_width=True)

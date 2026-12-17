import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")


@st.cache_resource
def load_artifacts():
    with open("models/kmeans_rfm_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("models/rfm_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/cluster_labels.pkl", "rb") as f:
        labels = pickle.load(f)
    with open("models/item_similarity.pkl", "rb") as f:
        sim_df = pickle.load(f)
    return kmeans, scaler, labels, sim_df


kmeans_model, rfm_scaler, cluster_labels, item_sim_df = load_artifacts()

st.sidebar.title("🛒 Navigation")
page = st.sidebar.radio("Go to", ["Home", "Clustering", "Recommendation"])

if page == "Home":
    st.title("🛒 Shopper Spectrum: E-Commerce Analytics")
    st.markdown(
        "Use the sidebar to switch between **Customer Segmentation (RFM Clustering)** "
        "and **Item-Based Product Recommendations**."
    )

elif page == "Clustering":
    st.title("Customer Segmentation")
    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=4, step=1)
    monetary = st.number_input("Monetary (total spend £)", min_value=0.0, value=1200.0, step=10.0)

    if st.button("Predict Cluster"):
        inp = pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
        scaled = rfm_scaler.transform(np.log1p(inp))
        cid = int(kmeans_model.predict(scaled)[0])
        st.success(f"Predicted Cluster ID: **{cid}** — This customer belongs to: **{cluster_labels[cid]}**")

elif page == "Recommendation":
    st.title("Product Recommender")
    product_input = st.text_input("Enter Product Name", value="GREEN VINTAGE SPOT BEAKER")

    if st.button("Get Recommendations"):
        query = product_input.strip().upper()
        catalog = {c.upper(): c for c in item_sim_df.columns}
        matched = catalog.get(query) or next((orig for up, orig in catalog.items() if query in up), None)

        if matched is None:
            st.error("Product not found. Please verify the product name and try again.")
        else:
            recs = item_sim_df[matched].drop(matched).sort_values(ascending=False).head(5)
            st.subheader(f"Top 5 Recommended Products for '{matched}':")
            for idx, (prod, score) in enumerate(recs.items(), start=1):
                st.markdown(f"**{idx}. {prod}** *(Cosine Similarity: {score:.4f})*")
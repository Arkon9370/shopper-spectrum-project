# 🛒 Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce

End-to-end e-commerce analytics project featuring RFM-based customer segmentation (KMeans clustering), item-based collaborative filtering (cosine similarity), a fully documented Jupyter Notebook, and an interactive Streamlit web application.

## Repository Contents
- `Shopper_Spectrum_Project.ipynb` — Complete, executed Jupyter Notebook with detailed Markdown explanations between every cell (EDA, data cleaning, RFM engineering, Elbow/Silhouette analysis, KMeans vs. Agglomerative vs. DBSCAN comparison, 2D/3D visualizations, collaborative filtering, and model serialization).
- `app.py` — Streamlit web application with **Customer Segmentation** and **Product Recommender** modules.
- `models/` — Pre-trained artifacts (`kmeans_rfm_model.pkl`, `rfm_scaler.pkl`, `cluster_labels.pkl`, `item_similarity.pkl`).
- `online_retail.csv` — E-commerce transaction dataset (2022–2023).
- `Project Title.docx` — Project specification and instructions.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

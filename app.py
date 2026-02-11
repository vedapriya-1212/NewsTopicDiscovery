# News Topic Discovery Dashboard
# Hierarchical Clustering + Dendrogram + Validation
# Streamlit App

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

st.set_page_config(page_title="News Topic Discovery Dashboard", layout="wide")

# 1️⃣ TITLE & DESCRIPTION

st.title("🟣 News Topic Discovery Dashboard")

st.markdown(
    """
This system uses **Hierarchical Clustering** to automatically group similar news articles based on textual similarity.

👉 Discover hidden themes without defining categories upfront.
"""
)

# SIDEBAR — INPUT CONTROLS

st.sidebar.header("📂 Dataset Handling")

uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

# DATASET LOADING WITH ENCODING HANDLING

if uploaded_file:

    # Try UTF-8 first, fallback to Latin-1
    try:
        df = pd.read_csv(uploaded_file, encoding="utf-8")
        encoding_used = "utf-8"

    except UnicodeDecodeError:
        df = pd.read_csv(uploaded_file, encoding="latin1")
        encoding_used = "latin1"

    st.sidebar.success(f"Dataset loaded successfully (Encoding: {encoding_used})")

else:
    st.warning("Upload a dataset to proceed.")
    st.stop()

# Auto-detect text column
text_column = st.sidebar.selectbox(
    "Select Text Column",
    df.columns
)

# TF-IDF CONTROLS

st.sidebar.header("📝 Text Vectorization Controls")

max_features = st.sidebar.slider(
    "Maximum TF-IDF Features",
    100,
    2000,
    1000
)

remove_stopwords = st.sidebar.checkbox(
    "Remove English Stopwords",
    value=True
)

ngram_option = st.sidebar.selectbox(
    "N-gram Range",
    ["Unigrams", "Bigrams", "Unigrams + Bigrams"]
)

if ngram_option == "Unigrams":
    ngram_range = (1, 1)
elif ngram_option == "Bigrams":
    ngram_range = (2, 2)
else:
    ngram_range = (1, 2)

# CLUSTERING CONTROLS

st.sidebar.header(" Hierarchical Clustering Controls")

linkage_method = st.sidebar.selectbox(
    "Linkage Method",
    ["ward", "complete", "average", "single"]
)

st.sidebar.selectbox(
    "Distance Metric",
    ["euclidean"]
)

subset_size = st.sidebar.slider(
    "Articles for Dendrogram",
    20,
    200,
    100
)

# TEXT PROCESSING

text_data = df[text_column].dropna().astype(str)

vectorizer = TfidfVectorizer(
    max_features=max_features,
    stop_words="english" if remove_stopwords else None,
    ngram_range=ngram_range
)

X = vectorizer.fit_transform(text_data)
X_dense = X.toarray()

# DENDROGRAM GENERATION

st.sidebar.header(" Clustering Control")

generate_dendrogram = st.sidebar.button(" Generate Dendrogram")

if generate_dendrogram:

    st.subheader(" Dendrogram Visualization")

    subset = X_dense[:subset_size]

    linkage_matrix = linkage(subset, method=linkage_method)

    fig, ax = plt.subplots(figsize=(12, 6))

    dendrogram(linkage_matrix, ax=ax)

    ax.set_xlabel("Article Index")
    ax.set_ylabel("Distance")

    st.pyplot(fig)

    st.info(
        "Inspect large vertical gaps to determine natural cluster count."
    )

# APPLY CLUSTERING

st.sidebar.markdown("---")

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    2,
    15,
    5
)

apply_clustering = st.sidebar.button("🟩 Apply Clustering")

if apply_clustering:

    # CLUSTER MODEL

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method
    )

    labels = model.fit_predict(X_dense)

    df["Cluster"] = labels

    # PCA VISUALIZATION

    st.subheader("📊 Cluster Visualization (PCA)")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_dense)

    fig, ax = plt.subplots()

    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels
    )

    ax.set_title("2D Cluster Projection")

    st.pyplot(fig)

    # CLUSTER SUMMARY

    st.subheader("📋 Cluster Summary")

    feature_names = vectorizer.get_feature_names_out()

    summary_data = []

    for cluster_id in range(n_clusters):

        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_vectors = X_dense[cluster_indices]

        mean_tfidf = cluster_vectors.mean(axis=0)

        top_terms = np.argsort(mean_tfidf)[-10:]
        keywords = [feature_names[i] for i in top_terms]

        snippet = text_data.iloc[cluster_indices[0]][:120]

        summary_data.append([
            cluster_id,
            len(cluster_indices),
            ", ".join(keywords),
            snippet
        ])

    summary_df = pd.DataFrame(
        summary_data,
        columns=[
            "Cluster ID",
            "Number of Articles",
            "Top Keywords",
            "Representative Snippet"
        ]
    )

    st.dataframe(summary_df)

    # VALIDATION — SILHOUETTE SCORE

    st.subheader("📊 Validation — Silhouette Score")

    score = silhouette_score(X_dense, labels)

    st.metric("Silhouette Score", round(score, 3))

    st.markdown(
        """
**Interpretation:**
- Close to **1** → Well-separated clusters
- Close to **0** → Overlapping clusters
- Negative → Poor clustering
"""
    )

    # BUSINESS INTERPRETATION

    st.subheader("🧠 Business Interpretation")

    for i in range(n_clusters):
        st.markdown(
            f"🟣 Cluster {i}: Articles grouped by similar news themes and vocabulary patterns."
        )

    # GUIDANCE BOX

    st.info(
        "Articles grouped in the same cluster share similar vocabulary and themes. "
        "These clusters can be used for automatic tagging, recommendations, "
        "and content organization."
    )

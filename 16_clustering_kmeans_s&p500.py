import pandas as pd
import requests
from io import StringIO
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

"""
This project applies K-Means clustering, an unsupervised machine learning algorithm, to analyze and group S&P 500 stocks 
based on their historical price data. K-Means works by partitioning data into k clusters, where each stock belongs to 
the cluster with the nearest mean, iteratively minimizing intra-cluster variance. 
The main goal of this project is to identify groups of stocks that exhibit similar price behavior over time, which can 
provide insights into market patterns, sector movements, or potential portfolio diversification opportunities.

The dataset consists of historical daily closing prices of S&P 500 companies over the past year. 
The code first reads the data and transposes it so that each row represents a stock and each column represents a daily 
price. A pipeline is used to scale the data with StandardScaler and apply KMeans clustering to classify stocks into 
5 clusters. Cluster labels are stored in a DataFrame for analysis. 
Additionally, another pipeline performs PCA (Principal Component Analysis) to reduce the high-dimensional price data 
to 2D for visualization. The resulting scatter plot shows clusters in the PCA space, with tickers optionally annotated 
for reference.

Output Analysis

The output shows that most stocks are concentrated in a single dominant cluster, while a few stocks form smaller, 
isolated clusters. This indicates that many stocks have broadly similar price patterns, while some high-priced or 
volatile stocks behave differently and are identified as outliers. The PCA plot visually confirms this, showing a dense 
cluster near the origin and several points spread far along PC1 and PC2. This analysis shows that clustering on raw 
prices tends to separate stocks by absolute price levels, not just movement patterns, highlighting the need for 
normalization or using returns to capture behavioral similarity. The project demonstrates how unsupervised learning can 
reveal structure in financial data and help in exploring relationships between stocks.
"""

# Scrape the list of S&P 500 tickers from Wikipedia
# Wikipedia URL for S&P 500 companies
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Add User-Agent header to avoid request blocking
headers = {"User-Agent": "Mozilla/5.0"}
response = requests.get(url, headers=headers)

# Wrap HTML text in StringIO and read tables
tables = pd.read_html(StringIO(response.text))

# Get the first table (S&P 500 tickers)
sp500_table = tables[0]
tickers = sp500_table['Symbol'].tolist()

# Yahoo Finance uses BRK-B instead of BRK.B. it has to be replaced
tickers_yf = [t.replace('.', '-') for t in tickers]

# ----------------------------------------------------------------------------------------------------------------------
# Download data
data = yf.download(tickers_yf, period="1y", interval="1d", group_by='ticker', auto_adjust=True)


# Extract the closing prices for all tickers and organize them into a single DataFrame to create a clean, consistent,
# and analysis-ready dataset.
# Each ticker from Yahoo Finance comes with multiple columns like Open, High, Low, Close, and Adj Close;
# select 'Close' when available, or 'Adj Close' to account for splits and dividends, ensuring prices
# are comparable over time. Combining all tickers into one table—columns as tickers, rows as dates—makes it easy to
# perform calculations, clustering, normalization, and visualization efficiently, while avoiding performance issues
# caused by adding columns one by one.

# Create a dictionary to hold all ticker data
price_dict = {}

for t in tickers_yf:
    if 'Close' in data[t].columns:
        price_dict[t] = data[t]['Close']
    else:
        price_dict[t] = data[t]['Adj Close']

# After this loop, price_dict looks like
# {'AAPL': series_of_daily_prices,
#   'MSFT': series_of_daily_prices}

# Convert dictionary to DataFrame in one go
adj_close = pd.DataFrame(price_dict)

# Fill missing data
# ffill() (forward fill). Fills missing values by propagating the last valid price forward.
# Example: If a stock has a missing price on 2025-01-03, it takes the price from 2025-01-02.
# bfill() (backward fill). Fills any remaining missing values by propagating the next valid price backward.
# Useful for missing values at the start of the dataset.
adj_close = adj_close.ffill().bfill()

# Transpose the data - clustering algorithms expect samples as rows and features as columns
# rows = tickers (each stock is a sample); columns = features - daily prices
adj_close_T = adj_close.T


# Creates a new independent copy of the DataFrame.
# Ensures that any changes made to data_for_clustering (scaling or clustering) do not modify the original adj_close_T
data_for_clustering = adj_close_T.copy()

# ----------------------------------------------------------------------------------------------------------------------
# KMeans to group the stocks into 5 clusters
k = 5  # number of clusters

# Create a pipeline: Scaling + KMeans
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('kmeans', KMeans(n_clusters=k, random_state=42))
])

# Fit pipeline and get cluster labels
# fit_predict scales the data, runs KMeans, and returns the cluster label for each ticker
labels = pipeline.fit_predict(data_for_clustering)

# ----------------------------------------------------------------------------------------------------------------------
# Create a DataFrame with tickers and their cluster labels
clusters = pd.DataFrame({
    'Ticker': adj_close_T.index,
    'Cluster': labels})

# Calculate the average price for each ticker
avg_price = adj_close.mean(axis=0).round(2)  # mean over dates
# Map the average price to the corresponding ticker in the clusters DataFrame
clusters['Average_Price'] = clusters['Ticker'].map(avg_price)

# Display the first 10 rows of the clusters DataFrame
print(clusters.head(10).to_string(index=False))

# Show number of tickers in each cluster
print("\nCluster counts:")
print(clusters['Cluster'].value_counts())


# Summary table with cluster counts and average price
# Group by 'Cluster' and aggregate:
# - Count -> number of tickers in each cluster
# - Avg_Price -> mean of the Average_Price within the cluster
cluster_summary = clusters.groupby('Cluster').agg(
    Count=('Ticker', 'count'),
    Avg_Price=('Average_Price', 'mean')).reset_index()

# Round and format average price nicely
cluster_summary['Avg_Price'] = cluster_summary['Avg_Price'].round(2).apply(lambda x: f"{x}")

# Sort by cluster size descending
cluster_summary = cluster_summary.sort_values(by='Count', ascending=False)

# Display the cluster summary table
print("\nCluster summary:")
print(cluster_summary.to_string(index=False))

# ----------------------------------------------------------------------------------------------------------------------
# Create a separate pipeline for PCA visualization
# Without PCA (or another dimensionality reduction like t-SNE or UMAP), it's impossible to directly plot clusters
# Each ticker has 252 features; it's impossible to interpret a 252-dimensional space
# - StandardScaler scales each feature (daily price) to mean=0, std=1
#   This ensures PCA is not dominated by high-priced stocks
# - PCA(n_components=2) reduces data to 2 principal components for plotting
pca_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=2))
])

# Fit the pipeline and transform the data
# data_for_clustering: rows=tickers, columns=daily prices
# data_2d: 2D representation of each ticker in principal component space
data_2d = pca_pipeline.fit_transform(data_for_clustering)

# ----------------------------------------------------------------------------------------------------------------------
# Plot clusters
plt.figure(figsize=(10, 6))
plt.scatter(data_2d[:, 0], data_2d[:, 1], c=labels, cmap='Set1', s=50)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('S&P 500 Stocks Clusters')
plt.grid(True)

# Annotate tickers
# Loops over all tickers and places a small text label slightly offset from the point
for i, ticker in enumerate(adj_close_T.index):
    plt.text(data_2d[i, 0] + 0.01, data_2d[i, 1] + 0.01, ticker, fontsize=6)
# plt.show()


# Output:
# [*********************100%***********************]  503 of 503 completed
# Ticker  Cluster  Average_Price
#    MMM        1         148.25
#    AOS        1          67.47
#    ABT        1         127.64
#   ABBV        1         196.85
#    ACN        4         296.41
#   ADBE        4         385.75
#    AMD        1         146.53
#    AES        1          11.97
#    AFL        1         104.89
#      A        1         126.97
#
# Cluster counts:
# Cluster
# 1    379
# 4    108
# 0     13
# 2      2
# 3      1
# Name: count, dtype: int64
#
# Cluster summary:
#  Cluster  Count Avg_Price
#        1    379    103.43
#        4    108    377.52
#        0     13   1028.77
#        2      2   4424.14
#        3      1   7622.55

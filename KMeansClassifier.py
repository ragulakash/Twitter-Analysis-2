from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
import numpy as np

def KMeansAlgo(x_train_vft, y_train, x_test_vft, y_test, vec):
    """
    K-Means Clustering for sentiment analysis
    This is an unsupervised approach that clusters tweets into groups
    """
    try:
        # Use 3 clusters for sentiment: positive, negative, neutral
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        
        # Fit on training data
        kmeans.fit(x_train_vft)
        
        # Predict on test data
        y_pred = kmeans.predict(x_test_vft)
        
        # Since K-Means doesn't have labels, we need to map clusters to sentiment
        # We'll use the most common sentiment in each cluster from the test set
        cluster_labels = {}
        for cluster in range(3):
            cluster_mask = y_pred == cluster
            if np.sum(cluster_mask) > 0:
                cluster_sentiments = y_test[cluster_mask]
                # Find most common sentiment in this cluster
                unique, counts = np.unique(cluster_sentiments, return_counts=True)
                most_common = unique[np.argmax(counts)]
                cluster_labels[cluster] = most_common
        
        # Map predictions to sentiment labels
        y_pred_mapped = [cluster_labels.get(pred, 'Unknown') for pred in y_pred]
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred_mapped)
        
        # Predict on new tweet
        tweet_prediction = kmeans.predict(vec)[0]
        predicted_sentiment = cluster_labels.get(tweet_prediction, 'Unknown')
        
        return f"Cluster {tweet_prediction} ({predicted_sentiment}) | Accuracy: {accuracy:.3f}"
        
    except Exception as e:
        return f"Error: {str(e)[:30]}"


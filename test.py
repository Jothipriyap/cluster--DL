import os
import sys
import cv2
import joblib
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, Birch
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from utils.feature_extractor import feature_extractor
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

dataset_path = "Dataset/MLDemoProj/Training_set/Training_set"

features = []

print("Extracting Features...", flush=True)
count = 0

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if not os.path.isdir(folder_path):
        continue

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (224,224))
        img = preprocess_input(img)
        img = np.expand_dims(img, axis=0)

        feature = feature_extractor.predict(img, verbose=0)
        features.append(feature.flatten())

        count += 1
        if count % 50 == 0:
            print(f"Processed {count} images...", flush=True)

features = np.array(features)

print("Feature extraction complete")
print("Total Images:", len(features))

if len(features) == 0:
    print("No images found. Check dataset_path and file extensions.")
    sys.exit(1)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# 5 clustering algorithms
models = {
    "KMeans": KMeans(n_clusters=5, random_state=42),
    "Agglomerative": AgglomerativeClustering(n_clusters=5),
    "DBSCAN": DBSCAN(eps=0.5, min_samples=5),
    "Birch": Birch(n_clusters=5)
}

best_score = -1
best_model = None

print("Training Clustering Models...")

for name, model in models.items():
    labels = model.fit_predict(scaled_features)

    # Skip if only one cluster found
    if len(set(labels)) > 1:
        score = silhouette_score(scaled_features, labels)
        print(f"{name} Silhouette Score: {score}")

        if score > best_score:
            best_score = score
            best_model = model

os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_cluster_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Best clustering model saved!")

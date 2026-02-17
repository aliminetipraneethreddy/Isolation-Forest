

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



from ucimlrepo import fetch_ucirepo
air_quality = fetch_ucirepo(id=360)
#convert into data frame
data=air_quality.data.features
data.head()
data.isna().sum()
df=data[['CO(GT)','C6H6(GT)','NOx(GT)','NO2(GT)']]
df.head()

from sklearn.ensemble import IsolationForest
n_estimators=100
max_samples='auto'
contamination=0.01
sample_size=256
model=IsolationForest(n_estimators=n_estimators,contamination=contamination,max_samples=sample_size,random_state=42)

model.fit(df)
# Predict anomalies
#anomaly_labels = model.predict(df)
# anomaly_labels will be 1 for anomalies and 1 for normal data points
# Add anomaly labels to the dataframe
anomaly_labels=model.predict(df)
df['anomaly'] = anomaly_labels
df.head()

df.anomaly.value_counts()

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

normal = df[df['anomaly'] == 1]
anomaly = df[df['anomaly'] == -1]

# Plot 1: CO vs C6H6
axes[0].scatter(normal['CO(GT)'], normal['C6H6(GT)'], color='blue', label='Normal', alpha=0.6, s=30)
axes[0].scatter(anomaly['CO(GT)'], anomaly['C6H6(GT)'], color='red', label='Anomaly', alpha=0.8, s=50, marker='x')
axes[0].set_xlabel('CO(GT)')
axes[0].set_ylabel('C6H6(GT)')
axes[0].set_title('CO vs C6H6')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: NOx vs NO2
axes[1].scatter(normal['NOx(GT)'], normal['NO2(GT)'], color='blue', label='Normal', alpha=0.6, s=30)
axes[1].scatter(anomaly['NOx(GT)'], anomaly['NO2(GT)'], color='red', label='Anomaly', alpha=0.8, s=50, marker='x')
axes[1].set_xlabel('NOx(GT)')
axes[1].set_ylabel('NO2(GT)')
axes[1].set_title('NOx vs NO2')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
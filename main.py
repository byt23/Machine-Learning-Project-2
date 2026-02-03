import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib  


print("Loading dataset...")
df = pd.read_csv('cancer.csv')
df = df.drop(['id', 'Unnamed: 32'], axis=1, errors='ignore')

df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

#
selected_features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']

X = df[selected_features]
y = df['diagnosis']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training Logistic Regression model with features: {selected_features}...")
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


fig, ax = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f'Model Evaluation Dashboard (Accuracy: {accuracy*100:.2f}%)', fontsize=16)


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax[0], 
            xticklabels=['Benign (Healthy)', 'Malignant (Cancer)'], 
            yticklabels=['Benign (Healthy)', 'Malignant (Cancer)'])
ax[0].set_title('Confusion Matrix (Correct vs Wrong)')
ax[0].set_ylabel('Actual Reality')
ax[0].set_xlabel('Model Prediction')


importance = model.coef_[0]
sns.barplot(x=importance, y=selected_features, ax=ax[1], palette='viridis')
ax[1].set_title('Feature Importance (Coefficients)')
ax[1].set_xlabel('Effect on Cancer Prediction')
ax[1].axvline(x=0, color='black', linestyle='--') # Zero line


print("Displaying evaluation graphs...")
plt.tight_layout()
plt.show()


joblib.dump(model, 'cancer_model.pkl')
print("-" * 30)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("Model saved as 'cancer_model.pkl' successfully!")
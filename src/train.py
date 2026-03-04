import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("../data/equipment_anomaly_data.csv")

df = df[['temperature','pressure','vibration','humidity','faulty']]

X = df.drop("faulty", axis=1)
y = df["faulty"]

X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

pipeline.fit(X_train,y_train)

pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test,pred)
cm = confusion_matrix(y_test,pred)

print("Accuracy:",accuracy)
print("Confusion Matrix:\n",cm)

with open("../models/pipeline.pkl","wb") as f:
    pickle.dump(pipeline,f)
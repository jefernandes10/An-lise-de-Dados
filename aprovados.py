import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Exemplo de dataset fictício
data = {
    "horas_estudo": [2, 5, 1, 8, 4, 6, 3, 7],
    "faltas": [5, 2, 8, 1, 4, 3, 6, 2],
    "aprovado": [0, 1, 0, 1, 1, 1, 0, 1]
}
df = pd.DataFrame(data)

X = df[["horas_estudo", "faltas"]]
y = df["aprovado"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)

print(classification_report(y_test, preds))

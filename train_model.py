import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Dataset
data = {
    "Income": [50000,40000,30000,60000,25000,45000,35000,70000,55000,28000],
    "LoanAmount": [200000,150000,250000,300000,200000,180000,220000,350000,280000,180000],
    "CreditHistory": [1,1,0,1,0,1,0,1,1,0],
    "Age": [30,28,45,35,50,32,40,29,33,48],
    "EMI": [8000,5000,12000,10000,9000,7000,11000,15000,9000,8500],
    "LoanStatus": [1,1,0,1,0,1,0,1,1,0]
}

df = pd.DataFrame(data)

X = df[["Income","LoanAmount","CreditHistory","Age","EMI"]]
y = df["LoanStatus"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model = LogisticRegression()
model.fit(X_train,y_train)

print("Accuracy :",model.score(X_test,y_test))

joblib.dump(model,"loan_model.pkl")
joblib.dump(scaler,"scaler.pkl")

print("Model Saved Successfully!")
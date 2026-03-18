import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

def main():
    df = pd.read_csv("data/train.csv")
    y = df.iloc[:,-1]
    X = df.iloc[:,:-1]

    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42)

    model = DecisionTreeRegressor()
    model.fit(X_train,y_train)

    print("Model trained successfully")

if __name__ == "__main__":
    main()

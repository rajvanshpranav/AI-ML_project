import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

def load_data(path):
    return pd.read_csv(path)

def train_model(X, y):
    model = DecisionTreeRegressor(random_state=1)
    model.fit(X, y)
    return model

def evaluate(model, X, y):
    preds = model.predict(X)
    return mean_absolute_error(y, preds)

if __name__ == "__main__":
    data = load_data("data/train.csv")

    y = data["SalePrice"]
    features = ["LotArea", "YearBuilt", "1stFlrSF", "2ndFlrSF", "FullBath", "BedroomAbvGr", "TotRmsAbvGrd"]
    X = data[features]

    train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

    model = train_model(train_X, train_y)

    mae = evaluate(model, val_X, val_y)
    print("Validation MAE:", mae)

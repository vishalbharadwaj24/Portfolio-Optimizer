import numpy as np
from sklearn.neural_network import MLPRegressor

def train_nn(data):
    returns = data.pct_change().dropna()
    if len(returns) < 2:
        raise ValueError("Not enough data to train model")

    X = []
    y = []

    for i in range(len(returns)-1):
        X.append(returns.iloc[i].values)
        y.append(returns.iloc[i+1].values)

    X = np.array(X)
    y = np.array(y)

    model = MLPRegressor(hidden_layer_sizes=(50,50), max_iter=500)
    model.fit(X, y)

    return model, returns

def predict_returns(model, returns):
    latest = returns.iloc[-1].values.reshape(1, -1)
    predicted = model.predict(latest)[0]
    return predicted

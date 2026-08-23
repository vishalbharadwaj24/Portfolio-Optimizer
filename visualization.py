import numpy as np
import matplotlib.pyplot as plt

def plot_portfolios(predicted_returns, risk_scores, weights):

    num_portfolios = 100

    returns = []
    risks = []

    for _ in range(num_portfolios):
        w = np.random.random(len(weights))
        w = w / np.sum(w)

        ret = np.sum(w * predicted_returns)
        risk = np.sum(w * (1 - risk_scores))

        returns.append(ret)
        risks.append(risk)

    plt.figure()
    plt.scatter(risks, returns, alpha=0.5)

    # Optimal portfolio
    opt_return = np.sum(weights * predicted_returns)
    opt_risk = np.sum(weights * (1 - risk_scores))

    plt.scatter(opt_risk, opt_return, marker='*', s=200)

    plt.xlabel("Risk")
    plt.ylabel("Return")
    plt.title("Portfolio Optimization Map")

    plt.show()
import numpy as np

def compute_risk_scores(returns):

    volatility = returns.std()

    # Handle NaN
    volatility = volatility.fillna(volatility.mean())

    min_v = volatility.min()
    max_v = volatility.max()

    scores = []

    for v in volatility:
        if max_v - min_v == 0:
            norm_v = 0
        else:
            norm_v = (v - min_v) / (max_v - min_v)

        norm_v = max(0, min(1, norm_v))
        #bounded between 0.3 and 1
        score = 0.3 + 0.7 * (1 - norm_v)

        scores.append(score)

    return np.array(scores)
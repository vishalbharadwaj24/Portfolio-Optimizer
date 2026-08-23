import numpy as np
import pygad

def run_ga(predicted_returns, risk_scores, risk_level):
    num_stocks = len(predicted_returns)
    # Risk Preference Settings
    if risk_level == "low":
        return_weight = 1.5
        risk_weight = 2.0
    elif risk_level == "medium":
        return_weight = 2.0
        risk_weight = 1.5
    else:  # high risk
        return_weight = 3.0
        risk_weight = 1.0
    # Fitness Function
    def fitness_func(ga_instance, solution, solution_idx):
        # Enforce diversification (MIN 10%)
        weights = np.abs(solution)
        weights = np.clip(weights, 0.1, 1)   
        weights = weights / np.sum(weights)
        # Portfolio return & risk
        portfolio_return = np.sum(weights * predicted_returns)
        portfolio_risk = np.sum(weights * (1 - risk_scores))
        # Normalize return
        norm_return = (portfolio_return - np.min(predicted_returns)) / (
            np.max(predicted_returns) - np.min(predicted_returns) + 1e-6
        )

        norm_risk = portfolio_risk
        # Diversification penalty
        equal_weight = 1 / num_stocks
        diversification_penalty = np.sum((weights - equal_weight) ** 2)
        # Final fitness
        fitness = (return_weight * norm_return) - (risk_weight * norm_risk) - (0.1 * diversification_penalty)

        return fitness
    ga = pygad.GA(
        num_generations=100,
        num_parents_mating=5,
        fitness_func=fitness_func,
        sol_per_pop=20,
        num_genes=num_stocks,
        init_range_low=0,
        init_range_high=1,
        mutation_num_genes=1
    )
    ga.run()

    solution, fitness, _ = ga.best_solution()
    # Final weights 
    weights = np.abs(solution)
    weights = np.clip(weights, 0.1, 1)   # 🔥 same constraint
    weights = weights / np.sum(weights)

    return weights, fitness
from data_fetch import get_stock_data
from neural_network import train_nn, predict_returns
from fuzzy_logic import compute_risk_scores
from optimizer import run_ga
from visualization import plot_portfolios
company_names = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "GOOG": "Alphabet Inc. (Google)",
    "AMZN": "Amazon Inc.",
    "TSLA": "Tesla Inc.",
    "NVDA": "NVIDIA Corporation"
}
print("\nAvailable Stocks in System:")
for symbol, name in company_names.items():
    print(f"{symbol} → {name}")
# ---------------- USER INPUT ----------------
choice = input("\nDo you want to select stocks? (yes/no): ").lower()
if choice == "yes":
    stocks = [s.strip() for s in input("Enter stock symbols: ").split(",")]
else:
    stocks = ["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"]
    print("\nYou selected auto mode.")
    print("System suggests diversified stocks based on market stability.")
    print("Suggested Stocks:", stocks)
print("\nSelected Companies:")
for s in stocks:
    print(f"{s} → {company_names.get(s, 'Unknown Company')}")

# ---------------- INVESTMENT INPUT ----------------
amount = float(input("\nEnter investment amount: ₹"))
# ---------------- RISK LEVEL ----------------
risk_level = input("Enter risk level (low / medium / high): ").lower()

if risk_level not in ["low", "medium", "high"]:
    print("Invalid risk level. Defaulting to medium.")
    risk_level = "medium"
print("\nSelected Risk Level:", risk_level.upper())
# ---------------- DATA FETCH ----------------
data = get_stock_data(stocks)
if data.shape[1] < 2:
    raise ValueError("Need at least 2 valid stocks for optimization")

print("\nData Loaded:", data.shape)
# ---------------- NEURAL NETWORK ----------------
model, returns = train_nn(data)
predicted_returns = predict_returns(model, returns)
print("\nPredicted Returns:")
for i, s in enumerate(stocks):
    print(s, ":", round(predicted_returns[i], 5))
# ---------------- NO INVESTMENT CASE ----------------
if all(r <= 0 for r in predicted_returns):
    print("\n1 All predicted returns are negative.")
    print("Suggested Action: Do NOT invest (hold cash).")
    print("Try again after next market update (next trading day).")
    exit()
print("\nNote:")
print("This model uses past 1-year data to predict next-day trends.")
print("You can re-run this after new market data is available.")
# ---------------- FUZZY LOGIC ----------------
risk_scores = compute_risk_scores(returns)
print("\nRisk Scores:")
for i, s in enumerate(stocks):
    print(s, ":", round(risk_scores[i], 3))
# ---------------- GENETIC ALGORITHM ----------------
weights, fitness = run_ga(predicted_returns, risk_scores, risk_level)
print("\nOptimal Weights:")
for i, s in enumerate(stocks):
    print(s, ":", round(weights[i], 3))
# ---------------- INVESTMENT ALLOCATION ----------------
print("\nInvestment Allocation:")
for i, s in enumerate(stocks):
    investment = weights[i] * amount
    print(f"{s} ({company_names.get(s)}): ₹{round(investment, 2)}")
print("\nFitness Value:", round(fitness, 5))
# ---------------- VISUALIZATION ----------------
plot_portfolios(predicted_returns, risk_scores, weights)
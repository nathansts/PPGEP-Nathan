import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# --- 1. Define Input Parameters ---
ASSETS = ['PPA', 'Short-Term Blocks', 'Merchant Exposure']
# Expected Annual Revenue per unit ($/MWh)
expected_returns = np.array([
    45.0,  # PPA: Low return, high certainty
    50.0,  # Short-Term Blocks: Medium return
    60.0   # Merchant: Highest potential return
])
# Covariance Matrix: Quantifies the risk (variance) and correlation (covariance)
cov_matrix = np.array([
    [ 2.0,  0.1,  0.5],   # PPA vs All
    [ 0.1, 25.0, 15.0],   # Short-Term vs All
    [ 0.5, 15.0, 50.0]    # Merchant vs All (Highest Variance/Risk)
])

# Target Risk Level (Standard Deviation, in $/MWh)
TARGET_RISK = 2.0 

# --- 2. Define MPT Functions ---
def portfolio_return(weights, returns):
    """Calculates the portfolio's expected return (revenue)."""
    return np.sum(returns * weights)

def portfolio_volatility(weights, cov_matrix):
    """Calculates the portfolio's standard deviation (risk)."""
    # Formula: sqrt(w^T * Cov * w)
    variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    return np.sqrt(variance)

def negative_return(weights, returns):
    """Function to minimize the negative of the return (i.e., maximize return)."""
    return -portfolio_return(weights, returns)

# Optimization constraints and bounds
constraints_sum = {'type': 'eq', 'fun': lambda weights: np.sum(weights) - 1}
bounds = tuple((0, 1) for _ in range(len(ASSETS)))
initial_weights = np.array([1/len(ASSETS)] * len(ASSETS))

# --- 3. A: Simulate Random Portfolios ---
num_portfolios = 10000
results = np.zeros((4, num_portfolios))

for i in range(num_portfolios):
    weights = np.random.random(len(ASSETS))
    weights /= np.sum(weights)

    port_return = portfolio_return(weights, expected_returns)
    port_volatility = portfolio_volatility(weights, cov_matrix)

    results[0, i] = port_volatility
    results[1, i] = port_return
    results[2, i] = weights[0]  # PPA Weight
    results[3, i] = weights[2]  # Merchant Weight for color coding

random_portfolios_df = pd.DataFrame({
    'Risk (Std Dev)': results[0],
    'Return (Revenue)': results[1],
    'PPA Weight': results[2],
    'Merchant Weight': results[3]
})

# --- 4. B: Generate the Efficient Frontier (Optimization) ---
# Step 1: Find the Minimum Volatility Portfolio
min_vol_results = minimize(
    portfolio_volatility, initial_weights, args=(cov_matrix,), method='SLSQP',
    bounds=bounds, constraints=(constraints_sum)
)
min_vol_risk = portfolio_volatility(min_vol_results.x, cov_matrix)

# Step 2: Iterate across a range of risk
max_asset_risk = np.sqrt(cov_matrix[ASSETS.index('Merchant Exposure'), ASSETS.index('Merchant Exposure')])
risk_range = np.linspace(min_vol_risk * 0.9, max_asset_risk * 0.95, num=50) 
frontier_results = []

for target_risk in risk_range:
    risk_constraint = {'type': 'eq', 'fun': lambda w: portfolio_volatility(w, cov_matrix) - target_risk}
    optimal_mix = minimize(negative_return, initial_weights, args=(expected_returns,),
        method='SLSQP', bounds=bounds, constraints=([constraints_sum, risk_constraint])
    )
    if optimal_mix.success:
        weights = optimal_mix.x
        frontier_results.append({
            'Risk (Std Dev)': portfolio_volatility(weights, cov_matrix),
            'Return (Revenue)': portfolio_return(weights, expected_returns),
        })
frontier_df = pd.DataFrame(frontier_results)

# --- 5. C: Highlight the Optimal Portfolio for TARGET_RISK ---
risk_constraint_target = {'type': 'eq', 'fun': lambda w: portfolio_volatility(w, cov_matrix) - TARGET_RISK}
optimized_results = minimize(negative_return, initial_weights, args=(expected_returns,),
    method='SLSQP', bounds=bounds, constraints=([constraints_sum, risk_constraint_target])
)

highlight_portfolio = pd.DataFrame({
    'Risk (Std Dev)': [portfolio_volatility(optimized_results.x, cov_matrix)],
    'Return (Revenue)': [portfolio_return(optimized_results.x, expected_returns)]
})

# --- 6. Plotting the Results ---

plt.figure(figsize=(12, 7))

# Plot 1: Random Portfolios (Cloud)
scatter = plt.scatter(
    random_portfolios_df['Risk (Std Dev)'], 
    random_portfolios_df['Return (Revenue)'], 
    c=random_portfolios_df['Merchant Weight'], 
    cmap='viridis', 
    marker='o', 
    s=10,
    label='Simulated Portfolios'
)

# Plot 2: Efficient Frontier Line
plt.plot(
    frontier_df['Risk (Std Dev)'], 
    frontier_df['Return (Revenue)'], 
    color='red', 
    linewidth=3, 
    label='Efficient Frontier'
)

# Plot 3: Highlighted Optimal Portfolio
plt.scatter(
    highlight_portfolio['Risk (Std Dev)'], 
    highlight_portfolio['Return (Revenue)'], 
    marker='*', 
    color='cyan', 
    s=500, 
    edgecolors='black', 
    label=f'Optimal Portfolio (Risk = ${TARGET_RISK:.2f}/MWh)'
)

# Plot 4: Individual Assets
asset_volatilities = np.sqrt(np.diag(cov_matrix))
plt.scatter(
    asset_volatilities, 
    expected_returns, 
    marker='X', 
    color='purple', 
    s=200, 
    label='Individual Assets'
)

# Annotations for individual assets
for i, txt in enumerate(ASSETS):
    plt.annotate(txt, (asset_volatilities[i] * 1.05, expected_returns[i]), fontsize=10)

plt.title('Wind Power Contract Mix Optimization (Efficient Frontier)', fontsize=15)
plt.xlabel('Revenue Risk (Standard Deviation, \$/MWh)', fontsize=12)
plt.ylabel('Expected Annual Revenue (\$/MWh)', fontsize=12)
cbar = plt.colorbar(scatter, label='Merchant Exposure Weight')
cbar.set_label('Merchant Exposure Weight', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10)

# Uncomment to save the plot: plt.savefig('efficient_frontier_wind_plant.png')
# plt.show() # Uncomment to display the plot

# --- 7. Print Final Results ---

if optimized_results.success:
    optimal_weights = optimized_results.x
    optimized_return = portfolio_return(optimal_weights, expected_returns)
    optimized_risk = portfolio_volatility(optimal_weights, cov_matrix)

    print("\n\n#################################################")
    print("## ✅ OPTIMAL PORTFOLIO FOR TARGET RISK ($5.00/MWh)")
    print("#################################################")
    
    print(f"\n🎯 Target Risk Achieved: ${optimized_risk:.2f}/MWh")
    print(f"💰 Expected Revenue:     ${optimized_return:.2f}/MWh")
    
    print("\n## Contract Mix Percentages:")
    for i, asset in enumerate(ASSETS):
        print(f"* {asset}: {optimal_weights[i]*100:.2f}%")
        
    print("#################################################")
else:
    print("\n❌ Optimization Failed to find a solution for the target risk.")
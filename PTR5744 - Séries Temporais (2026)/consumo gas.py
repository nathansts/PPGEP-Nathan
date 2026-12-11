import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import scipy.stats as stats
import warnings

# Suprimir avisos para uma saída mais limpa
warnings.filterwarnings("ignore")

# ==========================================
# 1. CARREGAR E PREPARAR DADOS
# ==========================================
file_path = "C:\\Users\\Nathan.Santos\\OneDrive - Omega Energia S.A\\Documentos\\Downloads\\Natural Gas.xlsx"
df = pd.read_excel(file_path)

df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
df = df.resample('MS').mean()

components = [
    'U.S. Natural Gas Residential Consumption (MMcf)',
    'Natural Gas Deliveries to Commercial Consumers (Including Vehicle Fuel through 1996) in the U.S. (MMcf)',
    'U.S. Natural Gas Industrial Consumption (MMcf)',
    'U.S. Natural Gas Vehicle Fuel Consumption (MMcf)',
    'U.S. Natural Gas Deliveries to Electric Power Consumers (MMcf)'
]

target_col = 'Natural Gas Delivered to Consumers in the U.S. (MMcf)'
y_total = df[target_col]

# Dicionário Mestre de Tradução para os Gráficos
nomes_pt = {
    'U.S. Natural Gas Residential Consumption (MMcf)': 'Consumo Residencial',
    'Natural Gas Deliveries to Commercial Consumers (Including Vehicle Fuel through 1996) in the U.S. (MMcf)': 'Consumo Comercial',
    'U.S. Natural Gas Industrial Consumption (MMcf)': 'Consumo Industrial',
    'U.S. Natural Gas Vehicle Fuel Consumption (MMcf)': 'Combustível Veicular',
    'U.S. Natural Gas Deliveries to Electric Power Consumers (MMcf)': 'Energia Elétrica',
    target_col: 'Consumo Total Entregue'
}

# ==========================================
# 2. PLOT: SÉRIES ORIGINAIS (COMPONENTES + TOTAL)
# ==========================================
print("Gerando gráfico consolidado das séries originais...")

plt.figure(figsize=(14, 8))
plt.plot(df.index, df[target_col], label=nomes_pt[target_col], color='black', linewidth=2.5)

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for col, color in zip(components, colors):
    plt.plot(df.index, df[col], label=f'Componente: {nomes_pt[col]}', color=color, linewidth=1.5, alpha=0.8)

plt.title('Séries Históricas: Consumo Total vs. Componentes Setoriais', fontweight='normal', fontsize=14)
plt.xlabel('Data', fontweight='normal', fontsize=12)
plt.ylabel('Consumo (MMcf)', fontweight='normal', fontsize=12)
plt.legend(prop={'weight': 'normal'}, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
plt.grid(True, alpha=0.3)
plt.tight_layout() 
plt.show()

# ==========================================
# 3. PLOT: ACF DAS SÉRIES ESTACIONÁRIAS
# ==========================================
print("Gerando gráficos de ACF (Autocorrelação) para as séries estacionárias...")
fig_acf, axes = plt.subplots(3, 2, figsize=(15, 12))
axes = axes.flatten()

acf_cols = [target_col] + components

for i, col in enumerate(acf_cols):
    # Diferenciação de 1ª ordem (tendência) + Diferenciação sazonal (12 meses)
    stationary_series = df[col].diff(1).diff(12).dropna()
    plot_acf(stationary_series, ax=axes[i], lags=48)
    
    axes[i].set_title(f"ACF (Estacionária): {nomes_pt[col]}", fontweight='normal')
    axes[i].set_xlabel("Defasagens (Meses)", fontweight='normal')
    axes[i].set_ylabel("Autocorrelação", fontweight='normal')

plt.tight_layout()
plt.show()

# ==========================================
# 4. TREINAR O MODELO (4,1,4) E EXTRAIR PREVISÕES
# ==========================================
forecast_steps = 24
train_total = y_total.iloc[:-forecast_steps]
test_total = y_total.iloc[-forecast_steps:] 

bottom_up_fitted = pd.Series(0.0, index=train_total.index)
bottom_up_forecast = pd.Series(0.0, index=test_total.index)

component_fits = {}      
component_forecasts = {} 

print("\nTreinando modelos e calculando previsões de holdout...")
for col in components:
    print(f"Modelando: {nomes_pt[col]}...")
    train_comp = df[col].iloc[:-forecast_steps]
    
    model = SARIMAX(
        train_comp, 
        order=(4,1,4), 
        seasonal_order=(1,1,1,12), 
        enforce_stationarity=False, 
        enforce_invertibility=False
    )
    results = model.fit(disp=False)
    
    component_fits[col] = results.fittedvalues
    bottom_up_fitted += results.fittedvalues
    
    forecast = results.get_forecast(steps=forecast_steps).predicted_mean
    component_forecasts[col] = forecast
    bottom_up_forecast += forecast

# ==========================================
# 5. PLOTAR MODELO VS OBSERVADO (INCLUINDO HOLDOUT)
# ==========================================
print("\nGerando gráficos com a previsão de 24 meses...")
fig_fits, axes_fits = plt.subplots(3, 2, figsize=(16, 12))
axes_fits = axes_fits.flatten()

plot_cols = components + [target_col]
component_fits[target_col] = bottom_up_fitted
component_forecasts[target_col] = bottom_up_forecast

for i, col in enumerate(plot_cols):
    ax = axes_fits[i]
        
    full_actual_series = df[col] 
    fit_series = component_fits[col].copy()
    forecast_series = component_forecasts[col]
    
    fit_series.iloc[:13] = np.nan
    
    ax.plot(full_actual_series.index, full_actual_series, label='Observado Real', color='#1f77b4', alpha=0.4, linewidth=2)
    ax.plot(fit_series.index, fit_series, label='Ajuste Histórico (Treino)', color='red', linestyle='--', linewidth=1.5)
    ax.plot(forecast_series.index, forecast_series, label='Previsão (Teste 24m)', color='orange', linewidth=2.5)
    
    ax.axvline(x=test_total.index[0], color='black', linestyle=':', alpha=0.6, label='Início da Previsão')
    
    ax.set_title(f"Ajuste & Previsão: {nomes_pt[col]}", fontweight='normal')
    ax.set_ylabel("Consumo (MMcf)", fontweight='normal')
    ax.grid(True, alpha=0.3)
    
    if i == 0:
        ax.legend(prop={'weight': 'normal'}, loc='upper left')

plt.tight_layout()
plt.show()

# ==========================================
# 6. DIAGNÓSTICO DE RESÍDUOS (Agregado)
# ==========================================
residuals = (train_total - bottom_up_fitted).dropna()
residuals = residuals.iloc[13:]

print("\nGerando gráficos de diagnóstico para os resíduos agregados...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0,0].plot(residuals, color='#1f77b4')
axes[0,0].set_title("Resíduos Padronizados (Total Agregado)", fontweight='normal')
axes[0,0].axhline(0, color='black', linestyle='--')

axes[0,1].hist(residuals, bins=30, density=True, alpha=0.6, color='#1f77b4')
xmin, xmax = axes[0,1].get_xlim()
x = np.linspace(xmin, xmax, 100)
p = stats.norm.pdf(x, residuals.mean(), residuals.std())
axes[0,1].plot(x, p, 'k', linewidth=2, label='Dist. Normal')
axes[0,1].set_title("Histograma com Densidade Estimada", fontweight='normal')
axes[0,1].legend(prop={'weight': 'normal'})

stats.probplot(residuals, dist="norm", plot=axes[1,0])
axes[1,0].set_title("Q-Q Plot Normal", fontweight='normal')
axes[1,0].set_xlabel("Quantis Teóricos", fontweight='normal')
axes[1,0].set_ylabel("Quantis da Amostra", fontweight='normal')

plot_acf(residuals, ax=axes[1,1], lags=48)
axes[1,1].set_title("Correlograma (ACF) dos Resíduos", fontweight='normal')

plt.tight_layout()
plt.show()

# ==========================================
# 7. TESTE LJUNG-BOX
# ==========================================
print("\n--- Teste Ljung-Box para Ruído Branco (Resíduos Agregados) ---")
print("Hipótese Nula: Os resíduos são independentes (Ruído Branco)")
print("Se o valor-p < 0.05, rejeitamos a hipótese nula.\n")
lb_test = acorr_ljungbox(residuals, lags=[12, 24, 36], return_df=True)
print(lb_test)
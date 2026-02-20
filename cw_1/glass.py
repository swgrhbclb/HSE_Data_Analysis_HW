#!/usr/bin/env python3
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#задание 1 загрузить csv и посчитать статистики в json 
df = pd.read_csv("glass.csv")
print(df.head()) 
result = {}  
n_values = df['n'].values
ids = df['id'].values 
k_values = df['K'].values 
all_stats = {
    "mean": float(np.mean(n_values)),
    "std": float(np.std(n_values, ddof=1)),
    "min": {
        "id": str(ids[np.argmin(n_values)]),
        "value": float(np.min(n_values))
    },
    "max": {
        "id": str(ids[np.argmax(n_values)]),
        "value": float(np.max(n_values))
    },
    "q25": float(np.percentile(n_values, 25)),
    "median": float(np.median(n_values)),
    "q75": float(np.percentile(n_values, 75))
}
result["all"] = all_stats
k_free_mask = k_values == 0
k_free_n = n_values[k_free_mask]
k_free_ids = ids[k_free_mask]

if len(k_free_n) > 0:
    k_free_stats = {
        "mean": float(np.mean(k_free_n)),
        "std": float(np.std(k_free_n, ddof=1)),
        "min": {
            "id": str(k_free_ids[np.argmin(k_free_n)]),
            "value": float(np.min(k_free_n))
        },
        "max": {
            "id": str(k_free_ids[np.argmax(k_free_n)]),
            "value": float(np.max(k_free_n))
        },
        "q25": float(np.percentile(k_free_n, 25)),
        "median": float(np.median(k_free_n)),
        "q75": float(np.percentile(k_free_n, 75))
    }
    result["K_free"] = k_free_stats
else:
    result["K_free"] = {}
with open('glass.json', 'w') as f:
    json.dump(result, f, indent=3)
#задание 2 список составов с мин количеством компонент
component_cols = ['Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe']
component_counts = (df[component_cols] > 0).sum(axis=1)
min_components = component_counts.min()
simple_samples = df[component_counts == min_components]['id'].astype(str).tolist()
with open('elem.json', 'w') as f:
    json.dump(simple_samples, f)

#задание 3 графики для каждого элмента
n_array = df['n'].values 
elements_array = df[component_cols].values

for i, element in enumerate(component_cols):
    plt.figure(figsize=(8, 6)) 
    plt.scatter(elements_array[:, i], n_array, alpha=0.6, s=30)
    plt.xlabel(f'Содержание {element}')
    plt.ylabel('Показатель преломления (n)')
    plt.title(f'Зависимость n от содержания {element}')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'scatter_{element}.png', dpi=100)
    plt.close()
#задание 4 оценить линейную модель
X = elements_array
X_with_bias = np.column_stack([np.ones(len(X)), X])
y = n_values
coeffs, residuals, rank, s = np.linalg.lstsq(X_with_bias, y, rcond=None)

linear_results = {
    "cost": float(residuals[0]) if len(residuals) > 0 else 0.0, 
    "params": dict(zip(['bias'] + component_cols, map(float, coeffs)))
}

with open('linear.json', 'w') as f:
    json.dump(linear_results, f, indent=3)
#задание 5 график предикт версус реальность
y_pred = X_with_bias @ coeffs
y_min, y_max = np.min(y), np.max(y)
plt.figure(figsize=(8, 8))
plt.scatter(y, y_pred, alpha=0.6, s=30)
plt.plot([y_min, y_max], [y_min, y_max], 'r--', lw=2, label='Идеальное совпадение')
plt.xlabel('Реальные значения n')
plt.ylabel('Предсказанные значения n')
plt.title('Линейная модель: предсказание vs реальность')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('linear.png', dpi=100)
plt.close()
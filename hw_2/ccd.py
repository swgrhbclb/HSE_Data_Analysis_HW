import argparse
import numpy as np
import matplotlib.pyplot as plt
import json
from astropy.io import fits
from lsp import lstsq

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('filename', type=str, help='Path to ccd.fits')
    args = parser.parse_args()
    print(args.filename)
    
    #загрузка данных
    with fits.open(args.filename) as hdul:
        data = hdul[0].data.reshape(100, 2, -1)      #(100,2,324887)
    
    #вias из первой пары
    bias = np.mean(data[0].astype(np.int32))         #смещение нуля
    
    #вычисление x и sigma^2_delta_x
    n_pairs = 100
    x = np.zeros(n_pairs)
    y = np.zeros(n_pairs)
    
    for i in range(n_pairs):
        f1 = data[i, 0].astype(np.int32)            #конвертация в int32 очень важно без этого gain был отрицательным и я очень сильно ломал голову
        f2 = data[i, 1].astype(np.int32)            
        x[i] = (np.mean(f1) + np.mean(f2)) / 2      #средний сигнал
        diff = f1 - f2                              #поэлементная разность
        y[i] = np.var(diff, ddof=1)                #дисперсия разности
    
    x = x - bias                                    #вычитаем смещение
    x_fit = x[1:]                                   #без bias-пары
    y_fit = y[1:]
    
    #обычный МНК
    A = np.column_stack((x_fit, np.ones_like(x_fit)))
    coeff, _, cov = lstsq(A, y_fit, method='svd')
    k, b = coeff                                   #y = kx + b
    
    #пересчет в gain и ron
    gain = 2 / k
    ron = np.sqrt(b * gain**2 / 2)
    
    #ошибки через ковариационную матрицу
    var_k = cov[0, 0]
    var_b = cov[1, 1]
    
    dg_dk = -2 / k**2
    dr_dk = b / (np.sqrt(2 * b / k**2) * k**3)
    dr_db = 1 / (np.sqrt(8 * b / k**2) * k**2)
    
    gain_err = np.sqrt(var_k * dg_dk**2)
    ron_err = np.sqrt(var_k * dr_dk**2 + var_b * dr_db**2)
    
    #вootstrap
    n_bootstrap = 10000
    n_points = len(x_fit)
    boot_gain = np.zeros(n_bootstrap)
    boot_ron = np.zeros(n_bootstrap)
    
    for i in range(n_bootstrap):
        idx = np.random.randint(0, n_points, n_points)
        A_boot = A[idx]
        y_boot = y_fit[idx]
        
        coeff_boot, _, _ = lstsq(A_boot, y_boot, method='svd')
        k_boot, b_boot = coeff_boot
        
        boot_gain[i] = 2 / k_boot
        boot_ron[i] = np.sqrt(b_boot * boot_gain[i]**2 / 2)
    
    boot_gain_err = np.std(boot_gain, ddof=1)
    boot_ron_err = np.std(boot_ron, ddof=1)
    
    #взвешенный МНК
    weights = 1 / np.sqrt(4 * x_fit**2 + x_fit + 1)
    Aw = A * weights[:, np.newaxis]
    yw = y_fit * weights
    
    coeff_w, _, cov_w = lstsq(Aw, yw, method='svd')
    k_w, b_w = coeff_w
    
    gain_w = 2 / k_w
    ron_w = np.sqrt(b_w * gain_w**2 / 2)
    
    var_kw = cov_w[0, 0]
    var_bw = cov_w[1, 1]
    
    gain_w_err = np.sqrt(var_kw * (2 / k_w**2)**2)
    ron_w_err = np.sqrt(var_kw * (ron_w/k_w)**2 + var_bw * (gain_w**2/(4*ron_w))**2)
    
    #график
    plt.figure(figsize=(10, 6))
    plt.scatter(x_fit, y_fit, s=10, alpha=0.7, label='Data')
    x_line = np.linspace(0, np.max(x_fit), 100)
    plt.plot(x_line, k * x_line + b, 'r-', label=f'LS: gain={gain:.3f}, ron={ron:.2f}')
    plt.plot(x_line, k_w * x_line + b_w, 'g--', label=f'WLS: gain={gain_w:.3f}, ron={ron_w:.2f}')
    plt.xlabel('x (ADU)')
    plt.ylabel('σ²_Δx (ADU²)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('ccd.png', dpi=150)
    
    #json
    result = [
        {
            "method": "least_squares",
            "ron": round(ron, 2),
            "ron_err": round(ron_err, 2),
            "gain": round(gain, 3),
            "gain_err": round(gain_err, 3)
        },
        {
            "method": "weighted_least_squares",
            "ron": round(ron_w, 2),
            "ron_err": round(ron_w_err, 2),
            "gain": round(gain_w, 3),
            "gain_err": round(gain_w_err, 3)
        },
        {
            "method": "bootstrap",
            "ron": round(np.mean(boot_ron), 2),
            "ron_err": round(boot_ron_err, 2),
            "gain": round(np.mean(boot_gain), 3),
            "gain_err": round(boot_gain_err, 3)
        }
    ]
    
    with open('ccd.json', 'w') as f:
        json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()
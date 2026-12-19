#Імпорт необхідних бібліотек
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp

#Вихідні дані лабораторної роботи відповідно до варіанту
lam = 3.2 #довжина хвилі, см
h = 28.0 #відстань між стрижнями, см
l = 23.7 #довжина стрижня, см
d = 2.3 #середній діаметр стрижня, см
eps_r = 2.2 #відносна діелектрична проникність

theta_deg = np.linspace(0, 90, 9001) #кути від 0 до 90 градусів
theta_rad = np.radians(theta_deg)

#Розрахунок коефіцієнта уповільнення
xi = 1 + lam / (2 * l)
print(f"Коефіцієнт уповільнення ξ = {xi:.4f}\n")

#лямбда-функція
def Lambda1(x):
    return np.divide(2 * sp.special.j1(x), x, out=np.ones_like(x, dtype=float), where=np.abs(x) >= 1e-6)

#множник хвилі, що біжить
F_B = np.abs(((xi - 1) / (xi - np.cos(theta_rad))) * (np.sin((np.pi * l / lam) * (xi - np.cos(theta_rad))) /
                                                      np.sin((np.pi * l / lam) * (xi - 1))))
#ДС елемента
u = (np.pi * d / lam) * np.sin(theta_rad)
F_1H = Lambda1(u)
F_1E = Lambda1(u) * np.cos(theta_rad)

#множник грат для двох стрижнів
F_C = np.abs(np.cos((np.pi * h / lam) * np.sin(theta_rad)))

#Нормовані ДС
def norm(arr):
    return arr / np.max(arr)

F_Hs = norm(F_B * F_1H)
F_Es = norm(F_B * F_1E)
F_Hd = norm(F_B * F_1H * F_C)
F_Ed = norm(F_B * F_1E * F_C)

#Ширина головної пелюстки
def hpbw_z(pattern):
    j = 0
    while j + 1 < len(pattern) and pattern[j + 1] >= 0.707:
        j += 1
    return 2 * theta_deg[j]

#Аналіз ДС
def analyze(pattern, name):
    print(f"\n\nАналіз ДС: {name}")

    hpbw = hpbw_z(pattern)
    print(f"Ширина головної пелюстки на рівні 0.707: {hpbw:.4f}°")

    #пошук нулів та бічних пелюсток
    peaks, _ = sp.signal.find_peaks(pattern)
    nulls, _ = sp.signal.find_peaks(-pattern)

    #фільтр нулів
    null = [theta_deg[n] for n in nulls if pattern[n] < 0.05]
    if pattern[-1] < 0.05:
        null.append(90.0)

    #фільтр бічних пелюсток
    peak = [p for p in peaks if pattern[p] > 0.01]

    print("Таблиця нулів та бічних пелюсток:")
    print("| Тип | Кут θ, град. | Рівень | Рівень, дБ |")
    print("|---|---|---|---|")

    for n_ang in null:
        idx = np.argmin(np.abs(theta_deg - n_ang))
        val = pattern[idx]
        db = 20 * np.log10(val)
        print(f"| Нуль | {n_ang:.2f} | {val:.4f} | {db:.2f} |")

    for p in peak:
        val = pattern[p]
        db = 20 * np.log10(val)
        print(f"| Бічна пелюстка | {theta_deg[p]:.2f} | {val:.4f} | {db:.2f} |")
    return null, peak, hpbw

null_H1, peak_H1, hpbw_H1 = analyze(F_Hs, "Один стрижень, площина H")
null_E1, peak_E1, hpbw_E1 = analyze(F_Es, "Один стрижень, площина E")
null_H2, peak_H2, hpbw_H2 = analyze(F_Hd, "Два стрижні, площина H")
null_E2, peak_E2, hpbw_E2 = analyze(F_Ed, "Два стрижні, площина E")

#Позначення на лінійних графіках
def mark_linear(ax, pattern, null_deg, peak_idx, color):
    #нулі
    for ang in null_deg:
        idx = np.argmin(np.abs(theta_deg - ang))
        val = pattern[idx]
        ax.plot(ang, val, 'o', color=color, markersize=4)

    #максимуми
    for p in peak_idx:
        ang = theta_deg[p]
        val = pattern[p]
        ax.plot(ang, val, 'o', color=color, markersize=4)
        ax.annotate(f"{val:.2f}", xy=(ang, val), xytext=(0, 6), textcoords="offset points", fontsize=7, color=color, ha='center')

#Позначення на полярних графіках
def mark_polar(ax, pattern, nulls_deg, peaks_idx, color):
    #нулі
    for ang in nulls_deg:
        idx = np.argmin(np.abs(theta_deg - ang))
        val = pattern[idx]
        for a in (ang, -ang):
            ax.scatter(np.radians(a), val, color=color, s=22, marker='o')
        ax.text(np.radians(ang), val, f"{val:.2f}", fontsize=5, color=color, ha='center', va='bottom')

    #максимуми
    for p in peaks_idx:
        ang = theta_deg[p]
        val = pattern[p]
        for a in (ang, -ang):
            ax.scatter(np.radians(a), val, color=color, s=22, marker='s')
        ax.text(np.radians(ang), val, f"{val:.2f}", fontsize=5, color=color, ha='center', va='bottom')

#Будування графіків
#спочатку лінійні графіки, один стрижень
fig_single_lin, ax_single_lin = plt.subplots(figsize=(12, 5))
ax_single_lin.plot(theta_deg, F_Hs, label="H-площина", color='blue')
ax_single_lin.plot(theta_deg, F_Es, label="E-площина", color='red')
ax_single_lin.axhline(0.707, color='gray', linestyle='--', label='Рівень 0.707')
mark_linear(ax_single_lin, F_Hs, null_H1, peak_H1, 'blue')
mark_linear(ax_single_lin, F_Es, null_E1, peak_E1, 'red')
ax_single_lin.set_title("ДС однострижневої ДСА")
ax_single_lin.set_xlabel("Кут θ, градуси")
ax_single_lin.set_ylabel("Нормована амплітуда")
ax_single_lin.set_xlim(0, 90)
ax_single_lin.set_ylim(0, 1)
ax_single_lin.grid(True, linestyle='--', alpha=0.7)
ax_single_lin.legend()
plt.tight_layout()
plt.savefig("ДС з одним стрижнем.png", dpi=300)

#два стрижні
fig_double_lin, ax_double_lin = plt.subplots(figsize=(12, 5))
ax_double_lin.plot(theta_deg, F_Hd, label="H-площина", color='blue')
ax_double_lin.plot(theta_deg, F_Ed, label="E-площина", color='red')
ax_double_lin.axhline(0.707, color='gray', linestyle='--', label='Рівень 0.707')
mark_linear(ax_double_lin, F_Hd, null_H2, peak_H2, 'blue')
mark_linear(ax_double_lin, F_Ed, null_E2, peak_E2, 'red')
ax_double_lin.set_title("ДС двохстрижневої ДСА")
ax_double_lin.set_xlabel("Кут θ, градуси")
ax_double_lin.set_ylabel("Нормована амплітуда")
ax_double_lin.set_xlim(0, 90)
ax_double_lin.set_ylim(0, 1)
ax_double_lin.grid(True, linestyle='--', alpha=0.7)
ax_double_lin.legend()
plt.tight_layout()
plt.savefig("ДС з двома стрижнями.png", dpi=300)

#далі полярні графіки
theta_full = np.concatenate((-theta_deg[::-1], theta_deg[1:]))
theta_full_rad = np.radians(theta_full)

def mirror(arr):
    return np.concatenate((arr[::-1], arr[1:]))

#один стрижень
fig_polar_single, ax_single = plt.subplots(figsize=(10, 10), subplot_kw={'projection': 'polar'})
ax_single.plot(theta_full_rad, mirror(F_Hs), color='blue', linewidth=1.5, label="H-площина")
ax_single.plot(theta_full_rad, mirror(F_Es), color='red', linewidth=1.5, label="E-площина")
mark_polar(ax_single, F_Hs, null_H1, peak_H1, 'blue')
mark_polar(ax_single, F_Es, null_E1, peak_E1, 'red')
ax_single.set_theta_zero_location("N")
ax_single.set_theta_direction(-1)
ax_single.set_thetamin(-90)
ax_single.set_thetamax(90)
ax_single.set_thetagrids(np.arange(-90, 91, 15))
ax_single.set_ylim(0, 1)
ax_single.grid(True, linestyle='--', alpha=0.7)
ax_single.set_title("Полярна ДС однострижневої ДСА")
ax_single.legend(loc='upper right')
plt.tight_layout()
plt.savefig("Полярна ДС з одним стрижнем.png", dpi=300)

#два стрижні
fig_polar_double, ax_double = plt.subplots(figsize=(10, 10), subplot_kw={'projection': 'polar'})

ax_double.plot(theta_full_rad, mirror(F_Hd),color='blue', linewidth=1.5, label="H-площина")
ax_double.plot(theta_full_rad, mirror(F_Ed),color='red', linewidth=1.5, label="E-площина")
mark_polar(ax_double, F_Hd, null_H2, peak_H2, 'blue')
mark_polar(ax_double, F_Ed, null_E2, peak_E2, 'red')
ax_double.set_theta_zero_location("N")
ax_double.set_theta_direction(-1)
ax_double.set_thetamin(-90)
ax_double.set_thetamax(90)
ax_double.set_thetagrids(np.arange(-90, 91, 15))
ax_double.set_ylim(0, 1)
ax_double.grid(True, linestyle='--', alpha=0.7)
ax_double.set_title("Полярна ДС двохстрижневої ДСА")
ax_double.legend(loc='upper right')
plt.tight_layout()
plt.savefig("Полярна ДС з двома стрижнями.png", dpi=300)
plt.show()
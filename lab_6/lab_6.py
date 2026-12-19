#Імпорт необхідних бібліотек
import numpy as np
import matplotlib.pyplot as plt

#Вихідні дані лабораторної роботи відповідно до варіанту
lam = 3.2 #довжина хвилі
D = 1.2 #діаметр дзеркала
f = 0.3 #фокусна відстань

#розрахунок всіх необхідних величин
R0_p = (D / 2.0) / (2.0 * f)
k = 2.0 * np.pi / (lam / 100)
kR0 = k * (D / 2.0)
v = 3.5 * R0_p

theta_deg = np.linspace(-90, 90, 10000) #кут -90; 90
theta = np.radians(theta_deg) #кут переведений до радіан

#Факторіал для функцій Бесселя
def fact(n):
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res

#Функція Бесселя
def bessel(n, x):
    x_arr = np.asarray(x, dtype=float)
    scal = (x_arr.ndim == 0)
    x_arr = np.atleast_1d(x_arr)
    result = np.zeros_like(x_arr)
    small = np.abs(x_arr) < 10.0

    if np.any(small):
        xs = x_arr[small]
        half = xs / 2.0
        s = np.zeros_like(xs)

        for m in range(60):
            s += ((-1.0) ** m / (fact(m) * fact(m + n))) * half ** (2 * m)
        result[small] = half ** n * s

    large = ~small
    if np.any(large):
        xl = x_arr[large]
        ax = np.abs(xl)
        asym = np.sqrt(2.0 / (np.pi * ax)) * np.cos(ax - (n + 0.5) * np.pi / 2.0)
        sign = np.where(xl < 0, (-1.0) ** n, 1.0)
        result[large] = sign * asym
    return result[0] if scal else result

#ділення
def div(num, den, eps=1e-10):
    dens = np.where(np.abs(den) < eps, np.where(den >= 0, eps, -eps), den)
    return num / dens

#Розрахунок ДС
u = kR0 * np.sin(theta)

J0_u = bessel(0, u)
J1_u = bessel(1, u)
J2_u = bessel(2, u)
J0_v = bessel(0, v)
J1_v = bessel(1, v)
J1_15v = bessel(1, 1.5 * v)
J2_15v = bessel(2, 1.5 * v)

den_norm = 0.74 * J1_v / v + 0.13
term1 = 0.74 * div(v * J1_v * J0_u - u * J1_u * J0_v, v ** 2 - u ** 2)
term2 = 0.26 * np.where(np.abs(u) < 1e-10,0.5, J1_u / u)
term3 = 0.25 * div(u * J1_u * J2_15v - 1.5 * v * J1_15v * J2_u, (1.5 * v) ** 2 - u ** 2)

FE = (np.cos(theta / 2.0) ** 2) * (term1 + term2 + term3) / den_norm
FH = (np.cos(theta / 2.0) ** 2) * (term1 + term2 - term3) / den_norm
FH_norm = np.abs(FH) / np.max(np.abs(FH))
FE_norm = np.abs(FE) / np.max(np.abs(FE))

#Визначення нулів та максимумів бокових пелюсток
def find_extr(F, angles):
    maxi, mini = [], []
    for i in range(1, len(F) - 1):
        if F[i] > F[i - 1] and F[i] > F[i + 1]:
            maxi.append(i)
        elif F[i] < F[i - 1] and F[i] < F[i + 1]:
            mini.append(i)
    return maxi, mini

max_H, min_H = find_extr(FH_norm, theta_deg)
max_E, min_E = find_extr(FE_norm, theta_deg)
n_H = [i for i in min_H if FH_norm[i] < 0.05]
n_E = [i for i in min_E if FE_norm[i] < 0.05]
m_H = int(np.argmax(FH_norm))
m_E = int(np.argmax(FE_norm))
side_H = [i for i in max_H if i != m_H and FH_norm[i] > 0.01]
side_E = [i for i in max_E if i != m_E and FE_norm[i] > 0.01]

#Знаходження ширини головної пелюстки при 0,707
def get_width(F, angles):
    c = np.argmax(F)
    idx_left = np.where(F[:c] <= 0.707)[0]
    left = angles[idx_left[-1]]
    idx_right = np.where(F[c:] <= 0.707)[0]
    right = angles[c + idx_right[0]]

    if left is None or right is None:
        return np.nan
    return right - left

width_H = get_width(FH_norm, theta_deg)
width_E = get_width(FE_norm, theta_deg)

#Виведення результатів розрахунків
print(f"R0/p = {R0_p:.1f}; k = {k:.4f}; kR0 = {kR0:.4f}; v = {v:.2f}")
print(f"\nШирина головної пелюстки у площині H: {width_H:.3f} град.")
print(f"Ширина головної пелюстки у площині E: {width_E:.3f} град.")

print("\nМаксимуми бокових пелюсток у площині H:")
for i in side_H:
    print(f"{theta_deg[i]:.3f} град., рівень = {FH_norm[i]:.4f}")

print("\nМаксимуми бокових пелюсток у площині E:")
for i in side_E:
    print(f"{theta_deg[i]:.3f} град., рівень = {FE_norm[i]:.4f}")

print("\nНулі у площині H:")
for i in n_H:
    if theta_deg[i] > 0:
        print(f"±{theta_deg[i]:.3f} град.")

print("\nНулі у площині E:")
for i in n_E:
    if theta_deg[i] > 0:
        print(f"±{theta_deg[i]:.3f} град.")

th_tab = np.arange(0, 90.1, 5)
FH_tab = np.interp(th_tab, theta_deg, FH_norm)
FE_tab = np.interp(th_tab, theta_deg, FE_norm)

#Побудова графіків
#нормована ДС
plt.figure(figsize=(10, 6))
plt.plot(theta_deg, FH_norm, label="F_H(θ)")
plt.plot(theta_deg, FE_norm, label="F_E(θ)")
plt.axhline(0.707, linestyle="--", label="0.707")

#позначки максимумів
plt.plot(theta_deg[side_H], FH_norm[side_H], marker='o', color='C0', markersize=5, linestyle='None', label='Макс. бічних пелюсток F_H')
plt.plot(theta_deg[side_E], FE_norm[side_E], marker='o', color='C1', markersize=5, linestyle='None', label='Макс. бічних пелюсток F_E')

plt.xlabel("θ, градуси")
plt.ylabel("Нормована ДС")
plt.title("Нормовані ДС у площинах H та E")
plt.grid()
plt.legend()
plt.xlim(0, 90)
plt.ylim(0, 1)
plt.savefig("ДС у площині Н та Е.png", dpi=300)
plt.show()

#радіальна ДС
fig2 = plt.figure(figsize=(8, 8))
ax = fig2.add_subplot(111, projection="polar")
ax.plot(theta, FH_norm, label="$F_H(θ)$")
ax.plot(theta, FE_norm, label="$F_E(θ)$")

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_thetagrids(range(0, 360, 10))
ax.set_title("Радіальні ДС у площинах H та E")
ax.legend()
plt.savefig("ДС радіальна.png", dpi=300)
plt.show()


#через таку складність графіка з багатою кількістю дрібних елементів, також додано більш детальний графік обох площин
fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
plot_data = [("E", FE_norm, width_E, side_E, n_E), ("H", FH_norm, width_H, side_H, n_H)]

for ax, (name, F, width, sides, nuls) in zip(axs, plot_data):
    ax.plot(theta_deg, F, label=f"F_{name}(θ)")
    ax.axhline(0.0, color="black", alpha=0.5)
    ax.axhline(0.707, color="red", linestyle="--", label="0.707")

    for i in nuls:
        ax.axvline(theta_deg[i], color="gray", ls=":")

    for i in sides:
        ax.plot(theta_deg[i], F[i], "x", color="red")

    ax.set_title(f"ДС у площині {name}")
    ax.set_ylabel("Нормована ДС")
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.1, 1.05)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

axs[-1].set_xlabel("θ, град")
plt.tight_layout()
plt.savefig("Детальніша ДС.png", dpi=300)
plt.show()
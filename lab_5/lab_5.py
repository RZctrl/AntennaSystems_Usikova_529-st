#Імпорт необхідних бібліотек
import numpy as np
import matplotlib.pyplot as plt

#Вихідні дані лабораторної роботи відповідно до варіанту
l = 3.2 #довжина хвилі, см
N = 5 #кількість щілин
gap_l = 2.0 #довжина щілини, см
d = 4.0 #відстань між сусідніми щілинами, см
a = 2.3 #стандартно прийнята ширина широкої стінки хвилеводу МЕК-100, см
nu = 0 #фазовий параметр типу розташування щілин. тут поздовжні щілини у вузькій стінці, тому ν=0 без чергування фази

#Розрахунок довжини хвилі у хвилеводі
lambda_wave = l / np.sqrt(1.0 - (l / (2.0 * a)) ** 2)
k = 2.0 * np.pi / l

theta_deg = np.linspace(-90.0, 90.0, 10000)
theta = np.deg2rad(theta_deg)
sin_t = np.sin(theta)
cos_t = np.cos(theta)

#Розрахунок ДС одиночної напівхвильової щілини у площині Н
F1H = np.zeros_like(theta)
val = np.abs(cos_t) > 1e-10
F1H[val] = np.cos((np.pi / 2.0) * sin_t[val]) / cos_t[val]
F1H_norm = F1H / np.max(F1H)

#Розрахунок множнику решітки у площині
psi = k * d * sin_t - 2 * np.pi * d / lambda_wave + nu * np.pi
FHC = np.abs(np.sinc(N * psi / (2 * np.pi)) / np.sinc(psi / (2 * np.pi)))

FH = (F1H * FHC) / np.max(F1H * FHC) #повна нормована ДС у площині Н
FE = np.ones_like(theta) #площина Е, при тому, що FE(θ) = 1

def find_extr(F):
    maxi, mini = [], []
    for i in range(1, len(F) - 1):
        if F[i] > F[i - 1] and F[i] > F[i + 1]:
            maxi.append(i)
        elif F[i] < F[i - 1] and F[i] < F[i + 1]:
            mini.append(i)
    return maxi, mini

#Розрахунок напрямків нулів множника решітки
m_val = np.arange(-30, 31)
arg_null = l * m_val / (d * N) + l / lambda_wave - nu * l / (2 * d)
null_angle = np.rad2deg(np.arcsin(arg_null[(np.abs(arg_null) <= 1) & (m_val % N != 0)]))


#Розрахунок напрямків максимумів бічних пелюсток
n_val = np.arange(-30, 31)
arg_max = ((2 * n_val + 1) * l / (2 * d * N) + l / lambda_wave - nu * l / (2 * d))
side_angle = np.rad2deg(np.arcsin(arg_max[(np.abs(arg_max) <= 1) & (n_val != 0)]))

#ширина головної пелюстки за рівнем 0,707
def get_width(F, angles):
    c = np.argmax(F)
    idx_left = np.where(F[:c] <= 0.707)[0]
    left = angles[idx_left[-1]]
    idx_right = np.where(F[c:] <= 0.707)[0]
    right = angles[c + idx_right[0]]
    return left, right, right - left

left_hp, right_hp, hpbw = get_width(FH, theta_deg)
peak_idx = int(np.argmax(FH))
peak_angle = theta_deg[peak_idx]
peak_val = FH[peak_idx]

max_FH, min_FH = find_extr(FH)
side_FH = [i for i in max_FH if i != peak_idx and FH[i] > 0.01]
null_FH = [i for i in min_FH if FH[i] < 0.05]
max_F1H, min_F1H = find_extr(F1H_norm)

if F1H_norm[0] < 0.05:
    min_F1H.append(0)
if F1H_norm[-1] < 0.05:
    min_F1H.append(len(F1H_norm) - 1)

max_FHC, min_FHC = find_extr(FHC)

#Ширина за першими нулями
left_null_fact = [i for i in null_FH if theta_deg[i] < peak_angle]
right_null_fact = [i for i in null_FH if theta_deg[i] > peak_angle]
if left_null_fact and right_null_fact:
    null_width = theta_deg[right_null_fact[0]] - theta_deg[left_null_fact[-1]]

print(f"Максимум головної пелюстки: θ = {peak_angle:.3f}°")
print(f"Ширина головної пелюстки (0,707): {hpbw:.3f}°")
print(f"Ширина головної пелюстки (перші нулі): {null_width:.3f}°\n")

for i in null_FH:
    print(f"Нулі в площині Н = {theta_deg[i]:+.3f}°")

print("\nМаксимуми бічних пелюсток в площині Н:")
for i in side_FH:
    print(f"{theta_deg[i]:+.3f}°, FH = {FH[i]:.4f}")

#Побудова графіків
fig1, axes1 = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

#одиночна щілина
axes1[0].plot(theta_deg, F1H_norm)
axes1[0].set_title("ДС одиночної щілини")
axes1[0].set_ylabel("Нормована ДС")
axes1[0].set_xlim(-90, 90)
axes1[0].set_ylim(0, 1.1)
axes1[0].grid(True)

#множник решітки
axes1[1].plot(theta_deg, FHC, label="FH(θ)")
axes1[1].axvline(0, color="gray", linestyle="--")
axes1[1].plot(theta_deg[max_FHC], FHC[max_FHC], "ro", label="максимуми")
axes1[1].plot(theta_deg[min_FHC], FHC[min_FHC], "bo", label="мінімуми")
for i in max_FHC:
    axes1[1].annotate(f"{FHC[i]:.2f}", (theta_deg[i], FHC[i]), textcoords="offset points", xytext=(0, 10), fontsize=10)
axes1[1].set_title("Множник решітки")
axes1[1].set_ylabel("Нормована ДС")
axes1[1].set_ylim(0, 1.1)
axes1[1].grid(True)
axes1[1].legend()

#площина Е
axes1[2].plot(theta_deg, FE, label="FE(θ)")
axes1[2].plot(0, 1, "ro", ms=4, label="максимум")
axes1[2].annotate("1.000", (0, 1), textcoords="offset points", xytext=(0, 8), fontsize=10)
axes1[2].set_title("ДС у площині Е")
axes1[2].set_xlabel("θ, град")
axes1[2].set_ylabel("Нормована ДС")
axes1[2].set_ylim(0, 1.1)
axes1[2].grid(True)
axes1[2].legend()
fig1.tight_layout()
fig1.savefig("ДС лінійні значення.png", dpi=300)

#повна лінійна ДС у площині Н
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 6))
ax2.plot(theta_deg, FH, label="FH(θ)")
ax2.axhline(0.707, linestyle="--", label="0,707")
ax2.axvline(0, color="gray", linestyle="--")

ax2.plot(peak_angle, peak_val)
ax2.annotate(f"{peak_val:.3f}", (peak_angle, peak_val), textcoords="offset points", xytext=(0, 10))
ax2.plot(theta_deg[side_FH], FH[side_FH], "ro", label="максимуми")
for i in side_FH:
    ax2.annotate(f"{theta_deg[i]:.1f}°\n{FH[i]:.3f}", (theta_deg[i], FH[i]), textcoords="offset points", xytext=(0, 9))
ax2.plot(theta_deg[null_FH], FH[null_FH], "bo", label="нулі")
ax2.plot([left_hp, right_hp], [0.707, 0.707], "go", label="точки на рівні 0,707")
ax2.set_title("ДС у площині Н")
ax2.set_xlabel("θ, град")
ax2.set_ylabel("Нормована ДС")
ax2.set_xlim(-90, 90)
ax2.set_ylim(0, 1.1)
ax2.grid(True)
ax2.legend()
fig2.tight_layout()
fig2.savefig("ДС у площині Н.png", dpi=300)

#полярні графіки
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6), subplot_kw={"projection": "polar"})
#одна щілина
axes3[0].plot(theta, F1H_norm)
axes3[0].set_title("Одиночна щілина площини Н")
axes3[0].set_theta_zero_location("N")
axes3[0].set_theta_direction(-1)
axes3[0].set_thetamin(-90)
axes3[0].set_thetamax(90)
axes3[0].set_rlim(0, 1.1)

#площина Е
axes3[1].plot(theta, FE, label="FE(θ)")
axes3[1].plot(0, 1, "ro", label="максимум")
axes3[1].text(0, 1.05, "1.000")
axes3[1].set_title("Площина Е")
axes3[1].set_theta_zero_location("N")
axes3[1].set_theta_direction(-1)
axes3[1].set_thetamin(-90)
axes3[1].set_thetamax(90)
axes3[1].set_rlim(0, 1.1)
fig3.tight_layout()
fig3.savefig("полярні ДС щілини та площини Е.png", dpi=300)

#полярна ДС у площині Н
fig4 = plt.figure(figsize=(8, 8))
ax4 = fig4.add_subplot(1, 1, 1, projection="polar")
ax4.plot(theta, FH, label="FH(θ)")
ax4.plot(theta, np.full_like(theta, 0.707), "--", label="0,707")
ax4.plot(np.deg2rad(peak_angle), peak_val, "ro")
ax4.text(np.deg2rad(peak_angle), peak_val + 0.06, f"{peak_val:.3f}")
ax4.plot(theta[side_FH], FH[side_FH], "ro", label="максимуми")
ax4.plot(theta[null_FH], FH[null_FH], "bo", label="нулі")
ax4.set_title("Повна ДС у площині Н")
ax4.set_theta_zero_location("N")
ax4.set_theta_direction(-1)
ax4.set_thetamin(-90)
ax4.set_thetamax(90)
ax4.set_rlim(0, 1.1)
ax4.legend(loc="upper right")
fig4.tight_layout()
fig4.savefig("полярна ДС площини Н.png", dpi=300)
plt.show()
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

st.set_page_config(page_title="TA-13 Lotka–Volterra", layout="wide")

# ----------------------------
# Helpers
# ----------------------------
def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]

def simulate_lv(params, t_eval, z0):
    alpha, beta, delta, gamma = params
    sol = solve_ivp(
        fun=lambda t, z: lotka_volterra(t, z, alpha, beta, delta, gamma),
        t_span=(float(t_eval.min()), float(t_eval.max())),
        y0=z0,
        t_eval=t_eval,
        method="RK45",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[0], sol.y[1]

def estimate_initial_params(t, x, y):
    # Turunan numerik
    dxdt = np.gradient(x, t)
    dydt = np.gradient(y, t)
    xy = x * y

    # Regresi least squares tanpa intercept: dxdt ≈ alpha*x + (-beta)*xy
    A1 = np.column_stack([x, xy])
    coef1, *_ = np.linalg.lstsq(A1, dxdt, rcond=None)
    alpha0 = float(coef1[0])
    beta0 = float(-coef1[1])

    # dydt ≈ delta*xy + (-gamma)*y
    A2 = np.column_stack([xy, y])
    coef2, *_ = np.linalg.lstsq(A2, dydt, rcond=None)
    delta0 = float(coef2[0])
    gamma0 = float(-coef2[1])

    # Pastikan positif minimal
    alpha0 = max(alpha0, 1e-6)
    beta0  = max(beta0,  1e-12)
    delta0 = max(delta0, 1e-12)
    gamma0 = max(gamma0, 1e-6)

    return np.array([alpha0, beta0, delta0, gamma0], dtype=float)

def fit_params(t, x, y, z0, p0, max_nfev=200):
    x_scale = np.std(x) if np.std(x) > 0 else 1.0
    y_scale = np.std(y) if np.std(y) > 0 else 1.0

    def residuals(p):
        p = np.array(p, dtype=float)
        if np.any(p <= 0):
            return 1e6 * np.ones(2 * len(t))
        xs, ys = simulate_lv(p, t, z0)
        rx = (xs - x) / x_scale
        ry = (ys - y) / y_scale
        return np.concatenate([rx, ry])

    lower = [1e-8, 1e-12, 1e-12, 1e-8]
    upper = [10.0, 10.0, 10.0, 10.0]

    res = least_squares(
        residuals, x0=p0, bounds=(lower, upper), max_nfev=max_nfev
    )
    return res.x, res.cost

# ----------------------------
# UI
# ----------------------------
st.title("TA-13 — Predatory-Prey Lotka–Volterra (Streamlit)")

st.markdown(
    """
Aplikasi ini:
- membaca dataset **C3.csv** (upload),
- memvisualisasi data mentah,
- menjalankan simulasi model **Lotka–Volterra**,
- (opsional) melakukan **fit/tuning parameter** agar simulasi mendekati data,
- menampilkan **overlay time series** dan **phase portrait**.
"""
)

with st.sidebar:
    st.header("1) Input Data")
    uploaded = st.file_uploader("Upload C3.csv", type=["csv"])

    st.header("2) Kolom Dataset")
    st.caption("Jika nama kolom berbeda, sesuaikan di sini.")
    default_time = "time (days)"
    default_x = "algae (10^6 cells/ml)"
    default_y = "rotifers (animals/ml)"

    time_col = st.text_input("Nama kolom waktu", value=default_time)
    x_col = st.text_input("Nama kolom prey (x)", value=default_x)
    y_col = st.text_input("Nama kolom predator (y)", value=default_y)

    st.header("3) Parameter")
    st.caption("Kamu bisa manual atau gunakan tombol Fit.")

    use_fit = st.checkbox("Fit parameter otomatis (least squares)", value=True)
    max_nfev = st.slider("Max iterasi fit (max_nfev)", 50, 800, 200, 50)

# ----------------------------
# Main logic
# ----------------------------
if uploaded is None:
    st.info("Silakan upload file **C3.csv** di sidebar.")
    st.stop()

df = pd.read_csv(uploaded)
df.columns = [c.strip() for c in df.columns]

missing = [c for c in [time_col, x_col, y_col] if c not in df.columns]
if missing:
    st.error(f"Kolom tidak ditemukan: {missing}\n\nKolom yang ada: {df.columns.tolist()}")
    st.stop()

data = df[[time_col, x_col, y_col]].copy()
data = data.sort_values(time_col).reset_index(drop=True)
data[x_col] = data[x_col].interpolate(method="linear")
data[y_col] = data[y_col].interpolate(method="linear")
data = data.dropna(subset=[x_col, y_col]).reset_index(drop=True)

t_data = data[time_col].to_numpy(dtype=float)
x_data = data[x_col].to_numpy(dtype=float)
y_data = data[y_col].to_numpy(dtype=float)

st.subheader("Preview Data")
st.dataframe(data.head(20), use_container_width=True)

# Initial condition
z0 = [float(x_data[0]), float(y_data[0])]

# Estimate initial params
p0 = estimate_initial_params(t_data, x_data, y_data)

colA, colB = st.columns([1, 1])
with colA:
    st.markdown("### Parameter awal (estimasi)")
    st.write({"alpha": p0[0], "beta": p0[1], "delta": p0[2], "gamma": p0[3]})

# If not using fit, allow manual override
with st.sidebar:
    if not use_fit:
        st.header("Manual parameter")
        alpha = st.number_input("alpha", value=float(p0[0]), format="%.10f")
        beta  = st.number_input("beta",  value=float(p0[1]), format="%.10f")
        delta = st.number_input("delta", value=float(p0[2]), format="%.10f")
        gamma = st.number_input("gamma", value=float(p0[3]), format="%.10f")
        p_final = np.array([alpha, beta, delta, gamma], dtype=float)
    else:
        p_final = p0.copy()

# Fit if enabled
fit_cost = None
if use_fit:
    with st.spinner("Melakukan fit parameter..."):
        p_final, fit_cost = fit_params(t_data, x_data, y_data, z0, p0, max_nfev=max_nfev)

with colB:
    st.markdown("### Parameter yang dipakai")
    st.write({"alpha": p_final[0], "beta": p_final[1], "delta": p_final[2], "gamma": p_final[3]})
    if fit_cost is not None:
        st.caption(f"Cost (lebih kecil lebih baik): {fit_cost:.6g}")

# Simulate
try:
    x_sim, y_sim = simulate_lv(p_final, t_data, z0)
except Exception as e:
    st.error(f"Simulasi gagal: {e}")
    st.stop()

# ----------------------------
# Plots
# ----------------------------
st.subheader("Grafik Data Mentah (Time Series)")
fig1 = plt.figure(figsize=(10, 4))
plt.plot(t_data, x_data, "--", label="Data - Prey (Algae)")
plt.plot(t_data, y_data, "--", label="Data - Predator (Rotifers)")
plt.xlabel("Time (days)")
plt.ylabel("Population")
plt.grid(True)
plt.legend()
st.pyplot(fig1, clear_figure=True)

st.subheader("Overlay: Data vs Simulasi")
fig2 = plt.figure(figsize=(10, 4))
plt.plot(t_data, x_data, "--", label="Data - Prey")
plt.plot(t_data, y_data, "--", label="Data - Predator")
plt.plot(t_data, x_sim, "-", label="Simulasi - Prey")
plt.plot(t_data, y_sim, "-", label="Simulasi - Predator")
plt.xlabel("Time (days)")
plt.ylabel("Population")
plt.grid(True)
plt.legend()
st.pyplot(fig2, clear_figure=True)

st.subheader("Phase Portrait (x vs y)")
fig3 = plt.figure(figsize=(5, 5))
plt.plot(x_data, y_data, "--", label="Data")
plt.plot(x_sim, y_sim, "-", label="Simulasi")
plt.xlabel("Prey x (Algae)")
plt.ylabel("Predator y (Rotifers)")
plt.grid(True)
plt.legend()
st.pyplot(fig3, clear_figure=True)

st.subheader("Download parameter hasil akhir")
param_df = pd.DataFrame([{
    "alpha": p_final[0],
    "beta":  p_final[1],
    "delta": p_final[2],
    "gamma": p_final[3],
    "fit_cost": fit_cost
}])
st.download_button(
    "Download parameter.csv",
    data=param_df.to_csv(index=False).encode("utf-8"),
    file_name="lv_parameters.csv",
    mime="text/csv"
)

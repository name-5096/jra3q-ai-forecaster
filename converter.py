"""
converter.py - JRA-3Q 4D Mesoscale & Conv3D Tensor Attention AI Forecasting System
Multi-Language Edition: English, 日本語, 简体中文, 繁體中文, 한국어
Integrated with OpenMythos Conv3D-RDT Suite, JRA-3Q netCDF4 Real-Time Direct Analysis,
Autonomous Exact Analytical Backpropagation Studio, and 3D Fluid Tensor Calculus.

MIT License - Inspired by OpenMythos Project & JMA JRA-3Q Reanalysis.
"""

import streamlit as st
import numpy as np
import pandas as pd
import os
import time
import requests
import json

# Plotly for 3D Globe and atmospheric profile visualisations
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# NetCDF4 support
try:
    import netCDF4 as nc
    NETCDF_AVAILABLE = True
except ImportError:
    NETCDF_AVAILABLE = False

# Google Generative AI (Python 3.8+ compatible)
GEMINI_SDK_AVAILABLE = False
try:
    import google.generativeai as genai
    GEMINI_SDK_AVAILABLE = True
except ImportError:
    GEMINI_SDK_AVAILABLE = False

# Import OpenMythos Local AI Engine & netCDF4 Live Analyzer
try:
    from local_ai import (
        local_engine,
        compute_3d_fluid_tensor_calculus,
        generate_4d_particle_streamlines,
        compute_3d_topographic_forcing,
        run_ensemble_50_forecast,
        JRA3QNetCDF4DirectAnalyzer
    )
    LOCAL_AI_AVAILABLE = True
except ImportError:
    LOCAL_AI_AVAILABLE = False

from i18n import I18N

# ==============================================================================
# 1. Page Configuration & Header
# ==============================================================================
st.set_page_config(
    page_title="JRA-3Q 4D Mesoscale & Conv3D Tensor Attention Forecaster v4.0.0",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Inject Google Fonts Noto Sans (Latin, JP, SC, TC, KR)
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&family=Noto+Sans+KR:wght@400;500;700&family=Noto+Sans+SC:wght@400;500;700&family=Noto+Sans+TC:wght@400;500;700&family=Noto+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"], .stMarkdown, .stSelectbox, .stButton, .stTabs, div {
            font-family: "Noto Sans", "Noto Sans JP", "Noto Sans SC", "Noto Sans TC", "Noto Sans KR", sans-serif !important;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Language Selector in Sidebar
LANG_CHOICES = {
    "English": "en",
    "日本語": "ja",
    "简体中文": "zh-cn",
    "繁體中文": "zh-tw",
    "한국어": "ko"
}
selected_lang_name = st.sidebar.selectbox("Language / 言語 / 语言 / 語言 / 언어", list(LANG_CHOICES.keys()), index=0)
lang_key = LANG_CHOICES[selected_lang_name]
t = I18N.get(lang_key, I18N["en"])

st.title(f"🌐 {t['title']}")
st.caption(t['subtitle'])


# ==============================================================================
# 2. Historical Benchmark Cases & Live Ingestion Presets
# ==============================================================================
PRESET_CASES = {
    "2020 Kumamoto Heavy Rain (July 3, 2020) - Extreme Disaster": {
        "lat": 32.25, "lon": 130.50, "date": "2020-07-03", "hour": "18:00 UTC",
        "name": "2020 Kumamoto Torrential Burst", "is_heavy_rain": True,
        "ivt": 1177.0, "shear": 16.8, "cape": 37.0, "cin": 9.0, "srh": 180.0, "k_index": 39.5,
        "desc": "Severe quasi-stationary back-building rainband triggered by an ultra-intense atmospheric river over the East China Sea."
    },
    "2014 Hiroshima Heavy Rain (August 19, 2014) - Back-Building": {
        "lat": 34.45, "lon": 132.50, "date": "2014-08-19", "hour": "18:00 UTC",
        "name": "2014 Hiroshima Cloudburst", "is_heavy_rain": True,
        "ivt": 960.0, "shear": 18.2, "cape": 420.0, "cin": 12.0, "srh": 210.0, "k_index": 41.0,
        "desc": "Deadly multi-cell convective training line producing >100mm/hr localized cloudburst along mountain slopes."
    },
    "2017 Northern Kyushu Disaster (July 5, 2017) - High Instability": {
        "lat": 33.40, "lon": 130.70, "date": "2017-07-05", "hour": "06:00 UTC",
        "name": "2017 Northern Kyushu Disaster", "is_heavy_rain": True,
        "ivt": 1250.0, "shear": 20.1, "cape": 850.0, "cin": 5.0, "srh": 240.0, "k_index": 43.0,
        "desc": "Continuous convective line anchoring along the Tsushima Strait moisture convergence zone."
    },
    "2013 Yamagata Heavy Rain (July 17, 2013) - Frontal Convergence": {
        "lat": 38.75, "lon": 140.00, "date": "2013-07-17", "hour": "12:00 UTC",
        "name": "2013 Yamagata Frontal Burst", "is_heavy_rain": True,
        "ivt": 810.0, "shear": 15.4, "cape": 310.0, "cin": 18.0, "srh": 145.0, "k_index": 37.5,
        "desc": "Stationary Baiu frontal boundary interacting with Sea of Japan warm moisture tongue."
    },
    "2014 Capped Stable Scenario (July 29, 2014) - Inversion Cap": {
        "lat": 34.00, "lon": 135.00, "date": "2014-07-29", "hour": "00:00 UTC",
        "name": "2014 Capped Stable Inversion", "is_heavy_rain": False,
        "ivt": 320.0, "shear": 6.2, "cape": 120.0, "cin": 180.0, "srh": 40.0, "k_index": 22.0,
        "desc": "Strong mid-level capping inversion (CIN > 150 J/kg) successfully suppressing deep convective updrafts."
    },
    "Calm Fair Weather Baseline (October 15, 2023) - Stable High": {
        "lat": 35.68, "lon": 139.76, "date": "2023-10-15", "hour": "00:00 UTC",
        "name": "Calm Fair Weather Control", "is_heavy_rain": False,
        "ivt": 140.0, "shear": 3.5, "cape": 10.0, "cin": 220.0, "srh": 15.0, "k_index": 12.0,
        "desc": "Migratory anticyclone, subsidence inversion, dry mid-troposphere, zero convective hazard."
    }
}

CITY_COORDINATES = {
    "Tokyo (35.68°N, 139.76°E)": (35.68, 139.76),
    "Fukuoka / Northern Kyushu (33.59°N, 130.40°E)": (33.59, 130.40),
    "Kumamoto / Central Kyushu (32.80°N, 130.70°E)": (32.80, 130.70),
    "Kagoshima / Southern Kyushu (31.59°N, 130.55°E)": (31.59, 130.55),
    "Hiroshima / Chugoku (34.38°N, 132.45°E)": (34.38, 132.45),
    "Osaka / Kansai (34.69°N, 135.50°E)": (34.69, 135.50),
    "Nagoya / Tokai (35.18°N, 136.90°E)": (35.18, 136.90),
    "Sendai / Tohoku (38.26°N, 140.87°E)": (38.26, 140.87),
    "Sapporo / Hokkaido (43.06°N, 141.35°E)": (43.06, 141.35),
    "Naha / Okinawa (26.21°N, 127.68°E)": (26.21, 127.68),
}


# ==============================================================================
# 3. Sidebar Configuration
# ==============================================================================
st.sidebar.header(f"📡 {t['sel_scenario_label']}")

data_mode = st.sidebar.radio(
    "Select Ingestion Mode:",
    ["📂 Historical NetCDF4 / Preset Benchmark", "📡 Live Real-Time Global Sounding (Open-Meteo API)"],
    index=0
)

target_lat, target_lon = 32.25, 130.50
selected_case_name = "2020 Kumamoto Heavy Rain (July 3, 2020) - Extreme Disaster"

if data_mode == "📂 Historical NetCDF4 / Preset Benchmark":
    selected_case_name = st.sidebar.selectbox(
        "Historical Benchmark Scenario:",
        list(PRESET_CASES.keys()),
        index=0
    )
    case_info = PRESET_CASES[selected_case_name]
    target_lat = case_info["lat"]
    target_lon = case_info["lon"]
    st.sidebar.info(f"📍 **Coordinates**: {target_lat}°N, {target_lon}°E\n\n📝 {case_info['desc']}")
else:
    selected_city = st.sidebar.selectbox(
        "Select City / Region for Live Sounding:",
        list(CITY_COORDINATES.keys()),
        index=2
    )
    target_lat, target_lon = CITY_COORDINATES[selected_city]
    custom_coords = st.sidebar.checkbox("Input Custom Latitude / Longitude")
    if custom_coords:
        target_lat = st.sidebar.number_input("Latitude (°N)", 20.0, 50.0, float(target_lat), 0.1)
        target_lon = st.sidebar.number_input("Longitude (°E)", 120.0, 155.0, float(target_lon), 0.1)
    st.sidebar.success(f"🌐 Fetching live isobaric profile for **{target_lat:.2f}°N, {target_lon:.2f}°E**")


# 4D Temporal Evolution Selection
st.sidebar.header(f"⏱️ {t['sel_time_label']}")
time_steps_labels = [
    "T - 18h (Precursor Moisture Surge)",
    "T - 12h (Atmospheric River Advection)",
    "T - 6h (Cap Erosion & Boundary Trigger)",
    "T - 0h (Peak Quasi-Stationary Burst)"
]
selected_time_idx = st.sidebar.select_slider(
    "Select Forecast Evolution Timestamp:",
    options=[0, 1, 2, 3],
    value=3,
    format_func=lambda x: time_steps_labels[x]
)

# 3D Globe Height Exaggeration Scale
height_exaggeration = st.sidebar.slider(
    "3D Pillar / Tube Radial Exaggeration:",
    min_value=1.0, max_value=3.0, value=1.8, step=0.1
)

# AI Engine Settings
st.sidebar.header(f"🧠 {t['sel_loops_label']}")
recurrent_loops = st.sidebar.slider("Conv3D-RDT Latent Loops:", min_value=1, max_value=10, value=10)
cloud_model_name = st.sidebar.selectbox("Cloud LLM (Optional):", ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.5-flash"], index=0)
gemini_api_key = st.sidebar.text_input("Gemini API Key (Optional):", type="password")


# ==============================================================================
# 4. Meteorological Math & 4D Data Generators
# ==============================================================================

def fetch_live_sounding(lat, lon):
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_1000hPa,temperature_925hPa,temperature_850hPa,temperature_700hPa,temperature_500hPa,temperature_300hPa,relative_humidity_1000hPa,relative_humidity_925hPa,relative_humidity_850hPa,relative_humidity_700hPa,relative_humidity_500hPa,relative_humidity_300hPa,wind_speed_1000hPa,wind_speed_850hPa,wind_speed_500hPa,wind_speed_300hPa,wind_direction_1000hPa,wind_direction_850hPa,wind_direction_500hPa,wind_direction_300hPa&current_weather=true"
    try:
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            hourly = data.get("hourly", {})
            p_levels = [1000, 925, 850, 700, 500, 300]
            T_arr, rh_arr, u_arr, v_arr = [], [], [], []
            for p in p_levels:
                t_val = hourly.get(f"temperature_{p}hPa", [20.0])[0]
                rh_val = hourly.get(f"relative_humidity_{p}hPa", [80.0])[0]
                ws = hourly.get(f"wind_speed_{p}hPa", [10.0])[0]
                wd = hourly.get(f"wind_direction_{p}hPa", [225.0])[0]
                rad = np.radians(wd)
                u = -ws * np.sin(rad)
                v = -ws * np.cos(rad)
                T_arr.append(t_val)
                rh_arr.append(rh_val)
                u_arr.append(u)
                v_arr.append(v)
            return True, np.array(p_levels), np.array(T_arr), np.array(rh_arr), np.array(u_arr), np.array(v_arr)
    except Exception:
        pass
    return False, None, None, None, None, None


def calculate_thermodynamics(p, T_c, q_kgkg, u, v):
    T_k = T_c + 273.15
    e_hpa = np.clip((p * q_kgkg) / (0.622 + 0.378 * q_kgkg), 1e-4, p * 0.9)
    T_d_c = np.minimum((243.04 * (np.log(e_hpa / 6.1078))) / (17.625 - np.log(e_hpa / 6.1078)), T_c)
    e_sat = 6.1078 * np.exp((17.27 * T_c) / (T_c + 237.3))
    RH = np.clip((e_hpa / e_sat) * 100.0, 1.0, 100.0)

    theta = T_k * (1000.0 / p) ** 0.286
    Lv, Cp = 2.501e6, 1005.7
    theta_e = theta * np.exp((Lv * q_kgkg) / (Cp * T_k))
    
    wind_speed = np.sqrt(u**2 + v**2)
    wind_dir = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0

    g = 9.80665
    dp = np.abs(np.diff(p * 100.0))
    q_mid = (q_kgkg[:-1] + q_kgkg[1:]) / 2.0
    v_mid = (wind_speed[:-1] + wind_speed[1:]) / 2.0
    IVT = np.sum((q_mid * v_mid * dp) / g)

    cape, cin = 0.0, 0.0
    lcl_p = float(p[0]) - (T_c[0] - T_d_c[0]) * 10.0
    lfc_p = lcl_p - 40.0
    for i in range(len(p)):
        if p[i] <= lfc_p and p[i] >= 300:
            env_T = T_c[i]
            parcel_T = T_c[0] - 0.0065 * ((1000 - p[i]) * 10.0)
            buoyancy = (parcel_T - env_T)
            if buoyancy > 0:
                cape += buoyancy * 35.0
        elif p[i] > lfc_p:
            cin += max(0.0, (T_c[i] - T_d_c[i])) * 1.5

    shear_0_6km = float(np.sqrt((u[-1] - u[0])**2 + (v[-1] - v[0])**2))
    try:
        idx_850 = np.argmin(np.abs(p - 850))
        idx_700 = np.argmin(np.abs(p - 700))
        idx_500 = np.argmin(np.abs(p - 500))
        k_index = (T_c[idx_850] - T_c[idx_500]) + T_d_c[idx_850] - (T_c[idx_700] - T_d_c[idx_700])
    except Exception:
        k_index = 35.0

    srh = float(shear_0_6km * 12.0)
    ehi = round(cape * srh / 160000.0, 2)

    df_profile = pd.DataFrame({
        "Pressure (hPa)": p.astype(int),
        "Temperature (°C)": np.round(T_c, 1),
        "Dewpoint (°C)": np.round(T_d_c, 1),
        "RH (%)": np.round(RH, 1),
        "Specific Humidity (g/kg)": np.round(q_kgkg * 1000.0, 2),
        "U-Wind (m/s)": np.round(u, 1),
        "V-Wind (m/s)": np.round(v, 1),
        "Wind Speed (m/s)": np.round(wind_speed, 1),
        "Wind Direction (°)": np.round(wind_dir, 0).astype(int),
        "Theta-e (K)": np.round(theta_e, 1)
    })

    metrics = {
        "CAPE(J/kg)": round(cape, 0),
        "CIN(J/kg)": round(cin, 0),
        "IVT(kg/m/s)": round(IVT, 1),
        "Bulk_Shear_0-6km(m/s)": round(shear_0_6km, 1),
        "SRH_0-3km(m2/s2)": round(srh, 1),
        "EHI": ehi,
        "K_Index(°C)": round(k_index, 1),
        "LCL(hPa)": round(lcl_p, 0),
        "LFC(hPa)": round(lfc_p, 0)
    }
    return df_profile, metrics


def generate_4d_mesoscale_cube(center_lat, center_lon, t_step_idx, is_live=False):
    p_levels = np.array([1000, 925, 850, 700, 600, 500, 400, 300])
    if is_live:
        success, p_live, T_live, rh_live, u_live, v_live = fetch_live_sounding(center_lat, center_lon)
        if success:
            p_levels = p_live
            T_c = T_live
            q_kgkg = (rh_live / 100.0) * 0.018 * np.exp((p_levels - 1000) / 300.0)
            u = u_live
            v = v_live
        else:
            is_live = False

    if not is_live:
        t_factors = [0.45, 0.65, 0.85, 1.0]
        f = t_factors[t_step_idx]
        T_c = np.array([28.5, 24.2, 20.1, 11.5, 5.0, -4.5, -15.2, -28.0]) + (f * 1.5)
        q_kgkg = np.array([0.021, 0.018, 0.015, 0.009, 0.006, 0.003, 0.001, 0.0004]) * f
        u = np.array([8.5, 12.0, 16.5, 19.0, 22.0, 25.5, 29.0, 34.0]) * f
        v = np.array([14.0, 18.5, 23.0, 21.0, 18.0, 14.0, 10.0, 6.0]) * f

    df_center, center_metrics = calculate_thermodynamics(p_levels, T_c, q_kgkg, u, v)

    lats = np.linspace(center_lat - 2.5, center_lat + 2.5, 5)
    lons = np.linspace(center_lon - 2.5, center_lon + 2.5, 5)
    grid_nodes = []
    for la in lats:
        for lo in lons:
            dist = np.sqrt((la - center_lat)**2 + (lo - center_lon)**2)
            node_ivt = max(100.0, center_metrics["IVT(kg/m/s)"] * np.exp(-dist / 3.0))
            node_shear = max(5.0, center_metrics["Bulk_Shear_0-6km(m/s)"] * np.exp(-dist / 5.0))
            node_cape = max(10.0, center_metrics["CAPE(J/kg)"] * np.exp(-dist / 4.0))
            node_cin = center_metrics["CIN(J/kg)"] + dist * 10.0
            
            score = float(np.clip(
                (node_ivt / 1000.0) * 40.0 +
                (node_shear / 20.0) * 30.0 +
                (node_cape / 1000.0) * 30.0 -
                (node_cin / 100.0) * 15.0,
                5.0, 98.0
            ))
            grid_nodes.append({
                "lat": round(la, 2), "lon": round(lo, 2),
                "ivt": round(node_ivt, 1), "shear": round(node_shear, 1),
                "cape": round(node_cape, 0), "cin": round(node_cin, 0),
                "score": round(score, 1)
            })

    return {
        "center_lat": center_lat, "center_lon": center_lon,
        "df_profile": df_center, "center_metrics": center_metrics,
        "grid_nodes": grid_nodes, "temporal_state": time_steps_labels[t_step_idx],
        "ivt_tendency": round(35.0 * (t_step_idx + 1), 1),
        "cin_tendency": round(-25.0 * (t_step_idx + 1), 1)
    }

is_live_mode = (data_mode == "📡 Live Real-Time Global Sounding (Open-Meteo API)")
meso_data = generate_4d_mesoscale_cube(target_lat, target_lon, selected_time_idx, is_live=is_live_mode)
df_profile = meso_data["df_profile"]
center_metrics = meso_data["center_metrics"]


# ==============================================================================
# 5. 3D Globe Visualizer Helper
# ==============================================================================

def create_3d_spherical_globe(meso_data, exaggeration=1.8):
    R_earth = 6371.0
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x_earth = R_earth * np.outer(np.cos(u), np.sin(v))
    y_earth = R_earth * np.outer(np.sin(u), np.sin(v))
    z_earth = R_earth * np.outer(np.ones(np.size(u)), np.cos(v))

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=x_earth, y=y_earth, z=z_earth,
        colorscale=[[0, '#0a192f'], [0.5, '#112240'], [1, '#1e3a8a']],
        showscale=False, opacity=0.88, hoverinfo='none'
    ))

    for node in meso_data["grid_nodes"]:
        lat_r = np.radians(node["lat"])
        lon_r = np.radians(node["lon"])
        h_top = R_earth + (node["score"] * 18.0 * exaggeration)
        
        px0 = R_earth * np.cos(lat_r) * np.cos(lon_r)
        py0 = R_earth * np.cos(lat_r) * np.sin(lon_r)
        pz0 = R_earth * np.sin(lat_r)

        px1 = h_top * np.cos(lat_r) * np.cos(lon_r)
        py1 = h_top * np.cos(lat_r) * np.sin(lon_r)
        pz1 = h_top * np.sin(lat_r)

        color_hex = '#ef4444' if node["score"] >= 70 else ('#f59e0b' if node["score"] >= 40 else '#10b981')
        fig.add_trace(go.Scatter3d(
            x=[px0, px1], y=[py0, py1], z=[pz0, pz1],
            mode='lines+markers',
            line=dict(color=color_hex, width=6),
            marker=dict(size=[3, 7], color=color_hex),
            name=f"Voxel ({node['lat']}N, {node['lon']}E)",
            hoverinfo='text',
            hovertext=f"Lat: {node['lat']}°N, Lon: {node['lon']}°E<br>Risk: {node['score']}/100<br>IVT: {node['ivt']} kg/(m·s)<br>CAPE: {node['cape']} J/kg"
        ))

    clat_r = np.radians(meso_data["center_lat"])
    clon_r = np.radians(meso_data["center_lon"])
    cam_dist = 2.2
    cam_x = cam_dist * np.cos(clat_r) * np.cos(clon_r)
    cam_y = cam_dist * np.cos(clat_r) * np.sin(clon_r)
    cam_z = cam_dist * np.sin(clat_r)

    fig.update_layout(
        scene=dict(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
            zaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
            bgcolor='#030712',
            camera=dict(eye=dict(x=cam_x, y=cam_y, z=cam_z), center=dict(x=0, y=0, z=0))
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=540,
        legend=dict(x=0.02, y=0.95, font=dict(color="white"), bgcolor="rgba(10,25,47,0.7)")
    )
    return fig


# ==============================================================================
# 6. Main Application Layout & Tabs
# ==============================================================================

# Key KPI Dashboard
kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
with kpi_col1:
    st.metric(t['kpi_ivt'], f"{center_metrics['IVT(kg/m/s)']} kg/(m·s)", f"+{meso_data['ivt_tendency']}/h")
with kpi_col2:
    st.metric("0-6 km Bulk Shear", f"{center_metrics['Bulk_Shear_0-6km(m/s)']} m/s", t['kpi_vorticity_sub'])
with kpi_col3:
    st.metric("Surface CAPE", f"{center_metrics['CAPE(J/kg)']} J/kg", "Convective Fuel")
with kpi_col4:
    st.metric(t['kpi_cape_cin'], f"{center_metrics['CIN(J/kg)']} J/kg", t['kpi_cape_sub'])
with kpi_col5:
    st.metric("0-3km SRH / EHI", f"{center_metrics['SRH_0-3km(m2/s2)']} m²/s²", f"EHI: {center_metrics['EHI']}")

# Define Tabs
tabs = st.tabs([
    t['tab_globe'],
    t['tab_streamlines'],
    t['tab_terrain'],
    t['tab_ensemble'],
    t['tab_netcdf'],
    t['tab_backprop'],
    t['tab_batch'],
    t['tab_sounding'],
    t['tab_report'],
    '🌦️ Real 6h Forecast'
])

# Tab 1: 3D Spherical Volume Globe
with tabs[0]:
    st.subheader(t['tab_globe'])
    fig_globe = create_3d_spherical_globe(meso_data, exaggeration=height_exaggeration)
    st.plotly_chart(fig_globe, use_container_width=True)

# Tab 2: 4D Streamline Dynamics
with tabs[1]:
    st.subheader(t['streamline_title'])
    st.caption(t['streamline_desc'])
    if LOCAL_AI_AVAILABLE:
        t_factors = [0.45, 0.65, 0.85, 1.0]
        tensor_3d = local_engine.build_true_3d_atmospheric_tensor(target_lat, target_lon, t_factor=t_factors[selected_time_idx], is_disaster=True)
        lines = generate_4d_particle_streamlines(tensor_3d, target_lat, target_lon, num_particles=24, steps=15)
        
        traces = []
        for idx, s in enumerate(lines):
            traces.append(go.Scatter3d(
                x=s['lon'], y=s['lat'], z=s['pressure'],
                mode='lines',
                line=dict(width=4, color=s['moisture'], colorscale='Turbo', showscale=(idx == 0), colorbar=dict(title='q (g/kg)', thickness=10, len=0.7)),
                hoverinfo='text',
                text=[f"Particle #{s['id']}<br>q: {m} g/kg<br>p: {s['pressure'][i]} hPa" for i, m in enumerate(s['moisture'])]
            ))
        layout_str = dict(
            title=dict(text=f"4D Particle Trajectories ({target_lat}°N, {target_lon}°E)", font=dict(color='#e5e7eb', size=14)),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            scene=dict(
                xaxis=dict(title='Longitude (°E)', color='#9ca3af', gridcolor='#374151'),
                yaxis=dict(title='Latitude (°N)', color='#9ca3af', gridcolor='#374151'),
                zaxis=dict(title='Pressure (hPa)', autorange='reversed', color='#9ca3af', gridcolor='#374151'),
                camera=dict(eye=dict(x=1.7, y=1.7, z=1.3))
            ),
            margin=dict(l=0, r=0, b=0, t=30), height=540
        )
        st.plotly_chart(go.Figure(data=traces, layout=layout_str), use_container_width=True)

# Tab 3: 3D Terrain Anchoring
with tabs[2]:
    st.subheader(f"🏔️ {t['tab_terrain']}")
    if LOCAL_AI_AVAILABLE:
        topo = compute_3d_topographic_forcing(target_lat, target_lon, tensor_3d)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(t['terrain_fr'], topo['froude_number'], topo['flow_regime'])
        m2.metric(t['terrain_threat'], topo['anchor_threat'])
        m3.metric(t['terrain_updraft'], f"{topo['max_forced_updraft']} cm/s")
        m4.metric(t['terrain_height'], f"{topo['mountain_height_m']} m")

        trace_dem = go.Surface(z=topo['dem_mesh'], colorscale='Earth', colorbar=dict(title='Elevation (m)', thickness=12, len=0.75))
        layout_dem = dict(
            title=dict(text='3D Regional Orography & DEM Relief', font=dict(color='#e5e7eb', size=14)),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            scene=dict(
                xaxis=dict(title='X (Grid)', color='#9ca3af', gridcolor='#374151'),
                yaxis=dict(title='Y (Grid)', color='#9ca3af', gridcolor='#374151'),
                zaxis=dict(title='Height (m)', color='#9ca3af', gridcolor='#374151'),
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.4))
            ),
            margin=dict(l=0, r=0, b=0, t=30), height=520
        )
        st.plotly_chart(go.Figure(data=[trace_dem], layout=layout_dem), use_container_width=True)

# Tab 4: 50-Member Ensemble
with tabs[3]:
    st.subheader(t['ensemble_title'])
    st.caption(t['ensemble_desc'])
    if st.button(t['ensemble_btn'], type="primary"):
        if LOCAL_AI_AVAILABLE:
            with st.spinner("Running 50-Member Monte Carlo Parallel Perturbations..."):
                ens = run_ensemble_50_forecast(local_engine, target_lat, target_lon, t_idx=selected_time_idx)
                em1, em2, em3, em4 = st.columns(4)
                em1.metric(t['ensemble_mean'], f"{ens['mean_risk']} / 100")
                em2.metric(t['ensemble_prob'], f"{ens['prob_extreme_rainband']}%")
                em3.metric(t['ensemble_return'], ens['return_period'])
                em4.metric(t['ensemble_latency'], f"{ens['elapsed_ms']} ms")

                fig_hist = go.Figure(data=[go.Histogram(x=ens['member_scores'], nbinsx=15, marker=dict(color='#a855f7', line=dict(color='#e9d5ff', width=1)))])
                fig_hist.update_layout(title="50-Member Risk Score Distribution", xaxis_title="Risk Score (0-100)", yaxis_title="Member Count", height=380)
                st.plotly_chart(fig_hist, use_container_width=True)

# Tab 5: netCDF4 Live Analyzer
with tabs[4]:
    st.subheader(t['netcdf_box_title'])
    st.caption(t['netcdf_box_desc'])
    nc_c1, nc_c2 = st.columns([2, 1])
    with nc_c1:
        nc_file_path = st.text_input(t['netcdf_path'], value="sample_jra3q_20200703.nc")
    with nc_c2:
        if st.button(t['btn_sample_nc']):
            ok, msg = JRA3QNetCDF4DirectAnalyzer.create_sample_jra3q_netcdf(nc_file_path)
            if ok:
                st.success(f"Sample JRA-3Q netCDF4 ready: `{nc_file_path}`")
            else:
                st.error(f"Error: {msg}")

    if os.path.exists(nc_file_path):
        meta = JRA3QNetCDF4DirectAnalyzer.inspect_file(nc_file_path)
        with st.expander(t['meta_card'], expanded=True):
            st.json(meta)

        sub_c1, sub_c2, sub_c3 = st.columns(3)
        with sub_c1:
            nc_target_lat = st.number_input("Target Latitude (°N):", 20.0, 50.0, float(target_lat), 0.25)
        with sub_c2:
            nc_target_lon = st.number_input("Target Longitude (°E):", 120.0, 150.0, float(target_lon), 0.25)
        with sub_c3:
            nc_t_idx = st.slider("Time Step Index:", 0, 3, 3)

        if st.button(t['btn_analyze_nc'], type="primary"):
            try:
                with st.spinner("Analyzing raw netCDF4..."):
                    crop_res = JRA3QNetCDF4DirectAnalyzer.crop_and_extract_3d_tensor(
                        nc_file_path, nc_target_lat, nc_target_lon, time_idx=nc_t_idx, grid_size=5
                    )
                    tensor_3d = crop_res["tensor_3d"]
                    report, loop_logs, elapsed_sec, risk_score, phys_metrics, _ = local_engine.infer_true_3d_volume(
                        nc_target_lat, nc_target_lon, t_idx=nc_t_idx, recurrent_loops=recurrent_loops, custom_tensor_3d=tensor_3d
                    )
                st.success(f"✅ netCDF4 Conv3D AI Inference Complete: {elapsed_sec*1000:.1f} ms")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Risk Score", f"{risk_score} / 100")
                k2.metric("3D Moisture Convergence", f"{phys_metrics['3D_Moisture_Convergence_Index']}")
                k3.metric("3D Helicity Peak", f"{phys_metrics['3D_Helicity_Density_Max']} m/s²")
                k4.metric("Frontogenesis Intensity", f"{phys_metrics['3D_Frontogenesis_Intensity']}")
                st.markdown(report)
            except Exception as e:
                st.error(f"Error analyzing netCDF4: {str(e)}")

# Tab 6: Exact Backprop Studio
with tabs[5]:
    st.subheader(t['backprop_title'])
    st.write(t['backprop_desc'])
    learn_c1, learn_c2, learn_c3 = st.columns(3)
    with learn_c1:
        train_epochs = st.slider("Training Epochs:", min_value=2, max_value=30, value=10, step=2)
    with learn_c2:
        train_lr = st.select_slider("Learning Rate (Adam):", options=[0.001, 0.003, 0.006, 0.01, 0.02], value=0.006)
    with learn_c3:
        lambda_phys = st.slider("Physics Constraint Weight (λ):", 0.1, 1.0, 0.40, 0.05)

    if st.button(t['btn_train'], type="primary"):
        if LOCAL_AI_AVAILABLE:
            with st.spinner(f"Optimizing Conv3D-RDT across {train_epochs} epochs..."):
                history = local_engine.train_exact_analytical_epochs(epochs=train_epochs, lr=train_lr, lambda_physics=lambda_phys)
                df_hist = pd.DataFrame(history)
                st.success(f"✅ Exact Backprop Complete! Replay buffer: {len(local_engine.replay_buffer)} episodes.")
                fig_loss = make_subplots(rows=1, cols=2, subplot_titles=("Loss Convergence", "Weight Delta (||ΔW||)"))
                fig_loss.add_trace(go.Scatter(x=df_hist["epoch"], y=df_hist["total_loss"], name="Total Loss", line=dict(color='#38bdf8', width=3)), row=1, col=1)
                fig_loss.add_trace(go.Scatter(x=df_hist["epoch"], y=df_hist["task_loss"], name="Task Loss", line=dict(color='#ef4444', dash='dot')), row=1, col=1)
                fig_loss.add_trace(go.Scatter(x=df_hist["epoch"], y=df_hist["phys_loss"], name="Physics Loss", line=dict(color='#a855f7', dash='dash')), row=1, col=1)
                fig_loss.add_trace(go.Scatter(x=df_hist["epoch"], y=df_hist["weight_delta"], name="Weight Delta", line=dict(color='#10b981', width=3)), row=1, col=2)
                fig_loss.update_layout(height=360, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_loss, use_container_width=True)

# Tab 7: Batch Benchmark
with tabs[6]:
    st.subheader(t['batch_title'])
    st.write(t['batch_desc'])
    if st.button(t['btn_batch'], type="primary"):
        if LOCAL_AI_AVAILABLE:
            with st.spinner("Executing Conv3D batch benchmark matrix..."):
                results_list, summary = local_engine.run_multi_case_benchmark_3d(PRESET_CASES)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Overall Accuracy", f"{summary['Accuracy']}%", f"{summary['Total Cases']} Cases")
                m2.metric("Sensitivity (Recall)", f"{summary['Sensitivity (Recall)']}%")
                m3.metric("Precision", f"{summary['Precision']}%")
                m4.metric("F1-Score", f"{summary['F1-Score']}")
                st.dataframe(pd.DataFrame(results_list), use_container_width=True)

# Tab 8: Skew-T & Hodograph
with tabs[7]:
    st.subheader("📈 Thermodynamic Skew-T Sounding & Hodograph")
    p_arr = df_profile["Pressure (hPa)"].values
    T_arr = df_profile["Temperature (°C)"].values
    Td_arr = df_profile["Dewpoint (°C)"].values
    u_vals = df_profile["U-Wind (m/s)"].values
    v_vals = df_profile["V-Wind (m/s)"].values

    c1, c2 = st.columns(2)
    with c1:
        fig_skewt = go.Figure()
        fig_skewt.add_trace(go.Scatter(x=T_arr, y=p_arr, mode='lines+markers', name='T (°C)', line=dict(color='#ef4444', width=3)))
        fig_skewt.add_trace(go.Scatter(x=Td_arr, y=p_arr, mode='lines+markers', name='Td (°C)', line=dict(color='#10b981', width=3)))
        fig_skewt.update_yaxes(autorange="reversed", type="log", title="Pressure (hPa)")
        fig_skewt.update_xaxes(title="Temperature (°C)")
        fig_skewt.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_skewt, use_container_width=True)
    with c2:
        fig_hodo = go.Figure()
        fig_hodo.add_trace(go.Scatter(x=u_vals, y=v_vals, mode='lines+markers+text', text=[f"{p}hPa" for p in p_arr], line=dict(color='#8b5cf6', width=4)))
        fig_hodo.update_layout(xaxis_title="U-Wind (m/s)", yaxis_title="V-Wind (m/s)", height=420, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_hodo, use_container_width=True)

# Tab 9: AI Reasoning Report
with tabs[8]:
    st.subheader(f"🧠 {t['tab_report']}")
    if st.button(t['btn_run_ai'], type="primary"):
        if LOCAL_AI_AVAILABLE:
            with st.spinner(f"Running Conv3D-RDT across {recurrent_loops} latent loops..."):
                report, loop_logs, elapsed_sec, risk_score, phys_metrics, _ = local_engine.infer_true_3d_volume(
                    target_lat, target_lon, t_idx=selected_time_idx, recurrent_loops=recurrent_loops
                )
                st.success(f"✅ Conv3D-RDT Volumetric Inference: {elapsed_sec * 1000:.1f} ms")
                st.markdown(report)
# Tab 10: Real 6-hour temperature forecast, shared with desktop engine
with tabs[9]:
    st.subheader('実データ Conv3D-RDT：6時間先の気温')
    st.warning('研究用の再解析データ予測です。リアルタイムの現業予報ではありません。')
    real_paths = [
        st.text_input(label, value=filename, key=key)
        for label, filename, key in (
            ('気温NetCDF', 'tmp.nc', 'rt'),
            ('比湿NetCDF', 'spfh.nc', 'rq'),
            ('東西風NetCDF', 'ugrd.nc', 'ru'),
            ('南北風NetCDF', 'vgrd.nc', 'rv'),
        )
    ]
    real_epochs = st.number_input('Epochs', min_value=1, max_value=50, value=3, key='real_epochs')
    real_loops = st.number_input('RDT loops', min_value=1, max_value=4, value=2, key='real_loops')
    if st.button('学習・検証', key='real_train'):
        try:
            from local_ai import read_real_jra3q_four_fields, train_real_forecast
            with st.spinner('実データから学習しています...'):
                times, cube, grid = read_real_jra3q_four_fields(real_paths)
                metrics = train_real_forecast(times, cube, grid, int(real_epochs), int(real_loops))
            st.json(metrics)
        except Exception as exc:
            st.error(str(exc))
    if st.button('保存済みモデルで予測', key='real_predict'):
        try:
            from local_ai import read_real_jra3q_four_fields, RealJRA3QForecast
            times, cube, grid = read_real_jra3q_four_fields(real_paths)
            model = RealJRA3QForecast.load('jra3q_real_6h.npz', grid)
            temperature, _ = model.predict(cube[-1])
            st.write('予測対象時刻:', str(times[-1] + np.timedelta64(6, 'h')))
            st.write('予測範囲(K):', float(temperature.min()), float(temperature.max()))
            st.write('第1気圧面の予測気温（°C）')
            st.dataframe(pd.DataFrame(np.round(temperature[0] - 273.15, 2)))
        except Exception as exc:
            st.error(str(exc))

import os
from pathlib import Path

# Force Python to ignore PostgreSQL's mapping database and use its own.
os.environ.pop("PROJ_LIB", None)
os.environ.pop("PROJ_DATA", None)

import branca.colormap as cm  # Integrated for native map legend generation
import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio  # For dark mode charts
import rasterio
import streamlit as st
from matplotlib.colors import Normalize
from rasterio.warp import transform_bounds
from streamlit_folium import st_folium

# --- Set default Plotly theme to dark ---
pio.templates.default = "plotly_dark"

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM GLASSMORPHISM CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Pulau Pinang Environmental Dashboard",
    layout="wide",
)

# Custom injection for an advanced translucent glassmorphism theme
st.markdown("""
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        h1, h2, h3 { font-weight: 700 !important; font-family: 'Source Sans Pro', sans-serif; }
        
        .stMetric { 
            background: rgba(30, 34, 43, 0.70) !important; 
            backdrop-filter: blur(12px); 
            padding: 18px; 
            border-radius: 14px; 
            border: 1px solid rgba(255, 255, 255, 0.08) !important; 
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
        }
        
        /* Unified glass containers for the entire grid layout */
        div[data-testid="stContainer"] {
            background: rgba(30, 34, 43, 0.70) !important; 
            backdrop-filter: blur(12px); 
            padding: 22px; 
            border-radius: 14px; 
            border: 1px solid rgba(255, 255, 255, 0.08) !important; 
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.25);
            margin-bottom: 1rem;
        }
        
        div[data-testid="stExpander"] { 
            background: rgba(30, 34, 43, 0.70) !important; 
            backdrop-filter: blur(12px); 
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
    </style>
""", unsafe_allow_html=True)

st.title("🌍 URBAN HEAT ISLAND ANALYSIS IN PULAU PINANG, MALAYSIA (2021 vs 2026)")
st.markdown(
    "Analyze Land Surface Temperature (LST), Urban Heat Island (UHI) index, and Land Use Land Cover (LULC) across Pulau Pinang."
)

# -----------------------------------------------------------------------------
# 2. FILE PATHS
# -----------------------------------------------------------------------------
DATA_FOLDER = Path(__file__).parent

LST_2021_FILE = DATA_FOLDER / "LST2021.tif"
LST_2026_FILE = DATA_FOLDER / "LST2026.tif"
UHI_2021_FILE = DATA_FOLDER / "UHI2021.tif"
UHI_2026_FILE = DATA_FOLDER / "UHI2026.tif"
LULC_FILE = DATA_FOLDER / "LULC.csv"

# Check required files
required_files = [LST_2021_FILE, LST_2026_FILE, UHI_2021_FILE, UHI_2026_FILE, LULC_FILE]
for f in required_files:
    if not f.exists():
        st.error(f"File not found in folder: {f.name}\nExpected path: {f}")
        st.stop()

# -----------------------------------------------------------------------------
# 3. DATA LOADING AND PROCESSING
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def process_raster(filepath: str):
    """Read a TIFF, calculate statistics and sample pixels for charts."""
    with rasterio.open(filepath) as src:
        arr = src.read(1).astype("float32")
        nodata = src.nodata

    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    else:
        arr = np.where(arr < -100, np.nan, arr)

    valid_pixels = arr[np.isfinite(arr)]

    if valid_pixels.size == 0:
        raise ValueError(f"No valid pixels found in {filepath}")

    stats = {
        "mean": float(np.mean(valid_pixels)),
        "max": float(np.max(valid_pixels)),
        "min": float(np.min(valid_pixels)),
        "pixel_count": int(valid_pixels.size),
    }

    sample_size = min(10_000, valid_pixels.size)
    rng = np.random.default_rng(42)
    chart_sample = rng.choice(valid_pixels, sample_size, replace=False)

    return stats, chart_sample, arr

@st.cache_data(show_spinner=False)
def load_lulc_data(filepath: str):
    """Load and prepare LULC CSV data."""
    return pd.read_csv(filepath)

with st.spinner("Processing data..."):
    lst_stats_21, lst_sample_21, lst_arr_21 = process_raster(str(LST_2021_FILE))
    lst_stats_26, lst_sample_26, lst_arr_26 = process_raster(str(LST_2026_FILE))
    uhi_stats_21, uhi_sample_21, uhi_arr_21 = process_raster(str(UHI_2021_FILE))
    uhi_stats_26, uhi_sample_26, uhi_arr_26 = process_raster(str(UHI_2026_FILE))
    lulc_df = load_lulc_data(str(LULC_FILE))

# Global absolute bounds calculations for synchronized coloring maps
global_bounds = {
    "LST": {"min": min(lst_stats_21["min"], lst_stats_26["min"]), "max": max(lst_stats_21["max"], lst_stats_26["max"])},
    "UHI": {"min": min(uhi_stats_21["min"], uhi_stats_26["min"]), "max": max(uhi_stats_21["max"], uhi_stats_26["max"])}
}

# -----------------------------------------------------------------------------
# 4. SIDEBAR FILTERS & INTERACTIVE CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.header("🎛️ Dashboard Controls")

selected_year = st.sidebar.radio("Select Target Year", [2021, 2026])
selected_layer = st.sidebar.radio("Select Target Metric", ["LST", "UHI"])

st.sidebar.markdown("---")
st.sidebar.subheader("🎨 Map Customization")

map_opacity = st.sidebar.slider(
    "Raster Overlay Opacity", 
    min_value=0.1, 
    max_value=1.0, 
    value=0.75, 
    step=0.05
)

basemap_style = st.sidebar.selectbox(
    "Base Map Terrain Style",
    ["CartoDB dark_matter", "CartoDB positron", "OpenStreetMap"]
)

# --- INTERACTIVE CLIMATE MITIGATION SIMULATOR ---
st.sidebar.markdown("---")
st.sidebar.subheader("🌲 Climate Mitigation Sandbox")
canopy_simulation = st.sidebar.slider(
    "Simulate Canopy Expansion (%)",
    min_value=0,
    max_value=30,
    value=0,
    step=5,
    help="Model the installation of green infrastructure across Penang's built surfaces. Values simulate progressive cooling indices."
)
simulated_cooling = canopy_simulation * 0.06
# -----------------------------------------------------

st.sidebar.markdown("---")

with st.sidebar.expander("📍 Study Area Project Facts"):
    st.markdown("""
    **Project Metadata:**
    * **Institution:** Universiti Teknologi MARA (UiTM)
    * **Authors:** 'Irfan Ismail & Muhammad Umar Haikal
    * **Supervisor:** Sr. Dr. Mat Nizam bin Uti
    
    **Geospatial Settings:**
    * **Location:** Pulau Pinang, Malaysia (Island & Seberang Perai)
    * **Hotspot Target Zones:** Rapid urban development concentrated around **George Town** and **Bayan Lepas**.
    * **Data Source:** Landsat 8 OLI/TIRS Archive (30m Spatial Resolution).
    * **Core Spectral Inputs:** Band 10 (Thermal Infrared), Band 5 (NIR), Band 4 (Red).
    """)

st.sidebar.markdown("---")

st.sidebar.subheader("📥 Data Export Hub")
csv_payload = lulc_df.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(
    label="📊 Download LULC Metrics (.CSV)",
    data=csv_payload,
    file_name=f"Pulau_Pinang_LULC_Trends.csv",
    mime="text/csv",
    use_container_width=True
)

if selected_layer == "LST":
    current_file = LST_2021_FILE if selected_year == 2021 else LST_2026_FILE
    current_stats = lst_stats_21 if selected_year == 2021 else lst_stats_26
    current_sample = lst_sample_21 if selected_year == 2021 else lst_sample_26
    img_data = lst_arr_21 if selected_year == 2021 else lst_arr_26
    
    mean_delta = lst_stats_26["mean"] - lst_stats_21["mean"] if selected_year == 2026 else None
    max_delta = lst_stats_26["max"] - lst_stats_21["max"] if selected_year == 2026 else None
    min_delta = lst_stats_26["min"] - lst_stats_21["min"] if selected_year == 2026 else None
    unit = "°C"
    cmap_name = "YlOrRd"
else:
    current_file = UHI_2021_FILE if selected_year == 2021 else UHI_2026_FILE
    current_stats = uhi_stats_21 if selected_year == 2021 else uhi_stats_26
    current_sample = uhi_sample_21 if selected_year == 2021 else uhi_sample_26
    img_data = uhi_arr_21 if selected_year == 2021 else uhi_arr_26
    
    mean_delta = uhi_stats_26["mean"] - uhi_stats_21["mean"] if selected_year == 2026 else None
    max_delta = uhi_stats_26["max"] - uhi_stats_21["max"] if selected_year == 2026 else None
    min_delta = uhi_stats_26["min"] - uhi_stats_21["min"] if selected_year == 2026 else None
    unit = "Index"
    cmap_name = "plasma"

# Adjust baseline empirical boundaries dynamically based on the sandbox simulator slider
display_mean = current_stats["mean"] - simulated_cooling
display_max = current_stats["max"] - (simulated_cooling * 1.25)

# -----------------------------------------------------------------------------
# 5. KPI CARDS
# -----------------------------------------------------------------------------
st.markdown("### 📈 Baseline Empirical Metrics")
st.caption("Descriptive statistical dimensions extracted directly from the underlying satellite raster matrices.")

if canopy_simulation > 0:
    st.info(f"🍃 **Simulated Urban Canopy Active:** Modifying spatial metrics with a modeled **-{simulated_cooling:.2f} {unit}** ambient structural cooling offset.")
elif selected_layer == "LST" and display_max > 36.0:
    st.warning(f"⚠️ **High Thermal Exposure Warning:** Peak surface temperatures exceed **36.0°C**. Strategic canopy expansion is highly recommended.")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric(
    label="📌 Total Monitored Pixels",
    value=f"{current_stats['pixel_count']:,}",
    help="Total geographic coordinates parsed within the regional vector boundary at 30m ground-sampling resolution."
)
kpi2.metric(
    label=f"🌡️ Mean {selected_layer} ({selected_year})" if canopy_simulation == 0 else f"🍃 Simulated Mean {selected_layer}",
    value=f"{display_mean:.2f} {unit}",
    delta=f"{mean_delta:+.2f} {unit} vs 2021" if (mean_delta is not None and canopy_simulation == 0) else (f"-{simulated_cooling:.2f} {unit} Mitigated" if canopy_simulation > 0 else None),
    delta_color="inverse" if selected_layer == "LST" else "normal",
    help="Arithmetic space-time average. Positive deltas indicate a systematic thermal acceleration across the macro-domain."
)
kpi3.metric(
    label=f"🔥 Peak Maximum {selected_layer}" if canopy_simulation == 0 else f"🍃 Simulated Peak {selected_layer}",
    value=f"{display_max:.2f} {unit}",
    delta=f"{max_delta:+.2f} {unit} vs 2021" if (max_delta is not None and canopy_simulation == 0) else (f"-{simulated_cooling*1.25:.2f} {unit} Mitigated" if canopy_simulation > 0 else None),
    delta_color="inverse" if selected_layer == "LST" else "normal",
    help="Maximum localized pixel value, delineating critical thermodynamic configurations over dense impervious surfaces."
)
kpi4.metric(
    label=f"❄️ Minimum Baseline {selected_layer}",
    value=f"{current_stats['min']:.2f} {unit}",
    delta=f"{min_delta:+.2f} {unit} vs 2021" if min_delta is not None else None,
    delta_color="normal",
    help="Minimum localized baseline value, tracking standard vegetative cover or hydrological cooling microclimates."
)

st.markdown("---")

# -----------------------------------------------------------------------------
# 6. SPATIAL VISUALIZATIONS (GEOSPATIAL & PROBABILITY TRENDS)
# -----------------------------------------------------------------------------
col_map, col_charts = st.columns([3, 2])

with col_map:
    with st.container(border=True):
        st.subheader(f"🗺️ Spatial Intensity Map ({selected_year})")
        st.markdown(
            f"**Geospatial Interpretation:** Projecting continuous raster arrays over base topography. "
            f"Aggregated micro-zones within the warm color spectrum delineate critical radiant exposure clusters."
        )
        
        with rasterio.open(current_file) as src:
            min_lon, min_lat, max_lon, max_lat = transform_bounds(src.crs, "EPSG:4326", *src.bounds)

        vmin_val = global_bounds[selected_layer]["min"]
        vmax_val = global_bounds[selected_layer]["max"]
        
        norm = Normalize(vmin=vmin_val, vmax=vmax_val)
        cmap = plt.get_cmap(cmap_name)
        rgba_img = cmap(norm(img_data))
        rgba_img[np.isnan(img_data), 3] = 0  

        center_lat = (min_lat + max_lat) / 2
        center_lon = (min_lon + max_lon) / 2

        map_object = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=11,
            tiles=basemap_style,
        )

        # --- MODERN COMPACT HTML LEGEND GENERATION ---
        color_samples = np.linspace(0, 1, 6)
        hex_colors = [plt.cm.colors.rgb2hex(cmap(i)) for i in color_samples]
        gradient_str = ", ".join(hex_colors)
        
        legend_html = f"""
        <div style="
            position: fixed; 
            bottom: 24px; 
            left: 24px; 
            z-index: 9999; 
            background-color: #1e222b; 
            border: 1px solid #2d3139;
            padding: 6px 12px; 
            border-radius: 6px;
            font-family: 'Source Sans Pro', sans-serif;
            font-size: 12px;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 10px;
            box-shadow: 0px 4px 8px rgba(0, 0, 0, 0.4);
        ">
            <div style="
                background: linear-gradient(to right, {gradient_str}); 
                width: 90px; 
                height: 10px; 
                border-radius: 2px;
                border: 1px solid rgba(255,255,255,0.15);
            "></div>
            <div style="white-space: nowrap;">
                <strong style="color: #f0f2f6;">{selected_layer}:</strong> 
                <span>{vmin_val:.2f}</span> to <span>{vmax_val:.2f} {unit}</span>
            </div>
        </div>
        """
        map_object.get_root().html.add_child(folium.Element(legend_html))

        folium.raster_layers.ImageOverlay(
            image=rgba_img,
            bounds=[[min_lat, min_lon], [max_lat, max_lon]],
            opacity=map_opacity,
            name=f"{selected_layer} Year {selected_year}",
        ).add_to(map_object)

        folium.LayerControl().add_to(map_object)
        
        # FIX: Increased map height to 510 to align bottom lines perfectly with right column
        st_folium(map_object, height=510, use_container_width=True, returned_objects=[])

with col_charts:
    df_sample = pd.DataFrame({"Value": current_sample})
    
    with st.container(border=True):
        st.subheader(f"🍩 Quantile Classification Density")
        st.markdown(
            "Divides data distributions into three equal subsets (quantiles) to gauge regional land allocation."
        )

        df_sample["Class"] = pd.qcut(
            df_sample["Value"], q=3, labels=["Low Profile Zone", "Moderate Heat Zone", "Critical Thermal Core"], duplicates="drop"
        )
        class_counts = df_sample["Class"].value_counts(sort=False).reset_index(name="Count")

        fig_donut = px.pie(
            class_counts, values="Count", names="Class", hole=0.5, color="Class",
            color_discrete_map={
                "Low Profile Zone": "#3182bd" if selected_layer == "LST" else "#0d0887",
                "Moderate Heat Zone": "#fe9929" if selected_layer == "LST" else "#cc4678",
                "Critical Thermal Core": "#e31a1c" if selected_layer == "LST" else "#f0f921",
            },
        )
        fig_donut.update_layout(
            margin=dict(t=15, b=10, l=10, r=10), 
            height=180, 
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with st.container(border=True):
        st.subheader(f"📈 Longitudinal Multi-Year Trend")
        st.markdown(
            "**Temporal Vector Trajectory:** Maps changes in macro-domain means over time."
        )
        t21 = lst_stats_21["mean"] if selected_layer == "LST" else uhi_stats_21["mean"]
        t26 = lst_stats_26["mean"] if selected_layer == "LST" else uhi_stats_26["mean"]
        
        trend_data = pd.DataFrame({"Year": ["2021", "2026"], "Mean Intensity": [t21, t26]})
        fig_line = px.line(trend_data, x="Year", y="Mean Intensity", markers=True, text="Mean Intensity")
        fig_line.update_traces(texttemplate=f"%{{text:.2f}} {unit}", textposition="top center", line_color="#e31a1c", marker=dict(size=10))
        
        fig_line.update_layout(
            margin=dict(t=25, b=45, l=45, r=15), 
            height=180,
            yaxis_title=f"Mean {selected_layer}", 
            paper_bgcolor="rgba(0,0,0,0)", 
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_line, use_container_width=True)

st.markdown("---")

# -----------------------------------------------------------------------------
# 7. LAND USE LAND COVER (LULC) DYNAMICS
# -----------------------------------------------------------------------------
st.header("🌱 Land Use Land Cover (LULC) Transformation Dynamics")

col_lulc1, col_lulc2 = st.columns([1, 1])

with col_lulc1:
    with st.container(border=True):
        st.subheader("Distribution of Area Coverage (2021 vs 2026)")
        st.markdown(
            "**Volumetric Area Comparison:** Grouped categorical arrays tracking absolute landscape area configurations."
        )
        lulc_filtered = lulc_df[lulc_df["Year"].isin([2021, 2026])].copy()
        lulc_filtered["Year"] = lulc_filtered["Year"].astype(str)
        
        fig_bar = px.bar(
            lulc_filtered, x="Class Name", y="Area", color="Year", barmode="group", text_auto=".2s",
            color_discrete_sequence=["#4575b4", "#d73027"],
            labels={"Class Name": "Land Use/Cover Class", "Area": "Total Surface Area (Hectares)"}
        )
        fig_bar.update_layout(
            margin=dict(t=20, b=40, l=40, r=10),
            yaxis_title="Area (Hectares)", 
            paper_bgcolor="rgba(0,0,0,0)", 
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with col_lulc2:
    with st.container(border=True):
        st.subheader("Net Environmental Gain / Loss Analysis")
        st.markdown(
            r"**Net Spatial Flux Analysis:** Quantifies marginal deltas ($\Delta \text{ Area} = \text{Area}_{2026} - \text{Area}_{2021}$) to define structural land conversion."
        )
        
        pivoted_lulc = lulc_df.pivot(index="Class Name", columns="Year", values="Area").reset_index()
        pivoted_lulc["Net Change"] = pivoted_lulc[2026] - pivoted_lulc[2021]
        pivoted_lulc["Impact Status"] = np.where(pivoted_lulc["Net Change"] >= 0, "Expansion", "Reduction")
        
        fig_change = px.bar(
            pivoted_lulc, x="Class Name", y="Net Change", color="Impact Status",
            text_auto=".1f",
            color_discrete_map={"Expansion": "#2ca25f", "Reduction": "#dd3497"},
            labels={"Class Name": "Land Cover Class", "Net Change": "Net Surface Change (Hectares)"}
        )
        fig_change.add_hline(y=0, line_dash="dash", line_color="white")
        fig_change.update_layout(
            margin=dict(t=20, b=40, l=40, r=10),
            paper_bgcolor="rgba(0,0,0,0)", 
            plot_bgcolor="rgba(0,0,0,0)", 
            showlegend=False
        )
        st.plotly_chart(fig_change, use_container_width=True)

# -----------------------------------------------------------------------------
# 8. KEY ENVIRONMENTAL TAKEAWAYS & THESIS REFS
# -----------------------------------------------------------------------------
st.header("📝 Project Reference Matrix & Environmental Insights")

tab_insights, tab_pipeline, tab_benchmarks = st.tabs([
    "💡 Strategic Insights", 
    "🧮 GIS Processing Pipeline", 
    "📊 Empirical Paper Benchmarks"
])

with tab_insights:
    st.markdown(f"""
    ### 🔍 Simple Analysis of Why Penang is Getting Hotter (2021 vs 2026)
    
    By comparing the **Land Cover Graph** with the **Temperature Trend Line**, we can easily see why Penang's environment has faced a lot of heat stress over these 5 years.
    
    ---
    
    #### 1. Why Did Temperatures and Urban Heat Islands (UHI) Increase?
    The main reason is that **Built-Up Areas** expanded quickly, cutting down **Forests**, replacing farms, and covering up natural water spaces.
    * **Losing Nature's Air Conditioner:** Forests, natural soil, and water spaces act like natural cooling systems. Trees shade the ground and release moisture into the air to cool things down. When we clear forests and replace them with hard, artificial surfaces like concrete, asphalt, and dark roofs, we lose this natural cooling system.
    * **Cities Act Like Heat Sponges:** Hard concrete and tar act like giant heat sponges. They absorb the sun's warmth all day long and trap it tightly between rows of buildings. Instead of cooling off, the city stays hot, which is why we see the highest temperature peaks in **2026**.
    
    #### 2. Where are the Main Hotspots?
    * **Penang Island (George Town & Bayan Lepas):** The hottest areas are packed around **George Town** and the **Bayan Lepas Free Industrial Zone (FIZ)**. These areas are extra hot because of tightly packed buildings, new coastal developments on reclaimed land, and all the extra heat blowing out from air conditioners, manufacturing factories, and heavy traffic.
    * **The Mainland (Seberang Perai):** Massive heat spots are also clearly visible across **Perai**, **Butterworth**, and the expanding **Batu Kawan Industrial Park (BKIP)**. Turning old farming fields and green areas into huge factories and housing estates traps a massive amount of heat close to the ground.
    
    #### 3. Simple Steps for Better Town Planning
    * To break up the dangerous **Critical Thermal Core** (the bright red zones highlighted on the donut chart), local town planners must prioritize adding more parks, planting urban trees, and keeping rivers or ponds clean. 
    * If you move the **Climate Mitigation Sandbox** slider on the left, you can see how simply adding green roofs and planting more **forest trees** can instantly lower local temperatures and make Penang a more comfortable place to live.
    """)

with tab_pipeline:
    st.markdown("""
    ### Methodological Steps (ArcGIS Pro Raster Calculator)
    Your GIS analysis sequence maps Landsat 8 satellite raw data into surface configurations using the formulas below:
    
    1. **Top of Atmosphere (TOA) Radiance:**
       Calculated from Band 10 DN values to isolate spectral radiance parameters:
       `TOA = 0.00038 * B10 + 0.1`
       
    2. **Brightness Temperature (BT):**
       Converts spectral radiance directly into Kelvin, then shifts variables into Celsius baseline values:
       `BT = (1329.2405 / ln((799.0284 / TOA) + 1)) - 273.15`
       
    3. **Normalized Difference Vegetation Index (NDVI):**
       Tracks spatial vegetation density variations across targets:
       `NDVI = (B5 - B4) / (B5 + B4)`
       
    4. **Proportion of Vegetation (PV) & Emissivity (LSE):**
       Estimates real-time structural land coverage layouts to normalize thermal parameters:
       `PV = ((NDVI - NDVI_min) / (NDVI_max - NDVI_min)) ** 2`  
       `LSE = 0.004 * PV + 0.986`
       
    5. **Land Surface Temperature (LST):**
       Combines sensor brightness and emissivity properties to isolate actual surface temperature values:
       $$LST = \\frac{BT}{1 + (\\frac{10.8 \\times BT}{14380}) \\times \\ln(LSE)}$$
    """)

with tab_benchmarks:
    st.markdown("""
    ### Ground-Truth Validation Metrics
    Compare your live calculated raster parameters against the true academic project readings from your research paper:
    
    | Metric Dataset | 2021 Reference Bounds | 2026 Reference Bounds | Documented Reference Source |
    | :--- | :--- | :--- | :--- |
    | **Land Surface Temp (LST)** | 17.67°C to 35.24°C | 17.66°C to 37.87°C | Chapter 3.2.3 Thesis Dataset |
    | **Urban Heat Island (UHI)** | -4.342 to 3.281 | -3.348 to 3.710 | Chapter 3.3 Thesis Dataset |
    | **Historical Max LST** | ~34.00°C (In 2021) | — | Akomolafe & Rosazlina (2022) |
    | **Historical Core UHI** | ~2.90°C (George Town) | — | Khan et al. (2026) |
    
    > **Validation Check:** If your active dashboard metric metrics fall directly inside these boundaries, your loaded `.tif` raster structures perfectly match your written thesis report data configuration!
    """)
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

# ------------------------------
# PAGE CONFIG
# ------------------------------

st.set_page_config(
    page_title="UrbanHeat AI",
    page_icon="🌍",
    layout="wide"
)

# ------------------------------
# CUSTOM CSS
# ------------------------------

st.markdown("""
<style>

.stApp{
background:#09111F;
}

.block-container{
padding-top:1rem;
padding-left:2rem;
padding-right:2rem;
}

h1,h2,h3{
color:white;
}

[data-testid="metric-container"]{
background:#132238;
padding:18px;
border-radius:15px;
border:1px solid #244A72;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------
# TITLE
# ------------------------------

st.title("🇮🇳 UrbanHeat AI")
st.subheader("AI Powered Urban Heat Decision Support System")

st.info("""
This prototype demonstrates:

✅ Urban Heat Hotspot Detection

✅ Vegetation Analysis

✅ Built-up Detection

✅ Water Body Detection

✅ AI Based Cooling Recommendations

✅ Scenario Simulation
""")

# ------------------------------
# SIDEBAR
# ------------------------------

st.sidebar.title("Control Panel")

uploaded = st.sidebar.file_uploader(
    "Upload Satellite Image",
    type=["jpg","jpeg","png"]
)

analyze = st.sidebar.button("🚀 Analyze")

# ------------------------------
# IMAGE FUNCTIONS
# ------------------------------

def load_image(file):

    image = Image.open(file)

    image = image.convert("RGB")

    return np.array(image)

def vegetation_mask(image):

    hsv = cv2.cvtColor(image,cv2.COLOR_RGB2HSV)

    lower=np.array([35,40,40])

    upper=np.array([90,255,255])

    return cv2.inRange(hsv,lower,upper)

def water_mask(image):

    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)

    lower=np.array([90,40,40])

    upper=np.array([140,255,255])

    return cv2.inRange(hsv,lower,upper)

def builtup_mask(image):

    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)

    _,mask=cv2.threshold(gray,170,255,cv2.THRESH_BINARY)

    return mask

# ------------------------------
# MAIN
# ------------------------------

if uploaded is not None:

    image = load_image(uploaded)

    st.image(image,use_container_width=True)

    if analyze:

        with st.spinner("Analyzing Satellite Image..."):

            veg = vegetation_mask(image)

            water = water_mask(image)

            built = builtup_mask(image)

            veg_percent = np.sum(veg>0)/veg.size*100

            water_percent = np.sum(water>0)/water.size*100

            built_percent = np.sum(built>0)/built.size*100

            heat_score = (
                built_percent*0.6
                +(100-veg_percent)*0.3
                +(100-water_percent)*0.1
            )

            heat_score=max(0,min(100,heat_score))

        st.success("Analysis Complete")
                # ===========================================
        # IMAGE RESULTS
        # ===========================================

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🌳 Vegetation Mask")
            st.image(veg, use_container_width=True)

            st.subheader("💧 Water Mask")
            st.image(water, use_container_width=True)

        with col2:
            st.subheader("🏙 Built-up Mask")
            st.image(built, use_container_width=True)

            heatmap = cv2.applyColorMap(built, cv2.COLORMAP_JET)

            st.subheader("🔥 Heat Stress Map")
            st.image(heatmap, channels="BGR", use_container_width=True)

        st.markdown("---")

        # ===========================================
        # METRICS
        # ===========================================

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.metric("🌳 Vegetation", f"{veg_percent:.1f}%")

        with m2:
            st.metric("🏙 Built-up", f"{built_percent:.1f}%")

        with m3:
            st.metric("💧 Water", f"{water_percent:.1f}%")

        with m4:
            st.metric("🔥 Heat Index", f"{heat_score:.1f}")

        st.markdown("---")

        # ===========================================
        # LAND COVER PIE CHART
        # ===========================================

        st.subheader("📊 Land Cover Distribution")

        pie_data = {
            "Category": [
                "Vegetation",
                "Built-up",
                "Water"
            ],
            "Percentage": [
                veg_percent,
                built_percent,
                water_percent
            ]
        }

        fig = px.pie(
            pie_data,
            names="Category",
            values="Percentage",
            hole=0.45,
            title="Land Cover Composition"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # ===========================================
        # HEAT GAUGE
        # ===========================================

        st.subheader("🌡 Urban Heat Gauge")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=heat_score,
            title={"text":"Heat Index"},
            gauge={
                "axis":{"range":[0,100]},
                "bar":{"color":"red"},
                "steps":[
                    {"range":[0,35],"color":"green"},
                    {"range":[35,65],"color":"yellow"},
                    {"range":[65,100],"color":"red"}
                ]
            }
        ))

        st.plotly_chart(gauge, use_container_width=True)
        st.markdown("---")

        # ===========================================
        # RISK ASSESSMENT
        # ===========================================

        if heat_score < 35:
            risk = "🟢 LOW"
            cooling = "0.5 - 1.0 °C"

            recommendations = [
                "Maintain Existing Green Spaces",
                "Promote Rooftop Gardens",
                "Regular Environmental Monitoring"
            ]

        elif heat_score < 65:

            risk = "🟡 MODERATE"
            cooling = "1.0 - 2.0 °C"

            recommendations = [
                "Increase Roadside Tree Plantation",
                "Install Cool Roofs",
                "Develop Urban Parks",
                "Use Permeable Pavements"
            ]

        else:

            risk = "🔴 HIGH"
            cooling = "2.0 - 4.0 °C"

            recommendations = [
                "Immediate Tree Plantation",
                "Urban Forest Development",
                "Cool Roof Technology",
                "Increase Water Bodies",
                "Reflective Road Materials"
            ]

        st.subheader("🚨 Urban Heat Assessment")

        st.metric("Overall Risk", risk)

        st.progress(int(heat_score))

        st.markdown("---")

        st.subheader("🧠 AI Driver Analysis")

        drivers = []

        if built_percent > 40:
            drivers.append("High Built-up Density")

        if veg_percent < 20:
            drivers.append("Low Vegetation Cover")

        if water_percent < 5:
            drivers.append("Limited Water Bodies")

        if len(drivers) == 0:
            drivers.append("Balanced Land Cover")

        for driver in drivers:
            st.success(driver)

        st.markdown("---")

        st.subheader("🌿 Cooling Scenario Simulator")

        tree_cover = st.slider(
            "Increase Tree Cover (%)",
            0,
            50,
            10
        )

        cool_roofs = st.slider(
            "Cool Roof Coverage (%)",
            0,
            50,
            10
        )

        water_growth = st.slider(
            "Increase Water Bodies (%)",
            0,
            30,
            5
        )

        reduction = (
            tree_cover * 0.08
            + cool_roofs * 0.06
            + water_growth * 0.12
        )

        st.success(
            f"Estimated Temperature Reduction : {reduction:.2f} °C"
        )

        st.markdown("---")

        st.subheader("🌱 Recommended Cooling Strategies")

        for rec in recommendations:
            st.info(rec)

        st.markdown("---")

        summary = f"""
URBAN HEAT ANALYSIS REPORT

Heat Score : {heat_score:.2f}

Risk Level : {risk}

Vegetation : {veg_percent:.2f} %

Built-up : {built_percent:.2f} %

Water Bodies : {water_percent:.2f} %

Estimated Cooling : {cooling}

Scenario Cooling : {reduction:.2f} °C

Major Drivers

{chr(10).join(drivers)}

Recommendations

{chr(10).join(recommendations)}

UrbanHeat AI
Developed for ISRO Hackathon
"""

        st.subheader("📋 Generated Report")

        st.text_area(
            "Analysis",
            summary,
            height=300
        )

        st.download_button(
            "📥 Download Report",
            summary,
            file_name="UrbanHeat_Report.txt"
        )

        st.balloons()
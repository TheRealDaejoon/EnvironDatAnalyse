import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import time

# ---------------------------
# Timeline Management
# ---------------------------
if "custom_timeline" not in st.session_state:
    st.session_state.custom_timeline = [
        {"event": "Kyoto Protocol", "year": 1997},
        {"event": "Paris Agreement", "year": 2016}
    ]

st.sidebar.markdown("---")
st.sidebar.header("Timeline Events")

timeline = st.session_state.custom_timeline

st.sidebar.markdown("**Add a custom policy marker:**")
with st.sidebar.form("add_event_form"):
    new_event = st.text_input("Event name")
    new_year = st.number_input("Year", min_value=1900, max_value=2100, step=1)
    submitted = st.form_submit_button("Add Event")
    if submitted and new_event:
        st.session_state.custom_timeline.append({"event": new_event.strip(), "year": int(new_year)})
        st.rerun()

st.sidebar.markdown("**Manage events:**")
for i, e in enumerate(timeline):
    col1, col2 = st.sidebar.columns([4, 1])
    col1.markdown(f"• {e['event']} ({e['year']})")
    if col2.button("❌", key=f"delete_{i}"):
        st.session_state.custom_timeline.remove(e)
        st.rerun()

# ---------------------------
# Greenhouse Gases
# ---------------------------
def load_emission(name, filename):
    df = pd.read_csv(f"data/{filename}")
    df = df.rename(columns={"Country or Area": "Country", "Value": name})
    return df[["Country", "Year", name]]

df_co2 = load_emission("CO₂", "CO2Emissions.csv")
df_ch4 = load_emission("CH₄", "methaneEmissions.csv")
df_n2o = load_emission("N₂O", "N2OEmissions.csv")

merged = df_co2.merge(df_ch4, on=["Country", "Year"], how="outer")
merged = merged.merge(df_n2o, on=["Country", "Year"], how="outer")
merged = merged.dropna(subset=["Country", "Year"])

st.sidebar.title("Atmospheric Metrics")
countries = st.sidebar.multiselect("Choose countries:", sorted(merged["Country"].unique()), default=["United Kingdom", "Germany"])
indicators = st.sidebar.multiselect("Select gases to display:", ["CO₂", "CH₄", "N₂O"], default=["CO₂", "CH₄", "N₂O"])

filtered = merged[merged["Country"].isin(countries)]
melted = filtered.melt(id_vars=["Country", "Year"], value_vars=indicators, var_name="Gas", value_name="kt CO₂ eq")

st.title("Environmental Data Analysis Dashboard - datasets from UNdata")
st.subheader("Atmospheric Emissions Over Time")

fig = px.line(melted, x="Year", y="kt CO₂ eq", color="Gas", line_dash="Country", markers=True)
for i, event in enumerate(timeline):
    fig.add_vline(x=event["year"], line_dash="dash", annotation_text=event["event"],
                  annotation_position="top right" if i % 2 == 0 else "top left", annotation_font_size=10)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# Water Section
# ---------------------------
st.sidebar.markdown("---")
st.sidebar.header("Water Metrics")

water_files = {
    "Freshwater Abstracted": "freshwaterAbstracted.csv",
    "Net Freshwater Supplied": "netFreshwaterSupplied.csv",
    "Renewable Freshwater Resources": "renewableFreshwater.csv"
}

selected_water = st.sidebar.selectbox("Select a water dataset:", list(water_files.keys()))
water_df = pd.read_csv(f"data/{water_files[selected_water]}")
water_df = water_df.rename(columns={"Country or Area": "Country", "Value": selected_water})

available_water_countries = sorted([c for c in water_df["Country"].dropna().unique() if isinstance(c, str) and any(char.isalpha() for char in c)])
default_countries = [c for c in ["Germany", "France"] if c in available_water_countries]
water_countries = st.sidebar.multiselect("Select countries (water):", available_water_countries, default=default_countries)
water_filtered = water_df[water_df["Country"].isin(water_countries)]

st.subheader(f"{selected_water} Over Time")
fig_water = px.line(water_filtered, x="Year", y=selected_water, color="Country", markers=True)
for i, event in enumerate(timeline):
    fig_water.add_vline(x=event["year"], line_dash="dash", annotation_text=event["event"],
                        annotation_position="top right" if i % 2 == 0 else "top left", annotation_font_size=10)
st.plotly_chart(fig_water, use_container_width=True)

# ---------------------------
# Wastewater Infrastructure
# ---------------------------
st.sidebar.markdown("---")
st.sidebar.header("Wastewater Infrastructure")

waste_df = pd.read_csv("data/wastewaterPop.csv")
waste_df = waste_df.rename(columns={"Country or Area": "Country", "Value": "Population Connected to Wastewater Treatment"})

available_waste_countries = sorted([c for c in waste_df["Country"].dropna().unique() if isinstance(c, str) and any(char.isalpha() for char in c)])
waste_default = [c for c in ["Germany", "France"] if c in available_waste_countries]
waste_countries = st.sidebar.multiselect("Select countries (waste):", available_waste_countries, default=waste_default)
waste_filtered = waste_df[waste_df["Country"].isin(waste_countries)]

st.subheader("Population Connected to Wastewater Treatment")
fig_waste = px.line(waste_filtered, x="Year", y="Population Connected to Wastewater Treatment", color="Country", markers=True)
for i, event in enumerate(timeline):
    fig_waste.add_vline(x=event["year"], line_dash="dash", annotation_text=event["event"],
                        annotation_position="top right" if i % 2 == 0 else "top left", annotation_font_size=10)
st.plotly_chart(fig_waste, use_container_width=True)

# ---------------------------
# Linear Regression Prediction
# ---------------------------
st.markdown("### Predict Future Wastewater Infrastructure")
if st.button("Run Prediction (Linear Regression)") and waste_countries:
    selected_country = waste_countries[0]
    df_country = waste_filtered[waste_filtered["Country"] == selected_country].copy()

    # Ensure numeric and clean
    df_country["Year"] = pd.to_numeric(df_country["Year"], errors="coerce")
    df_country["Population Connected to Wastewater Treatment"] = pd.to_numeric(
        df_country["Population Connected to Wastewater Treatment"], errors="coerce"
    )
    df_country = df_country.dropna(subset=["Year", "Population Connected to Wastewater Treatment"])
    df_country = df_country.sort_values("Year")

    if len(df_country) < 2:
        st.warning("Not enough data for prediction.")
    else:
        X = df_country["Year"].values
        y = df_country["Population Connected to Wastewater Treatment"].values
        A = np.vstack([X, np.ones(len(X))]).T
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]

        # Predict
        future_years = np.arange(2025, 2036)
        predictions = slope * future_years + intercept
        np.random.seed(42)
        drift = np.cumsum(np.random.normal(0, predictions.std() * 0.01, size=len(future_years)))
        predictions_with_drift = predictions + drift

        st.subheader(f"Predicted Population Connected to Wastewater Treatment ({selected_country})")
        status_text = st.empty()
        chart = st.line_chart(pd.DataFrame({"Year": [2024], "Prediction": [y[-1]]}).set_index("Year"))

        for i, year in enumerate(future_years):
            chart.add_rows(pd.DataFrame({"Prediction": [predictions_with_drift[i]]}, index=[year]))
            status_text.text(f"Prediction for {year}: {int(predictions_with_drift[i]):,}")
            time.sleep(0.05)

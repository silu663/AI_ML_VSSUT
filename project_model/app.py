import streamlit as st
import pandas as pd
import numpy as np    
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

st.set_page_config(
    page_title="AI AT&C Loss & Theft Detection",
    page_icon="⚡",
    layout="wide"
)

# ============================================================
# CONFIGURATION
# ============================================================
INTERVAL_HOURS = 0.25
REQUIRED_COLUMNS = [
    "Consumer_ID", "Timestamp", "Demand_kW", "Connected_Load_kW"
]

FEATURES = [
    "Connected_Load_kW", "Maximum_Demand_kW", "Average_Demand_kW",
    "Minimum_Demand_kW", "Total_Energy_kWh", "MD_Utilization_pct",
    "Load_Factor_pct", "Energy_per_Load_kWh_per_kW", "Peak_to_Average",
    "Load_CV", "Morning_Avg_kW", "Evening_Avg_kW", "Night_Avg_kW",
    "Voltage_Avg_V", "Current_Avg_A", "Power_Factor_Avg",
    "Tamper_Event", "Reverse_Energy", "Meter_Cover_Event",
    "MD_Peer_Deviation_pct", "Energy_Peer_Deviation_pct",
    "Transformer_Unexplained_Gap_pct"
]

# ============================================================
# DATA GENERATION
# ============================================================
def generate_profiles(n_normal=120, n_theft=80, days=3, seed=42):
    """Generate realistic academic 15-minute smart-meter profiles."""
    rng = np.random.default_rng(seed)
    rows = []
    times = pd.date_range(
        "2026-01-01 00:00",
        periods=96 * days,
        freq="15min"
    )

    for idx in range(n_normal + n_theft):
        theft = idx >= n_normal
        cid = f"C{idx+1:04d}"

        consumer_type = rng.choice(
            ["Residential", "Commercial", "Small_Industrial"],
            p=[0.55, 0.30, 0.15]
        )

        if consumer_type == "Residential":
            load = rng.uniform(3, 12)
            morning_amp = rng.uniform(0.20, 0.45)
            evening_amp = rng.uniform(0.45, 0.85)
            base_frac = rng.uniform(0.10, 0.22)
        elif consumer_type == "Commercial":
            load = rng.uniform(8, 30)
            morning_amp = rng.uniform(0.45, 0.75)
            evening_amp = rng.uniform(0.20, 0.45)
            base_frac = rng.uniform(0.18, 0.30)
        else:
            load = rng.uniform(15, 50)
            morning_amp = rng.uniform(0.25, 0.50)
            evening_amp = rng.uniform(0.25, 0.55)
            base_frac = rng.uniform(0.30, 0.50)

        normal_peak_frac = rng.uniform(0.55, 0.90)

        for day in range(days):
            for t in times[day*96:(day+1)*96]:
                h = t.hour + t.minute / 60

                morning = np.exp(-((h - 8.0) / 2.2) ** 2)
                evening = np.exp(-((h - 20.0) / 3.0) ** 2)
                daytime = np.exp(-((h - 13.0) / 5.0) ** 2)

                if consumer_type == "Residential":
                    profile = (
                        base_frac
                        + morning_amp * morning
                        + evening_amp * evening
                        + 0.08 * daytime
                    )
                elif consumer_type == "Commercial":
                    profile = (
                        base_frac
                        + morning_amp * morning
                        + 0.25 * daytime
                        + evening_amp * evening
                    )
                else:
                    profile = (
                        base_frac
                        + 0.18 * morning
                        + 0.25 * daytime
                        + 0.22 * evening
                    )

                # Day-to-day/customer variability
                profile *= rng.uniform(0.92, 1.08)
                profile *= (1 + rng.normal(0, 0.035))

                if theft:
                    # Theft signature: substantial but not perfectly flat reduction,
                    # plus occasional abnormal events.
                    theft_factor = rng.uniform(0.28, 0.48)
                    profile *= theft_factor
                    if rng.random() < 0.025:
                        profile *= rng.uniform(0.10, 0.25)

                demand = max(
                    0.05,
                    min(load * normal_peak_frac, load * profile)
                )

                if not theft:
                    # normal consumers retain a realistic peak range
                    demand = min(demand, load * rng.uniform(0.55, 0.90))
                else:
                    demand = min(demand, load * rng.uniform(0.18, 0.55))

                voltage = 230 + rng.normal(0, 2.5)
                pf = (
                    rng.uniform(0.72, 0.86)
                    if theft
                    else rng.uniform(0.86, 0.98)
                )
                current = demand * 1000 / (
                    np.sqrt(3) * voltage * max(pf, 0.5)
                )

                tamper = int(theft and rng.random() < 0.35)
                reverse = int(theft and rng.random() < 0.18)
                cover = int(theft and rng.random() < 0.25)

                rows.append([
                    cid, t, demand, voltage, current, pf, load,
                    tamper, reverse, cover,
                    int(theft), consumer_type
                ])

    return pd.DataFrame(rows, columns=[
        "Consumer_ID", "Timestamp", "Demand_kW", "Voltage_V",
        "Current_A", "Power_Factor", "Connected_Load_kW",
        "Tamper_Event", "Reverse_Energy", "Meter_Cover_Event",
        "Expected_Label", "Consumer_Type"
    ])


def generate_network_data(seed=10):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Transformer_ID": ["T01", "T02", "T03", "T04"],
        "Period": ["2026-01-01"] * 4,
        "Transformer_Input_kWh": rng.uniform(18000, 30000, 4),
        "Total_Consumer_Metered_kWh": rng.uniform(14500, 25000, 4),
        "Estimated_Technical_Loss_pct": rng.uniform(6, 9, 4)
    })


# ============================================================
# PREPARATION / FEATURE ENGINEERING
# ============================================================
def normalize_bool(series):
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)

    return (
        series.astype(str).str.strip().str.lower()
        .map({
            "yes": 1, "y": 1, "true": 1, "1": 1,
            "no": 0, "n": 0, "false": 0, "0": 0
        })
        .fillna(0).astype(int)
    )


def prepare_interval(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Demand_kW"] = pd.to_numeric(df["Demand_kW"], errors="coerce")
    df["Connected_Load_kW"] = pd.to_numeric(
        df["Connected_Load_kW"], errors="coerce"
    )

    for c in ["Voltage_V", "Current_A", "Power_Factor"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["Tamper_Event", "Reverse_Energy", "Meter_Cover_Event"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = normalize_bool(df[c])

    if "Consumer_Type" not in df.columns:
        df["Consumer_Type"] = "Unknown"

    if "Transformer_ID" not in df.columns:
        df["Transformer_ID"] = "Unknown"

    df = df.dropna(
        subset=["Consumer_ID", "Timestamp", "Demand_kW",
                "Connected_Load_kW"]
    )
    df = df[df["Demand_kW"] >= 0]

    return df.sort_values(["Consumer_ID", "Timestamp"])


def aggregate_consumers(df):
    records = []

    for cid, g in df.groupby("Consumer_ID"):
        g = g.sort_values("Timestamp")

        load = float(g["Connected_Load_kW"].median())
        md = float(g["Demand_kW"].max())
        avg = float(g["Demand_kW"].mean())
        minimum = float(g["Demand_kW"].min())
        std = float(g["Demand_kW"].std(ddof=0))

        diffs = (
            g["Timestamp"].diff()
            .dt.total_seconds()
            .dropna() / 3600
        )
        interval_hours = (
            float(diffs.median())
            if len(diffs) else INTERVAL_HOURS
        )
        interval_hours = min(max(interval_hours, 0.25), 1.0)

        total_kwh = float(g["Demand_kW"].sum() * interval_hours)

        md_util = md / load * 100 if load > 0 else 0
        load_factor = avg / md * 100 if md > 0 else 0
        energy_load = total_kwh / load if load > 0 else 0
        peak_avg = md / avg if avg > 0 else 0
        cv = std / avg if avg > 0 else 0

        hour = g["Timestamp"].dt.hour + g["Timestamp"].dt.minute / 60

        morning_mask = (hour >= 6) & (hour < 10)
        evening_mask = (hour >= 18) & (hour < 22)
        night_mask = (hour >= 0) & (hour < 6)

        morning = (
            float(g.loc[morning_mask, "Demand_kW"].mean())
            if morning_mask.any() else 0
        )
        evening = (
            float(g.loc[evening_mask, "Demand_kW"].mean())
            if evening_mask.any() else 0
        )
        night = (
            float(g.loc[night_mask, "Demand_kW"].mean())
            if night_mask.any() else 0
        )

        rec = {
            "Consumer_ID": cid,
            "Connected_Load_kW": load,
            "Maximum_Demand_kW": md,
            "Average_Demand_kW": avg,
            "Minimum_Demand_kW": minimum,
            "Total_Energy_kWh": total_kwh,
            "MD_Utilization_pct": md_util,
            "Load_Factor_pct": load_factor,
            "Energy_per_Load_kWh_per_kW": energy_load,
            "Peak_to_Average": peak_avg,
            "Load_CV": cv,
            "Morning_Avg_kW": morning,
            "Evening_Avg_kW": evening,
            "Night_Avg_kW": night,
            "Voltage_Avg_V": g["Voltage_V"].mean(),
            "Current_Avg_A": g["Current_A"].mean(),
            "Power_Factor_Avg": g["Power_Factor"].mean(),
            "Tamper_Event": int(g["Tamper_Event"].max()),
            "Reverse_Energy": int(g["Reverse_Energy"].max()),
            "Meter_Cover_Event": int(g["Meter_Cover_Event"].max()),
            "Readings": len(g),
            "Days": g["Timestamp"].dt.date.nunique(),
            "Transformer_ID": (
                g["Transformer_ID"].dropna().iloc[0]
                if not g["Transformer_ID"].dropna().empty else "Unknown"
            ),
            "Consumer_Type": (
                g["Consumer_Type"].dropna().iloc[0]
                if not g["Consumer_Type"].dropna().empty else "Unknown"
            )
        }

        records.append(rec)

    return pd.DataFrame(records)


def add_peer_features(summary):
    s = summary.copy()

    s["Peer_MD_Utilization_pct"] = np.nan
    s["Peer_Energy_Load_kWh_per_kW"] = np.nan
    s["MD_Peer_Deviation_pct"] = np.nan
    s["Energy_Peer_Deviation_pct"] = np.nan

    for idx, row in s.iterrows():
        candidates = s.drop(index=idx).copy()

        same_type = candidates[
            candidates["Consumer_Type"] == row["Consumer_Type"]
        ]
        if len(same_type) >= 3:
            candidates = same_type

        band = candidates[
            (candidates["Connected_Load_kW"] >=
             row["Connected_Load_kW"] * 0.5) &
            (candidates["Connected_Load_kW"] <=
             row["Connected_Load_kW"] * 1.5)
        ]

        if len(band) >= 3:
            candidates = band

        if len(candidates) == 0:
            continue

        peer_md = float(
            candidates["MD_Utilization_pct"].median()
        )
        peer_el = float(
            candidates["Energy_per_Load_kWh_per_kW"].median()
        )

        s.at[idx, "Peer_MD_Utilization_pct"] = peer_md
        s.at[idx, "Peer_Energy_Load_kWh_per_kW"] = peer_el

        s.at[idx, "MD_Peer_Deviation_pct"] = (
            (row["MD_Utilization_pct"] - peer_md)
            / peer_md * 100
            if peer_md else 0
        )

        s.at[idx, "Energy_Peer_Deviation_pct"] = (
            (row["Energy_per_Load_kWh_per_kW"] - peer_el)
            / peer_el * 100
            if peer_el else 0
        )

    # Robust fallback
    s["Peer_MD_Utilization_pct"] = s[
        "Peer_MD_Utilization_pct"
    ].fillna(s["MD_Utilization_pct"].median())

    s["Peer_Energy_Load_kWh_per_kW"] = s[
        "Peer_Energy_Load_kWh_per_kW"
    ].fillna(s["Energy_per_Load_kWh_per_kW"].median())

    s["MD_Peer_Deviation_pct"] = s[
        "MD_Peer_Deviation_pct"
    ].fillna(0)

    s["Energy_Peer_Deviation_pct"] = s[
        "Energy_Peer_Deviation_pct"
    ].fillna(0)

    return s


def add_network_gap(summary, network_df):
    s = summary.copy()
    s["Transformer_Unexplained_Gap_pct"] = 0.0

    if network_df is None or network_df.empty:
        return s

    required = [
        "Transformer_ID", "Transformer_Input_kWh",
        "Total_Consumer_Metered_kWh",
        "Estimated_Technical_Loss_pct"
    ]

    if not all(c in network_df.columns for c in required):
        return s

    for _, nr in network_df.iterrows():
        tid = nr["Transformer_ID"]
        inp = float(nr["Transformer_Input_kWh"])
        met = float(nr["Total_Consumer_Metered_kWh"])
        tech_pct = float(nr["Estimated_Technical_Loss_pct"])

        if inp <= 0:
            continue

        expected_metered = inp * (1 - tech_pct / 100)
        gap = max(expected_metered - met, 0) / inp * 100

        s.loc[
            s["Transformer_ID"].astype(str) == str(tid),
            "Transformer_Unexplained_Gap_pct"
        ] = gap

    return s


# ============================================================
# AI MODEL
# ============================================================
@st.cache_resource
def train_model(training_summary):
    X = training_summary[FEATURES].astype(float)
    y = training_summary["Expected_Label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=350,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "cm": confusion_matrix(y_test, pred),
        "y_test": y_test,
        "prob": prob,
        "pred": pred
    }

    return model, metrics


# ============================================================
# PRIORITY LOGIC
# ============================================================
def independent_indicators(row):
    return (
        int(row["MD_Peer_Deviation_pct"] < -35)
        + int(row["Energy_Peer_Deviation_pct"] < -35)
        + int(row["Transformer_Unexplained_Gap_pct"] > 8)
        + int(
            row["Tamper_Event"]
            or row["Reverse_Energy"]
            or row["Meter_Cover_Event"]
        )
    )


def priority_from_row(row):
    ai = row["AI_Pattern_Score_%"]
    ind = independent_indicators(row)

    if ai >= 70 and ind >= 2:
        return "High"
    if ai >= 45 and ind >= 1:
        return "Medium"
    return "Low"


# ============================================================
# AT&C CALCULATIONS
# ============================================================
def atc_metrics(
    input_energy,
    billed_energy,
    revenue_billed,
    revenue_collected
):
    billing_eff = (
        billed_energy / input_energy * 100
        if input_energy > 0 else 0
    )

    collection_eff = (
        revenue_collected / revenue_billed * 100
        if revenue_billed > 0 else 0
    )

    atc_loss = 100 - (
        billing_eff * collection_eff / 100
    )

    return billing_eff, collection_eff, atc_loss


# ============================================================
# APP
# ============================================================
st.title("⚡ AI-Based Electricity Theft Detection & AT&C Loss Reduction")
st.caption(
    "15-minute smart-meter load profiles • Random Forest • "
    "Peer comparison • Transformer energy balance"
)

with st.sidebar:
    st.header("Data Input")

    uploaded = st.file_uploader(
        "Upload 15-minute Smart Meter CSV",
        type=["csv"]
    )

    network_upload = st.file_uploader(
        "Optional Transformer CSV",
        type=["csv"]
    )

    st.divider()
    st.subheader("Demo Dataset")

    use_demo = st.button("Generate Demo Dataset")

    st.divider()
    st.markdown("### Required smart-meter columns")
    st.code(
        "Consumer_ID\n"
        "Timestamp\n"
        "Demand_kW\n"
        "Connected_Load_kW"
    )

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
interval_df = None
network_df = None

if uploaded is not None:
    try:
        interval_df = prepare_interval(
            pd.read_csv(uploaded)
        )
    except Exception as e:
        st.error(f"Smart-meter CSV error: {e}")

elif use_demo or "demo_data" not in st.session_state:
    if use_demo:
        st.session_state["demo_data"] = generate_profiles()
        st.session_state["demo_network"] = generate_network_data()

if interval_df is None and "demo_data" in st.session_state:
    interval_df = prepare_interval(
        st.session_state["demo_data"]
    )

if network_upload is not None:
    try:
        network_df = pd.read_csv(network_upload)
    except Exception as e:
        st.error(f"Transformer CSV error: {e}")
elif "demo_network" in st.session_state:
    network_df = st.session_state["demo_network"]

if interval_df is None:
    st.info(
        "Upload a CSV or click 'Generate Demo Dataset' "
        "to start the demonstration."
    )
    st.stop()

# ------------------------------------------------------------
# Build features
# ------------------------------------------------------------
summary = aggregate_consumers(interval_df)

# Add labels if this is generated demo data.
if "Expected_Label" in interval_df.columns:
    labels = (
        interval_df.groupby("Consumer_ID")["Expected_Label"]
        .max()
        .astype(int)
    )
    summary["Expected_Label"] = (
        summary["Consumer_ID"].map(labels).fillna(0).astype(int)
    )
else:
    summary["Expected_Label"] = 0

summary = add_peer_features(summary)
summary = add_network_gap(summary, network_df)

# ------------------------------------------------------------
# Train model
# ------------------------------------------------------------
model, metrics = train_model(summary)

summary["AI_Pattern_Score_%"] = (
    model.predict_proba(
        summary[FEATURES].astype(float)
    )[:, 1] * 100
)

summary["Priority"] = summary.apply(
    priority_from_row, axis=1
)

# ============================================================
# DASHBOARD
# ============================================================
st.header("1. System Overview")

total_consumers = len(summary)
high = int((summary["Priority"] == "High").sum())
medium = int((summary["Priority"] == "Medium").sum())
low = int((summary["Priority"] == "Low").sum())

a, b, c, d = st.columns(4)
a.metric("Consumers Analysed", total_consumers)
b.metric("High Priority", high)
c.metric("Medium Priority", medium)
d.metric("Low Priority", low)

# ============================================================
# MODEL PERFORMANCE
# ============================================================
st.header("2. AI Model Performance")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
m3.metric("Recall", f"{metrics['recall']*100:.2f}%")
m4.metric("F1 Score", f"{metrics['f1']*100:.2f}%")

left, right = st.columns(2)

with left:
    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(metrics["cm"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Theft"])
    ax.set_yticklabels(["Normal", "Theft"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, metrics["cm"][i, j],
                    ha="center", va="center")

    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("ROC Curve")

    fpr, tpr, _ = roc_curve(
        metrics["y_test"],
        metrics["prob"]
    )
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

# ============================================================
# CONSUMER ANALYSIS
# ============================================================
st.header("3. Individual Consumer Analysis")

consumer = st.selectbox(
    "Select Consumer",
    summary["Consumer_ID"].tolist()
)

row = summary[
    summary["Consumer_ID"] == consumer
].iloc[0]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "AI Pattern Score",
    f"{row['AI_Pattern_Score_%']:.1f}%"
)
c2.metric(
    "Maximum Demand",
    f"{row['Maximum_Demand_kW']:.2f} kW"
)
c3.metric(
    "MD Utilization",
    f"{row['MD_Utilization_pct']:.1f}%"
)
c4.metric(
    "Average Demand",
    f"{row['Average_Demand_kW']:.2f} kW"
)

priority = row["Priority"]

if priority == "High":
    st.error("🔴 HIGH INVESTIGATION PRIORITY")
elif priority == "Medium":
    st.warning("🟡 MEDIUM INVESTIGATION PRIORITY")
else:
    st.success("🟢 LOW INVESTIGATION PRIORITY")

st.info(
    "The AI score is an investigation-priority indicator, "
    "not proof of electricity theft. Field verification is required."
)

# ------------------------------------------------------------
# Load profile
# ------------------------------------------------------------
st.subheader("15-Minute Actual Load Profile")

g = interval_df[
    interval_df["Consumer_ID"] == consumer
].sort_values("Timestamp")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(
    g["Timestamp"],
    g["Demand_kW"]
)
ax.set_xlabel("Time")
ax.set_ylabel("Demand (kW)")
ax.set_title(f"15-Minute Load Profile — {consumer}")
ax.tick_params(axis="x", rotation=30)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ------------------------------------------------------------
# Evidence
# ------------------------------------------------------------
st.subheader("Why was this consumer prioritized?")

evidence = []

if row["MD_Peer_Deviation_pct"] < -35:
    evidence.append(
        "Maximum-demand utilization is substantially below the peer median."
    )

if row["Energy_Peer_Deviation_pct"] < -35:
    evidence.append(
        "Energy per connected kW is substantially below the peer median."
    )

if row["Transformer_Unexplained_Gap_pct"] > 8:
    evidence.append(
        "Transformer has an unexplained energy gap above 8%."
    )

if row["Tamper_Event"]:
    evidence.append("Tamper event recorded.")

if row["Reverse_Energy"]:
    evidence.append("Reverse-energy event recorded.")

if row["Meter_Cover_Event"]:
    evidence.append("Meter-cover event recorded.")

if row["Load_CV"] < 0.25 and (
    row["MD_Utilization_pct"] <
    row["Peer_MD_Utilization_pct"]
):
    evidence.append(
        "Load profile is unusually stable and below peer demand behavior."
    )

if evidence:
    for e in evidence:
        st.write("•", e)
else:
    st.write("• No strong independent theft indicator was found.")

# ============================================================
# PEER COMPARISON
# ============================================================
st.header("4. Peer Comparison")

peer_df = pd.DataFrame({
    "Parameter": [
        "MD Utilization",
        "Energy / Connected Load",
        "MD Peer Deviation",
        "Energy / Load Deviation"
    ],
    "Consumer": [
        f"{row['MD_Utilization_pct']:.2f}%",
        f"{row['Energy_per_Load_kWh_per_kW']:.2f}",
        f"{row['MD_Peer_Deviation_pct']:.1f}%",
        f"{row['Energy_Peer_Deviation_pct']:.1f}%"
    ],
    "Peer Median": [
        f"{row['Peer_MD_Utilization_pct']:.2f}%",
        f"{row['Peer_Energy_Load_kWh_per_kW']:.2f}",
        "0%",
        "0%"
    ]
})

st.dataframe(
    peer_df,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# TRANSFORMER BALANCE
# ============================================================
st.header("5. Transformer / Feeder Energy Balance")

if network_df is not None and not network_df.empty:
    transformer = st.selectbox(
        "Select Transformer",
        network_df["Transformer_ID"].astype(str).tolist()
    )

    nr = network_df[
        network_df["Transformer_ID"].astype(str) == transformer
    ].iloc[0]

    inp = float(nr["Transformer_Input_kWh"])
    met = float(nr["Total_Consumer_Metered_kWh"])
    tech_pct = float(nr["Estimated_Technical_Loss_pct"])

    technical_loss = inp * tech_pct / 100
    expected_metered = inp - technical_loss
    unexplained = max(expected_metered - met, 0)
    unexplained_pct = unexplained / inp * 100 if inp > 0 else 0

    a, b, c, d = st.columns(4)
    a.metric("Transformer Input", f"{inp:,.0f} kWh")
    b.metric("Technical Loss", f"{technical_loss:,.0f} kWh")
    c.metric("Expected Metered", f"{expected_metered:,.0f} kWh")
    d.metric("Unexplained Gap", f"{unexplained:,.0f} kWh")

    st.info(
        f"Unexplained energy gap = {unexplained_pct:.2f}% "
        f"of transformer input."
    )

else:
    st.warning(
        "No transformer dataset supplied. "
        "The consumer-level AI model can still operate."
    )

# ============================================================
# AT&C LOSS SIMULATION
# ============================================================
st.header("6. AT&C Loss Reduction Simulation")

st.write(
    "Enter distribution-level values to demonstrate how reducing "
    "unidentified theft improves AT&C losses."
)

a, b, c, d = st.columns(4)

with a:
    energy_input = st.number_input(
        "Energy Input (kWh)",
        min_value=1.0,
        value=100000.0
    )

with b:
    energy_billed_before = st.number_input(
        "Energy Billed Before (kWh)",
        min_value=0.0,
        value=82000.0
    )

with c:
    revenue_billed = st.number_input(
        "Revenue Billed (₹)",
        min_value=1.0,
        value=820000.0
    )

with d:
    revenue_collected = st.number_input(
        "Revenue Collected (₹)",
        min_value=0.0,
        value=738000.0
    )

billing_before, collection, atc_before = atc_metrics(
    energy_input,
    energy_billed_before,
    revenue_billed,
    revenue_collected
)

st.subheader("Before AI-Based Theft Detection")

x1, x2, x3 = st.columns(3)
x1.metric("Billing Efficiency", f"{billing_before:.2f}%")
x2.metric("Collection Efficiency", f"{collection:.2f}%")
x3.metric("AT&C Loss", f"{atc_before:.2f}%")

recovery_pct = st.slider(
    "Percentage of currently unbilled energy recovered by AI detection",
    min_value=0,
    max_value=100,
    value=40
)

unbilled_energy = max(
    energy_input - energy_billed_before, 0
)

recovered_energy = unbilled_energy * recovery_pct / 100

energy_billed_after = (
    energy_billed_before + recovered_energy
)

billing_after, _, atc_after = atc_metrics(
    energy_input,
    energy_billed_after,
    revenue_billed,
    revenue_collected
)

st.subheader("After AI-Based Theft Detection")

x1, x2, x3 = st.columns(3)
x1.metric(
    "Recovered Energy",
    f"{recovered_energy:,.0f} kWh"
)
x2.metric(
    "Billing Efficiency",
    f"{billing_after:.2f}%",
    delta=f"{billing_after-billing_before:.2f}%"
)
x3.metric(
    "AT&C Loss",
    f"{atc_after:.2f}%",
    delta=f"{atc_after-atc_before:.2f}%"
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(
    ["Before AI", "After AI"],
    [atc_before, atc_after]
)
ax.set_ylabel("AT&C Loss (%)")
ax.set_title("AT&C Loss Reduction")
st.pyplot(fig)
plt.close(fig)

# ============================================================
# RANKING
# ============================================================
st.header("7. Consumer Investigation Ranking")

ranking = summary.sort_values(
    "AI_Pattern_Score_%",
    ascending=False
).copy()

show_cols = [
    "Consumer_ID",
    "Consumer_Type",
    "Connected_Load_kW",
    "Maximum_Demand_kW",
    "MD_Utilization_pct",
    "Peer_MD_Utilization_pct",
    "Energy_per_Load_kWh_per_kW",
    "Peer_Energy_Load_kWh_per_kW",
    "Transformer_Unexplained_Gap_pct",
    "AI_Pattern_Score_%",
    "Priority"
]

st.dataframe(
    ranking[show_cols].style.format({
        "Connected_Load_kW": "{:.1f}",
        "Maximum_Demand_kW": "{:.2f}",
        "MD_Utilization_pct": "{:.1f}",
        "Peer_MD_Utilization_pct": "{:.1f}",
        "Energy_per_Load_kWh_per_kW": "{:.1f}",
        "Peer_Energy_Load_kWh_per_kW": "{:.1f}",
        "Transformer_Unexplained_Gap_pct": "{:.1f}",
        "AI_Pattern_Score_%": "{:.1f}"
    }),
    use_container_width=True,
    hide_index=True
)

# ============================================================
# FEATURE IMPORTANCE
# ============================================================
st.header("8. AI Feature Importance")

importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False).head(12)

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(
    importance["Feature"][::-1],
    importance["Importance"][::-1]
)
ax.set_xlabel("Random Forest Importance")
ax.set_title("Most Important Theft-Detection Features")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ============================================================
# DOWNLOAD
# ============================================================
st.header("9. Export Results")

csv = ranking.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Consumer Investigation Report",
    data=csv,
    file_name="consumer_investigation_report.csv",
    mime="text/csv"
)

st.divider()

st.markdown(
    """
### Project conclusion

The proposed system uses **15-minute smart-meter load profiles** to extract
consumer-level electrical features. A **Random Forest classifier** evaluates
patterns associated with possible theft. Peer comparison and transformer
energy-balance information provide additional independent evidence.

The final output is an **investigation-priority score**, not a legal or
physical confirmation of theft. In real utility deployment, the model should
be retrained and validated using historical, field-verified utility data.
"""
)

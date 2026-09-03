# AI-Based Electricity Theft Detection & AT&C Loss Reduction

This seminar-ready Python/Streamlit project is based on the uploaded 15-minute
smart-meter theft-detection model.

## Features
- 15-minute smart-meter load profiles
- Automatic feature engineering
- Random Forest theft classifier
- Train/test split
- Accuracy, precision, recall, F1
- Confusion matrix
- ROC curve and AUC
- Peer-consumer comparison
- Transformer energy-balance gap
- Individual consumer load-profile visualization
- Investigation priority: High / Medium / Low
- AT&C loss before/after AI recovery simulation
- Consumer investigation ranking
- Random Forest feature importance
- CSV report download
- Demo dataset generator

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## CSV input
Required:
- Consumer_ID
- Timestamp
- Demand_kW
- Connected_Load_kW

Optional:
- Voltage_V
- Current_A
- Power_Factor
- Tamper_Event
- Reverse_Energy
- Meter_Cover_Event
- Consumer_Type
- Transformer_ID

For a real project, use field-verified theft labels and retrain/validate the
model with utility data.

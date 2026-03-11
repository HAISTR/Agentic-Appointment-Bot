import pandas as pd
from langchain_core.tools import tool
from dental_agent.config.settings import CSV_FILE_PATH

def _load_data() -> pd.DataFrame:
    try:
        return pd.read_csv(CSV_FILE_PATH)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["date_slot", "specialization", "doctor_name", "is_available", "patient_to_attend"])
        df.to_csv(CSV_FILE_PATH, index=False)
        return df

@tool
def get_available_slots(specialization: str = None) -> str:
    """Gets available appointment slots. Optionally filter by dental specialization."""
    df = _load_data()
    df['is_available_bool'] = df['is_available'].astype(str).str.upper() == 'TRUE'
    
    available = df[df['is_available_bool'] == True]
    if specialization:
        # replace any occurrences of _ with space to support both general_dentist and general dentist
        specialization_clean = specialization.replace("_", " ").lower()
        available = available[available['specialization'].str.replace("_", " ").str.lower() == specialization_clean]
    
    if available.empty:
        return "No available slots found."
    
    # Cap to first 20 slots to avoid massive context
    available = available.head(20)
    
    results = []
    for idx, row in available.iterrows():
        results.append(f"{row['date_slot']} - Dr. {row['doctor_name']} ({row['specialization']})")
    
    return "Available slots (showing up to 20):\n" + "\n".join(results)

@tool
def get_patient_appointments(patient_id: str) -> str:
    """Gets all existing appointments for a specific patient ID."""
    df = _load_data()
    patient_id_str = str(patient_id).strip()
    
    df['patient_to_attend'] = df['patient_to_attend'].fillna("").astype(str).str.strip()
    df['patient_to_attend_clean'] = df['patient_to_attend'].apply(lambda x: x.split('.')[0] if '.' in x else x)
    
    patient_id_clean = patient_id_str.split('.')[0] if '.' in patient_id_str else patient_id_str

    appointments = df[df['patient_to_attend_clean'] == patient_id_clean]
    
    if appointments.empty:
        return f"No appointments found for patient {patient_id}."
    
    results = []
    for idx, row in appointments.iterrows():
        results.append(f"{row['date_slot']} - Dr. {row['doctor_name']} ({row['specialization']})")
    
    return f"Appointments for patient {patient_id}:\n" + "\n".join(results)

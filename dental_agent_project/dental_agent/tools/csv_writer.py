import pandas as pd
from langchain_core.tools import tool
from dental_agent.config.settings import CSV_FILE_PATH

def _load_data() -> pd.DataFrame:
    return pd.read_csv(CSV_FILE_PATH)

def _save_data(df: pd.DataFrame):
        df.to_csv(CSV_FILE_PATH, index=False)

@tool
def book_appointment(patient_id: str, doctor_name: str, date_slot: str, specialization: str) -> str:
    """Books an appointment for a patient with a specific doctor at a specific date and time."""
    df = _load_data()
    
    df['is_available_bool'] = df['is_available'].astype(str).str.upper() == 'TRUE'
    
    mask = (
        (df['date_slot'] == date_slot) & 
        (df['doctor_name'].str.lower() == doctor_name.lower()) &
        (df['is_available_bool'] == True)
    )
    
    if not df[mask].empty:
        idx = df[mask].index[0]
        patient_id_str = str(patient_id).split(".")[0] if "." in str(patient_id) else str(patient_id)
        df.at[idx, 'is_available'] = False
        df.at[idx, 'patient_to_attend'] = patient_id_str
        df = df.drop(columns=['is_available_bool'])
        _save_data(df)
        return f"Successfully booked appointment for patient {patient_id_str} with Dr. {doctor_name} on {date_slot}."
    
    return "Failed to book: The slot is not available or does not exist."

@tool
def cancel_appointment(patient_id: str, date_slot: str) -> str:
    """Cancels an existing appointment for a patient at a specific date and time."""
    df = _load_data()
    patient_id_str = str(patient_id).split(".")[0] if "." in str(patient_id) else str(patient_id)
    
    df['patient_to_attend_clean'] = df['patient_to_attend'].fillna("").astype(str).apply(lambda x: x.split('.')[0] if '.' in x else x)
    
    mask = (
        (df['date_slot'] == date_slot) & 
        (df['patient_to_attend_clean'] == patient_id_str)
    )
    
    if not df[mask].empty:
        idx = df[mask].index[0]
        df.at[idx, 'is_available'] = True
        df.at[idx, 'patient_to_attend'] = ""
        df = df.drop(columns=['patient_to_attend_clean'])
        _save_data(df)
        return f"Successfully cancelled appointment for patient {patient_id_str} on {date_slot}."
    
    return f"Failed to cancel: No matching appointment found for patient {patient_id_str} on {date_slot}."

@tool
def reschedule_appointment(patient_id: str, old_date_slot: str, new_date_slot: str, doctor_name: str) -> str:
    """Reschedules an existing appointment to a new date/time slot with the same doctor."""
    df = _load_data()
    patient_id_str = str(patient_id).split(".")[0] if "." in str(patient_id) else str(patient_id)
    
    df['patient_to_attend_clean'] = df['patient_to_attend'].fillna("").astype(str).apply(lambda x: x.split('.')[0] if '.' in x else x)
    df['is_available_bool'] = df['is_available'].astype(str).str.upper() == 'TRUE'
    
    old_mask = (
        (df['date_slot'] == old_date_slot) & 
        (df['patient_to_attend_clean'] == patient_id_str)
    )
    
    if df[old_mask].empty:
        return f"Failed to reschedule: No existing appointment found for patient {patient_id_str} on {old_date_slot}."
        
    new_mask = (
        (df['date_slot'] == new_date_slot) & 
        (df['doctor_name'].str.lower() == doctor_name.lower()) &
        (df['is_available_bool'] == True)
    )
    
    if df[new_mask].empty:
        return f"Failed to reschedule: The new slot on {new_date_slot} with Dr. {doctor_name} is not available."
        
    old_idx = df[old_mask].index[0]
    new_idx = df[new_mask].index[0]
    
    df.at[new_idx, 'is_available'] = False
    df.at[new_idx, 'patient_to_attend'] = patient_id_str
    
    df.at[old_idx, 'is_available'] = True
    df.at[old_idx, 'patient_to_attend'] = ""
    
    df = df.drop(columns=['patient_to_attend_clean', 'is_available_bool'])
    _save_data(df)
    
    return f"Successfully rescheduled appointment for patient {patient_id_str} to {new_date_slot} with Dr. {doctor_name}."

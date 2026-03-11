import operator
from typing import TypedDict, Annotated, Optional, List, Any
from langchain_core.messages import BaseMessage

def add_messages(left: list, right: list):
    # This is a simple append, but we can just use operator.add
    return left + right

class ConversationState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    intent: Optional[str]
    next_agent: Optional[str]
    
    # booking parameters
    patient_id: Optional[str]
    doctor_name: Optional[str]
    date_slot: Optional[str]
    specialization: Optional[str]
    new_date_slot: Optional[str]

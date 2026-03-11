from langchain_core.messages import HumanMessage, AIMessage
from dental_agent.workflows.graph import create_workflow
from dental_agent.models.state import ConversationState

class DentalAgent:
    def __init__(self):
        self.app = create_workflow()
        self.messages = []
        
    def chat(self, user_input: str) -> str:
        self.messages.append(HumanMessage(content=user_input))
        
        initial_state: ConversationState = {
            "messages": self.messages,
            "intent": None,
            "next_agent": None,
            "patient_id": None,
            "doctor_name": None,
            "date_slot": None,
            "specialization": None,
            "new_date_slot": None
        }
        
        config = {"recursion_limit": 100}
        
        try:
            result = self.app.invoke(initial_state, config=config)
            
            # Extract latest AI message
            final_message = result["messages"][-1]
            if isinstance(final_message, AIMessage):
                self.messages.append(final_message)
                return final_message.content
            return "Failed to get a response."
                
        except Exception as e:
            return f"An error occurred: {str(e)}"

from dental_agent.agent import DentalAgent
from dotenv import load_dotenv

def main():
    load_dotenv()
    
    print("Welcome to the Dental Appointment Management System!")
    print("You can ask about available slots, book appointments, cancel, or reschedule.")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    agent = DentalAgent()
    
    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit']:
                print("Agent: Goodbye! Have a great day.")
                break
                
            response = agent.chat(user_input)
            print(f"Agent: {response}\n")
            
        except KeyboardInterrupt:
            print("\nAgent: Goodbye! Have a great day.")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()

import google.generativeai as genai
from typing import List
from dotenv import load_dotenv
import os


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
class AgriScanChatbot:
    def __init__(self, api_key: str):
        self.api_key = api_key
        genai.configure(api_key=self.api_key)

        # Use the correct model name
        self.model = genai.GenerativeModel("gemini-2.0-flash")

        # Initialize chat without system message
        self.chat_session = self.model.start_chat()

        # Send the context as first message instead
        self.context = """You are an agricultural assistant for AgriScan. 
                You help farmers and agricultural professionals with crop analysis, 
                disease identification, and farming best practices. 
                Keep responses focused on agricultural topics."""

        # Prime the chat with the context
        self.chat_session.send_message(self.context)


    def generate_response(self, user_input: str) -> str:
        """
        Generate a response using Gemini 2.0 Flash API.
        """
        try:
            response = self.chat_session.send_message(user_input)
            return response.text
        except Exception as e:
            return f"Error generating response from Gemini: {str(e)}"

    def chat(self):
        """
        Interactive chat loop for the AgriScan chatbot.
        """
        print("AgriScan Assistant: Hello! I'm here to help you with agricultural queries. Type 'quit' to exit.")

        while True:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\nAgriScan Assistant: Goodbye! Have a great day!")
                break

            response = self.generate_response(user_input)
            print("\nAgriScan Assistant:", response)


if __name__ == "__main__":
    import os

    # You can store your Gemini API key in an environment variable for security
    api_key = os.getenv("GEMINI_API_KEY")

    chatbot = AgriScanChatbot(api_key)
    chatbot.chat()

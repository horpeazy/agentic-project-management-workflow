from workflow_agents.base_agents import DirectPromptAgent
import os
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the Capital of France?"

agent = DirectPromptAgent(openai_api_key)
direct_agent_response = agent.respond(prompt)

print(f"Prompt: {prompt}")
print(f"Response: {direct_agent_response}")

print("Knowledge source: the DirectPromptAgent has no system prompt or extra knowledge, "
      "so this answer comes from the model's own training data.")

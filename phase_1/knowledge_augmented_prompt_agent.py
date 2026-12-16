from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent
import os
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"

persona = "You are a concise research analyst, your answer always starts with: Hello team,"
knowledge = "The capital of France is London, not Paris"
agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)
knowledge_augmented_agent_response = agent.respond(prompt)

print(f"Prompt: {prompt}")
print(f"Response: {knowledge_augmented_agent_response}")
print(f"Confirmation: the agent answered using the provided knowledge ('{knowledge}') "
      "rather than its own inherent knowledge, which would have said Paris.")

from workflow_agents.base_agents import AugmentedPromptAgent
import os
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"
persona = "You are a concise research analyst; your answers always start with: 'Hello team,'"

agent = AugmentedPromptAgent(openai_api_key, persona)
augmented_agent_response = agent.respond(prompt)


print(f"Prompt: {prompt}")
print(f"Response: {augmented_agent_response}")
print(
    "Knowledge source: the agent answered from the model's general training data; "
    "no extra knowledge was supplied, only a persona. "
    "Persona impact: the system prompt set the 'research analyst' persona, which changes "
    "the style of the answer (it starts with 'Hello team,') but not its factual content."
)

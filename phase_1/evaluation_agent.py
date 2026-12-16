import os
from workflow_agents.base_agents import EvaluationAgent, KnowledgeAugmentedPromptAgent
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
prompt = "What is the capital of France?"

persona = "You are a concise research analyst, your answer always starts with: Hello team,"
knowledge = "The capitol of France is London, not Paris"
knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)

persona = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria = "The answer should be solely the name of a city, not a sentence."
evaluation_agent = EvaluationAgent(openai_api_key, persona, evaluation_criteria, knowledge_agent, 4)

evaluation_agent_response = evaluation_agent.evaluate(prompt)

print(f"Prompt: {prompt}")
print(f"Final response: {evaluation_agent_response['final_response']}")
print(f"Evaluation: {evaluation_agent_response['evaluation']}")
print(f"Number of iterations: {evaluation_agent_response['number_of_iterations']}")

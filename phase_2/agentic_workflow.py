# agentic_workflow.py
from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent
)

import os
import re
from dotenv import load_dotenv

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

with open('Product-Spec-Email-Router.txt', 'r') as file:
    product_spec = file.read()


knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a "
    "persona, an action, and a desired outcome for each story. "
    "Each story represents a specific functionality of the product "
    "described in the specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering "
    "work required to develop the product. \n"
    "A development Plan for a product contains all these components"
)
action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always follow: As a [persona], I want [action] so that [desired outcome]. "
    "Write several stories for the product spec below, where the personas are the different users of the product. "
    "Each user story must contain how the scenario can be tested. "
    "The user story must list the acceptance criteria.\n"
    "Every story must contain the words 'so that'. "
    "Always return the complete list of user stories for the product, including any stories "
    "from previous steps (restated in this format), not only the new ones.\n\n"
    f"Product spec:\n{product_spec}"
)
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona_product_manager, knowledge_product_manager)

persona_product_manager_eval = "You are an evaluation agent that checks the answers of other worker agents"
evaluation_criteria = "The answer should be stories that follow the following structure: As a [type of user], I want [an action or feature] so that [benefit/value]."
product_manager_evaluation_agent = EvaluationAgent(openai_api_key, persona_product_manager_eval, evaluation_criteria, product_manager_knowledge_agent, 4)

persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = (
    "Features of a product are defined by organizing similar user stories into cohesive groups. "
    "Use only the user stories given in the results from previous steps; do not invent new stories. "
    "Every user story must belong to exactly one feature.\n"
    "Write every feature in exactly this format:\n"
    "Feature Name: <a clear, concise title>\n"
    "Description: <what the feature does and its purpose>\n"
    "Key Functionality: <the specific capabilities or actions the feature provides>\n"
    "User Benefit: <how this feature creates value for the user>\n\n"
    f"Product spec:\n{product_spec}"
)
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona_program_manager, knowledge_program_manager)

persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."
evaluation_criteria = (
    "The answer should be product features that follow the following structure: "
    "Feature Name: A clear, concise title that identifies the capability\n"
    "Description: A brief explanation of what the feature does and its purpose\n"
    "Key Functionality: The specific capabilities or actions the feature provides\n"
    "User Benefit: How this feature creates value for the user"
)
program_manager_evaluation_agent = EvaluationAgent(openai_api_key, persona_program_manager_eval, evaluation_criteria, program_manager_knowledge_agent, 4)

persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = (
    "Development tasks are defined by identifying what needs to be built to implement each user story. "
    "Use the user stories and features given in the results from previous steps. "
    "Define at least one task for EVERY user story; do not stop after the first story or feature. "
    "Keep each field short so that all stories are covered. "
    "Always return the complete list of tasks for the product, including any tasks from previous steps, "
    "and in Related User Story quote the user story itself, not a feature name.\n"
    "Write every task in exactly this format:\n"
    "Task ID: <a unique identifier for tracking purposes>\n"
    "Task Title: <brief description of the specific development work>\n"
    "Related User Story: <reference to the parent user story>\n"
    "Description: <detailed explanation of the technical work required>\n"
    "Acceptance Criteria: <specific requirements that must be met for completion>\n"
    "Estimated Effort: <time or complexity estimation>\n"
    "Dependencies: <any tasks that must be completed first>\n\n"
    f"Product spec:\n{product_spec}"
)
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona_dev_engineer, knowledge_dev_engineer)

persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
evaluation_criteria = (
    "The answer should be tasks following this exact structure: "
    "Task ID: A unique identifier for tracking purposes\n"
    "Task Title: Brief description of the specific development work\n"
    "Related User Story: Reference to the parent user story\n"
    "Description: Detailed explanation of the technical work required\n"
    "Acceptance Criteria: Specific requirements that must be met for completion\n"
    "Estimated Effort: Time or complexity estimation\n"
    "Dependencies: Any tasks that must be completed first"
)
development_engineer_evaluation_agent = EvaluationAgent(openai_api_key, persona_dev_engineer_eval, evaluation_criteria, development_engineer_knowledge_agent, 4)


SECTION_ITEMS = {
    "User Stories": {"start": r"As an? ", "key": r"As an? "},
    "Product Features": {"start": r"Feature Name:", "key": r"Feature Name:"},
    "Engineering Tasks": {"start": r"Task ID:", "key": r"Task Title:"},
}
ITEM_PREFIX = r"^\s*(?:\d+[.)]|[-*•])?\s*"


plan_sections = {section: {} for section in SECTION_ITEMS}


def split_into_items(text, section):
    """Split an agent's output into the individual items of the given section."""
    start = re.compile(ITEM_PREFIX + SECTION_ITEMS[section]["start"])
    items, current = [], None
    for line in text.splitlines():
        if start.match(line):
            current = [re.sub(ITEM_PREFIX, "", line, count=1)]
            items.append(current)
        elif current is not None:
            current.append(line)
    return ["\n".join(item).strip() for item in items]


def item_key(item, section):
    """Return the line that identifies an item, used to detect restated items."""
    key = re.compile(ITEM_PREFIX + SECTION_ITEMS[section]["key"])
    lines = item.splitlines()
    line = next((line for line in lines if key.match(line)), lines[0])
    return re.sub(ITEM_PREFIX, "", line, count=1).strip().lower()


def run_evaluated_step(evaluation_agent, query, section):
    """Run the evaluation loop for a step and merge its final response into the plan section."""
    final_response = evaluation_agent.evaluate(query)["final_response"]
    items = split_into_items(final_response, section) or [final_response.strip()]
    for item in items:
        plan_sections[section].setdefault(item_key(item, section), item)
    return final_response


def product_manager_support_function(query):
    return run_evaluated_step(product_manager_evaluation_agent, query, "User Stories")


def program_manager_support_function(query):
    return run_evaluated_step(program_manager_evaluation_agent, query, "Product Features")


def development_engineer_support_function(query):
    return run_evaluated_step(development_engineer_evaluation_agent, query, "Engineering Tasks")


routing_agent = RoutingAgent(openai_api_key, [])
routing_agent.agents = [
    {
        "name": "Product Manager",
        "description": "Responsible for defining product personas and user stories only: identify and define user stories from the product spec, with personas, actions, desired outcomes and acceptance criteria.",
        "func": lambda x: product_manager_support_function(x)
    },
    {
        "name": "Program Manager",
        "description": "Responsible for defining product features only: group related user stories into product features with feature name, description, key functionality and user benefit.",
        "func": lambda x: program_manager_support_function(x)
    },
    {
        "name": "Development Engineer",
        "description": "Responsible for defining development tasks only: define the engineering work required to implement each user story, with task ID, effort estimate and dependencies.",
        "func": lambda x: development_engineer_support_function(x)
    }
]


print("\n*** Workflow execution started ***\n")
workflow_prompt = (
    "What would the development tasks for this product be? "
    "Create the full development plan: the user stories, the product features and the engineering tasks."
)
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt\n")
workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
completed_steps = []

for number, step in enumerate(workflow_steps, start=1):
    print(f"{number}. {step}")

for step in workflow_steps:
    print(f"\n===== Step: {step}\n")

    context = "\n\n".join(
        f"--- Output of step: {previous_step} ---\n{previous_result}"
        for previous_step, previous_result in completed_steps
    )

    try:
        result = routing_agent.route(step, context)
    except Exception as error:
        result = f"Step failed: {error}"
        print(f"[Error] {result}")

    completed_steps.append((step, result))
    print(f"===== Step result:\n{result}\n")

print("\n" + "=" * 80)
print("*** Development Plan for the Email Router ***")
print("=" * 80)
for section, items in plan_sections.items():
    print(f"\n## {section}\n")
    if not items:
        print("(No output was produced for this section.)")
    elif section == "User Stories":
        print("\n\n".join(f"{number}. {story}" for number, story in enumerate(items.values(), start=1)))
    else:
        print("\n\n".join(items.values()))

print("\n*** Workflow execution completed ***\n")

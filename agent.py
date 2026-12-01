import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

import sys
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM
from crewai.mcp import MCPServerStdio

load_dotenv()

OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"

server_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_server.py")


def build_crew(api_key: str | None = None) -> Crew:
    """Create a Crew configured with OpenRouter's free Gemma 4 26B A4B model."""
    resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not resolved_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file or environment."
        )

    llm = LLM(
        model=OPENROUTER_MODEL,
        provider="openrouter",
        api_key=resolved_key,
    )

    mcp_server = MCPServerStdio(
        command=sys.executable,
        args=[server_file],
        env=dict(os.environ),
    )

    order_agent = Agent(
        role="E-commerce Order Support Agent",
        goal="Answer customer questions about their orders using the order database",
        backstory=(
            "You are a friendly customer support agent for an online store. "
            "You always use your tools to look up real order data. "
            "Never make up order details. If an order is not found, say so politely."
        ),
        mcps=[mcp_server],
        llm=llm,
        verbose=True,
    )

    order_task = Task(
        description="Customer question: {question}",
        expected_output="A short, clear and friendly answer with the order details the customer asked for.",
        agent=order_agent,
    )

    return Crew(
        agents=[order_agent],
        tasks=[order_task],
        verbose=True,
    )


crew = build_crew() if os.getenv("OPENROUTER_API_KEY") else None

if __name__ == "__main__":
    active_crew = crew or build_crew()
    answer = active_crew.kickoff(inputs={"question": "What is the status of order ORD1002?"})
    print(answer)

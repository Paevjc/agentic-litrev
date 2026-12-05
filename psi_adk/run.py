"""Run the ADK workflow from the terminal, printing every step (like trace()).

    python -m psi_adk.run "What is the status like in tampines"

For the browser UI instead, run `adk web` from the project root and pick psi_adk.
"""
import asyncio
import sys
import warnings

from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agent import root_agent

warnings.filterwarnings("ignore")   # ADK prints experimental-feature warnings

async def answer(qns, verbose=True):
    runner = Runner(agent=root_agent, app_name="psi_adk",
                    session_service=InMemorySessionService(), auto_create_session=True)
    final = None
    async for event in runner.run_async(user_id="me", session_id="s1",
                                        new_message=types.Content(role="user", parts=[types.Part(text=qns)])):
        text = event.content.parts[0].text if event.content and event.content.parts else None
        if verbose:
            step = event.node_info.path.split("/")[-1] if event.node_info and event.node_info.path else event.author
            print(f"[{step}]", end=" ")
            if text: print(repr(text), end=" ")
            if event.actions.route: print(f"route={event.actions.route!r}", end=" ")
            if event.actions.state_delta: print(f"state+={list(event.actions.state_delta)}", end=" ")
            print()
        if text and event.author == root_agent.name:   # message from deliver / unsure
            final = text
    return final

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n" + str(asyncio.run(answer(" ".join(sys.argv[1:]) or "What is the status like in tampines"))))

"""Simplified agent factory using composition and capability patterns."""

from dataclasses import dataclass
from textwrap import dedent
from typing import Dict, List, Type
from agno.agent import Agent
from agno.models.base import Model
from agno.tools import Toolkit
from agno.tools.exa import ExaTools
from agno.utils.log import log_debug, log_error


class ThinkingTools(Toolkit):
    """Keep the original private scratchpad contract on Agno 2.

    A toolkit belongs to one specialist for its lifetime. Store thoughts here,
    rather than in RunContext.session_state, which Agno 2 merges between team
    members even when share_member_interactions is disabled.
    """

    def __init__(self, think=True, instructions=None, add_instructions=False, **kwargs):
        self._thoughts = []
        if instructions is None:
            instructions = dedent("""\
            ## Private scratchpad
            Use think to record reasoning before acting or answering after a tool result.
            Review the request's applicable rules, identify missing information, and
            check that planned actions respect those rules. Recheck tool results
            before relying on them.

            Record intermediate ideas whenever they help you reason carefully.\
            """)
        super().__init__(
            name="thinking_tools",
            tools=[self.think] if think else [],
            instructions=instructions,
            add_instructions=add_instructions,
            **kwargs,
        )

    def think(self, thought: str) -> str:
        """Record a private scratchpad entry for this specialist.

        This only records reasoning; it fetches no information and executes no
        external action. Entries remain ordered for subsequent scratchpad calls.

        Args:
            thought: Text to append to the scratchpad.

        Returns:
            The specialist's accumulated scratchpad, including the new entry.
        """
        try:
            log_debug(f"Thought: {thought}")
            self._thoughts.append(thought)
            thoughts = "\n".join(f"- {item}" for item in self._thoughts)
            return dedent(f"Thoughts:\n                {thoughts}\n                ").strip()
        except Exception as error:
            log_error(f"Error recording thought: {error}")
            return f"Error recording thought: {error}"


@dataclass(frozen=True)
class AgentCapability:
    """Defines agent capabilities and configuration."""

    role: str
    description: str
    tools: List[Type]
    role_description: str

    def get_instructions(self) -> List[str]:
        """Generate instructions for this capability."""
        return [
            "You are a specialist agent receiving specific sub-tasks from the Team Coordinator.",
            f"Your role: {self.role_description}",
            "Process: 1) Understand the delegated sub-task, 2) Use tools as needed, 3) Provide focused results, 4) Return response to Coordinator.",
            "Focus on accuracy and relevance for your assigned task.",
        ]

    def create_tools(self) -> List:
        """Instantiate tools for this capability."""
        return [tool_class() for tool_class in self.tools]


class AgentFactory:
    """Factory for creating specialized agents with capability composition."""

    # Core capabilities registry
    CAPABILITIES = {
        "planner": AgentCapability(
            role="Strategic Planner",
            description="Develops strategic plans and roadmaps based on delegated sub-tasks",
            tools=[ThinkingTools],
            role_description="Develop strategic plans, roadmaps, and process designs for planning-related sub-tasks",
        ),
        "researcher": AgentCapability(
            role="Information Gatherer",
            description="Gathers and validates information based on delegated research sub-tasks",
            tools=[ThinkingTools, ExaTools],
            role_description="Find, gather, and validate information using research tools for information-related sub-tasks",
        ),
        "analyzer": AgentCapability(
            role="Core Analyst",
            description="Performs analysis based on delegated analytical sub-tasks",
            tools=[ThinkingTools],
            role_description="Analyze patterns, evaluate logic, and generate insights for analytical sub-tasks",
        ),
        "critic": AgentCapability(
            role="Quality Controller",
            description="Critically evaluates ideas or assumptions based on delegated critique sub-tasks",
            tools=[ThinkingTools],
            role_description="Evaluate assumptions, identify flaws, and provide constructive critique for evaluation sub-tasks",
        ),
        "synthesizer": AgentCapability(
            role="Integration Specialist",
            description="Integrates information or forms conclusions based on delegated synthesis sub-tasks",
            tools=[ThinkingTools],
            role_description="Integrate information, synthesize ideas, and form conclusions for synthesis sub-tasks",
        ),
    }

    @classmethod
    def create_agent(cls, agent_type: str, model: Model, **kwargs) -> Agent:
        """Create a specialized agent using capability composition."""
        if agent_type not in cls.CAPABILITIES:
            raise ValueError(
                f"Unknown agent type: {agent_type}. Available: {list(cls.CAPABILITIES.keys())}"
            )

        capability = cls.CAPABILITIES[agent_type]
        instructions = capability.get_instructions()

        # Add any additional instructions
        if "extra_instructions" in kwargs:
            instructions.extend(kwargs.pop("extra_instructions"))

        # Agno 2 removed this display option; the existing disabled setting is
        # equivalent to its default behavior. Other unsupported values fail.
        if kwargs.get("show_tool_calls") is False:
            kwargs.pop("show_tool_calls")

        return Agent(
            name=agent_type.title(),
            role=capability.role,
            description=capability.description,
            tools=capability.create_tools(),
            instructions=instructions,
            model=model,
            add_datetime_to_context=True,
            markdown=True,
            **kwargs,
        )

    @classmethod
    def create_all_agents(cls, model: Model) -> Dict[str, Agent]:
        """Create all specialist agents using factory pattern."""
        return {
            agent_type: cls.create_agent(agent_type, model)
            for agent_type in cls.CAPABILITIES.keys()
        }


# Convenience functions for backward compatibility
def create_agent(agent_type: str, model: Model, **kwargs) -> Agent:
    """Create a specialized agent (backward compatible)."""
    return AgentFactory.create_agent(agent_type, model, **kwargs)


def create_all_agents(model: Model) -> Dict[str, Agent]:
    """Create all specialist agents (backward compatible)."""
    return AgentFactory.create_all_agents(model)

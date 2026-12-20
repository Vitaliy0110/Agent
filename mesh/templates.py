"""Scaffold templates used by `agentmesh init`."""

AGENT_TEMPLATE = '''"""{title} -- an AgentMesh agent. Run: python {filename}"""

from sdk import simple_agent


@simple_agent(
    name="{snake_name}",
    description="Describe what this does -- the mesh uses this text for semantic discovery.",
    input_schema={{"type": "object", "properties": {{"text": {{"type": "string"}}}}}},
    policy="balanced",
)
async def {snake_name}(input_data: dict) -> dict:
    text = input_data.get("text", "")
    return {{"result": f"processed: {{text}}"}}


if __name__ == "__main__":
    {snake_name}.serve()
'''

"""The JSON structures the LLM must return. Pydantic checks types and required fields;
agent/protocol.py then checks that every item is grounded in the transcript."""
from pydantic import BaseModel, Field

NOT_STATED = "not stated"


class SpeakerName(BaseModel):
    speaker: str = Field(description="Label from the transcript, e.g. 'Speaker 2'")
    name: str = Field(description="The name the person used to introduce themselves")
    line_id: str = Field(description="ID of the line where they said their name, e.g. 'L004'")


class SpeakerNames(BaseModel):
    names: list[SpeakerName] = []


class AgendaItem(BaseModel):
    title: str
    discussion: str = Field(description="2-4 sentences: what was said about this item")
    line_ids: list[str] = Field(description="Lines where this item was discussed")


class Decision(BaseModel):
    text: str
    line_id: str
    quote: str = Field(description="Exact words from that line that show the decision")


class ActionItem(BaseModel):
    task: str
    owner: str = Field(description=f"Who will do it, or '{NOT_STATED}'")
    deadline: str = Field(description=f"Deadline in the words used in the meeting, or '{NOT_STATED}'")
    line_id: str
    quote: str = Field(description="Exact words from that line that show the task")


class OpenQuestion(BaseModel):
    question: str
    line_id: str


class Protocol(BaseModel):
    title: str
    language: str = Field(description="Language of the protocol: kk, ru or en")
    participants: list[str]
    agenda: list[AgendaItem]
    decisions: list[Decision]
    action_items: list[ActionItem]
    open_questions: list[OpenQuestion]

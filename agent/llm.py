"""A thin wrapper around the Groq chat API that always asks for JSON
and validates the answer with a Pydantic model."""
import json

from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    pass


class GroqLLM:
    def __init__(self, client, model: str, logger=None):
        self.client = client
        self.model = model
        self.logger = logger

    def chat_json(self, messages: list[dict], schema: type[BaseModel], step: str) -> tuple[BaseModel, str]:
        """Returns (validated object, raw JSON text). Retries once if the JSON is broken."""
        last_error = None
        for attempt in (1, 2):
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content
            usage = getattr(resp, "usage", None)
            if self.logger:
                self.logger.log(
                    "llm_call", step=step, attempt=attempt, model=self.model,
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                )
            try:
                return schema.model_validate(json.loads(raw)), raw
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = e
                if self.logger:
                    self.logger.log("llm_invalid_json", step=step, attempt=attempt, error=str(e)[:500])
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"Your JSON is invalid: {str(e)[:800]}\nReturn corrected JSON only."},
                ]
        raise LLMError(f"LLM did not return valid JSON for step '{step}': {last_error}")

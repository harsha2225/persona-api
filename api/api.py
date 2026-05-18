import dataclasses
import functools
import json
import os
from pathlib import Path
from datetime import datetime
import logging
import re
import sys
import time

import dspy
import openai
from typing import Callable, Optional, List
from dotenv import load_dotenv

import requests
from openai import OpenAI

from api_utils.request_types import (
    BatchInferenceRequest,
    BatchInferenceRequestUserAssistant
)

LOGGER = logging.getLogger(__name__)

load_dotenv()

class API:
    def __init__(self, model_name: str, use_dspy: bool = False):
        self.timeout_secs = 1000
        self.model_name=model_name
        self.use_dspy = use_dspy 
        
        # Streams the llm response to stderr; useful in development/debugging
        # of prompts.
        # self.verbose = os.environ.get("PERSONA_LLM_VERBOSE")
        api_key=os.environ.get("OPENAI_API_KEY", "dummy")
        self.openai_client = OpenAI()
        
        if self.use_dspy:
            self._init_dspy()

    def _init_dspy(self):
        try:
            lm = dspy.LM(model=f"openai/{self.model_name}")
            dspy.configure(lm=lm)
            LOGGER.info(f"DSPy initialized with model: {self.model_name}")
        except Exception as e:
            LOGGER.error(f"Failed to initialize DSPy: {e}. Falling back to standard OpenAI.")
            self.use_dspy = False

    @functools.cached_property
    def base_url(self):
        return os.environ.get("PERSONA_LLM_BASE_URL", "http://localhost:8000/v1")

    @staticmethod
    def _get_server_result(r):
        # Our servers return a dict with an "error" key for server or validation
        # errors.  We *want* to raise an error on the client side.
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(r)
        return r

    def is_openai_compatible(self):
        # Note ollama needs different model names, e.g. mistral-nemo.
        # Other compatible servers, e.g. vllm, use huggingface names.
        return False

    def _openai_prompt(
        self, user: str, system: str | None = None, **kwargs
    ):
        if self.is_openai_compatible():
            # responses api moved max_tokens to max_output_tokens so
            # handle it here for compatibility
            if "max_tokens" in kwargs:
                kwargs["max_output_tokens"] = kwargs.pop("max_tokens")

            response = self.openai_client.responses.create(
                model=self.model_name,
                instructions=system,
                input=user,
                **kwargs,
            )
        return response

    def _dspy_prompt(self, user: str, system: str | None = None, **kwargs):
        """Execute prompt using DSPy."""
        class PromptSignature(dspy.Signature):
            """Process user query with optional system instructions."""
            user_input = dspy.InputField(desc="User's input prompt")
            output = dspy.OutputField(desc="Model's response")
        
        # Create predictor
        predictor = dspy.ChainOfThought(PromptSignature)
        
        # Add system prompt to user input if provided
        full_input = user
        if system:
            full_input = f"System: {system}\n\nUser: {user}"
        
        # Execute prediction
        result = predictor(user_input=full_input)
        
        # Convert DSPy response to OpenAI response structure
        # Matching the structure: response.output[0].content[0].text
        class ContentBlock:
            def __init__(self, text):
                self.text = text
                self.type = "text"
        
        class OutputBlock:
            def __init__(self, content):
                self.content = content
        
        class DSPyResponse:
            def __init__(self, content_text):
                self.output = [OutputBlock([ContentBlock(content_text)])]
                self.choices = [type('obj', (object,), {'message': type('obj', (object,), {'content': content_text})()})]
            
            def model_dump(self):
                return {
                    'output': [{'content': [{'text': self.output[0].content[0].text, 'type': 'text'}]}],
                    'type': 'dspy_response'
                }
        return DSPyResponse(result.output)

    def _save_response_to_json(
        self,
        user: str,
        system: str | None,
        response,
        filename: str | None = None
    ):
        """Save model response to a JSONL file (one entry per line)."""
        if filename is None:
            filename = getattr(self, 'response_log_file', 'model_responses.jsonl')

        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        entry = {
            'timestamp': datetime.now().isoformat(),
            'model': self.model_name,
            'user_prompt': user,
            'system_prompt': system,
            'response': response.model_dump() if hasattr(response, 'model_dump') else str(response),
            'used_dspy': self.use_dspy
        }

        with open(filepath, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    def openai_prompt(
        self, user: str, system: str | None = None, filename: str | None = None, **kwargs
    ):
        max_retries = 3
        backoff_base_seconds = 2
        for attempt in range(1, max_retries + 1):
            try:
                # Choose between DSPy and standard OpenAI based on flag
                if self.use_dspy:
                    response = self._dspy_prompt(user, system=system, **kwargs)
                else:
                    response = self._openai_prompt(user, system=system, **kwargs)
                
                self._save_response_to_json(user, system, response, filename)
                return response
            except openai.APIError as e:
                if attempt == max_retries:
                    LOGGER.error(f"Attempt {attempt} failed: {e}, no more retries")
                    raise
                sleep_time = backoff_base_seconds**attempt
                LOGGER.info(
                    f"Attempt {attempt} failed: {e}. Retrying in {sleep_time}s ..."
                )
                time.sleep(sleep_time)
        raise RuntimeError(f"openai_prompt failed after {max_retries} tries")

    def openai_prompts(
        self,
        user: List[str],
        system: str | None = None,
        filename: str | None = None,
        **kwargs
    ) -> List:
        responses = []
        for user_prompt in user:
            response = self.openai_prompt(
                user = user_prompt, 
                system=system, 
                filename=filename, 
                **kwargs
            )
            responses.append(response)
        return responses

    def openai_user_system_assistant(
        self,
        user: List[str],
        system: str | None = None,
        assistant: List[str] = []
    ) -> str:
        if len(user)-1 != len(assistant):
            raise RuntimeError("number of user, assistant messages mismatch")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if len(assistant) != 0:
            for user_msg, assistant_msg in zip(user[:-1], assistant):
                messages.append({"role": "user", "content": user_msg})
                messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": user[-1]})
        # assmue ollama; if not, change to mistralai/Mistral-Nemo-Instruct-2407
        # should be able to use chatgpt by setting PERSONA_LLM_MODEL and OPENAI_API_KEY
        model = os.environ.get("PERSONA_LLM_MODEL", "Mistral-Nemo-Instruct-2407")
        response = self.openai_client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        full_response = ""
        for chunk in response:
            s = chunk.choices[0].delta.content
            full_response += s
            if self.verbose:
                print(s, end="", flush=True, file=sys.stderr)
        if self.verbose:
            print(file=sys.stderr)
        return full_response

    # mostly for interactive use; consider using the batch apis
    def prompt(self, prompt: str, system: str | None = None, **kwargs) -> str:
        return self.prompts([prompt], system=system, **kwargs)[0]

    def prompts(
        self, prompts: list[str], system: str | None = None, **kwargs
    ) -> list[str]:
        if isinstance(prompts, str):
            raise RuntimeError("prompts should be list[str], not str")
        if self.is_openai_compatible():
            if len(prompts) != 1:
                raise RuntimeError(
                    "openai-compatible backend does not support batched inference"
                )
            result = self.openai_prompt(prompts[0], system=system)
            return [result]

        url = f"{self.base_url}/predict"
        request = BatchInferenceRequest(prompts, system=system, kwargs=kwargs)
        request_data = dataclasses.asdict(request)
        request_json = json.dumps(request_data)
        result = requests.post(url, data=request_json, timeout=self.timeout_secs)
        return self._get_server_result(result.json())

    
    def user_system_assistant(
        self, batch_user: Optional[List[List[str]]], batch_system: Optional[List[str]]=[], batch_assistant: Optional[List[List[str]]]=[[]], **kwargs
    ) -> List[str]:
        # if isinstance(prompts, str):
        #     raise RuntimeError("prompts should be list[str], not str")
        if len(batch_user) != len(batch_assistant):
            raise RuntimeError("Mismatch in batche size of user and assistant")
        if self.is_openai_compatible():
            if len(batch_user) != 1:
                raise RuntimeError(
                    "openai-compatible backend does not support batched inference"
                )
            result = self.openai_user_system_assistant(batch_user[0], batch_system[0], batch_assistant[0])
            return [result]

        url = f"{self.base_url}/predic_user_system_assistant"
        request = BatchInferenceRequestUserAssistant(batch_user, batch_system, batch_assistant, kwargs=kwargs)
        request_data = dataclasses.asdict(request)
        request_json = json.dumps(request_data)
        result = requests.post(url, data=request_json, timeout=self.timeout_secs)
        return self._get_server_result(result.json())
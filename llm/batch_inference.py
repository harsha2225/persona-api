from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import torch
from typing import List, Optional

MAX_MODEL_LEN = 32768
MAX_TOKENS = 32768


class VLLMBatchInference:
    def __init__(self, model_id: str, custom_chat_template: str = None, **kwargs):  # CHANGE 1: Add custom_chat_template parameter
        # See https://github.com/vllm-project/vllm/blob/main/vllm/engine/arg_utils.py#L84
        # for supported kwargs.
        
        # CHANGE 2: Store custom chat template
        self.custom_chat_template = custom_chat_template
        
        if('_lora' in model_id):
            self.enable_lora = True
            model_id = model_id.replace('_lora','')
            self.lora_request = LoRARequest(**kwargs)
            print(f"Enabling LoRA with request: {self.lora_request}")
            kwargs = {}
        else:
            self.enable_lora = False
        if "mistral" in model_id:
            kwargs.update(
                {
                    "tokenizer_mode": "mistral",
                    "load_format": "mistral",
                    "config_format": "mistral",
                    "max_model_len": MAX_MODEL_LEN,
                }
            )
        if "gemma-2" in model_id or "Llama-3.1" in model_id or 'Qwen3' in model_id:
            kwargs.update(
                {
                    "dtype": torch.bfloat16,
                    # "tensor_parallel_size": 2,  # To store multiple GPUs
                    # "quantization": "bitsandbytes", # 4-bit quantization method
                    # "load_format": "bitsandbytes",
                    # "max_model_len": 4096,
                    # "enable_chunked_prefill": True,
                    # "enforce_eager": True,
                    # "model_kwargs": {    # <<== NEST IT HERE
                    #     "attention_backend": "triton",
                    # },
                    # "disable_custom_kernels": True,
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                    # "gpu-memory-utilization": 0.9
                }
            )
        if "gemma-3" in model_id:
            kwargs.update(
                {
                    # "dtype": torch.bfloat16,
                    "tensor_parallel_size": 2,  # To store multiple GPUs
                    # "quantization": "bitsandbytes", # 4-bit quantization method
                    # "load_format": "bitsandbytes",
                    # "max_model_len": 4096,
                    # "enable_chunked_prefill": True,
                    # "enforce_eager": True,
                    # "model_kwargs": {    # <<== NEST IT HERE
                    #     "attention_backend": "triton",
                    # },
                    # "disable_custom_kernels": True,
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                    # "gpu_memory_utilization": 0.9
                }
            )
        if 'OLMo-2' in model_id:
            kwargs.update(
                {
                    "dtype": torch.bfloat16,
                    "quantization": "bitsandbytes",
                    "load_format": "bitsandbytes",
                    "trust_remote_code":True,
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                }
            )
        # if "gemma-3" in model_id or "Llama-3.3" in model_id:
        if "Llama-3.3" in model_id:
            kwargs.update(
                {
                    "dtype": torch.bfloat16,
                    "quantization": "bitsandbytes",
                    "load_format": "bitsandbytes",
                    "tensor_parallel_size": 2,
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                    "max_model_len": 109440,
                }
            )
        if "Llama-3-8B" in model_id:
            kwargs.update(
                {
                    "dtype": torch.bfloat16,
                    # "quantization": "bitsandbytes",
                    # "load_format": "bitsandbytes",
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                }
            )
        if "Llama-3.1-70B" in model_id:
            kwargs.update(
                {
                    "dtype": 'float16',
                    "quantization": "bitsandbytes",
                    "load_format": "bitsandbytes",
                    "tensor_parallel_size": 2,
                    # "tensor_parallel_size": 4,
                    "max_model_len": 10000, 
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                }
            )
        if "Llama3-70B" in model_id:
            kwargs.update(
                {
                    "dtype": torch.bfloat16,
                    # "quantization": "bitsandbytes",
                    # "load_format": "bitsandbytes",
                    "tensor_parallel_size": 4,
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                }
            )
        if "Qwen2.5-14B" in model_id:
            kwargs.update(
                {
                    # "max_model_len": 180848, 
                    # "quantization" : 'fp8', 
                    # "dtype" : torch.bfloat16,
                    # "max_num_batched_tokens": 131072,
                    # "enable_chunked_prefill": True,
                    # "enforce_eager": True,
                    "tensor_parallel_size": 2,
                    # "max_tokens": 73376
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                }
            )
        if "Qwen2.5-32B" in model_id:
            kwargs.update(
                {
                    "tensor_parallel_size": 2,
                    # "max_model_len": 4096,       # cap context to free KV cache memory for larger batches
                    # "gpu_memory_utilization": 0.92,
                }
            )
        if "DeepSeek" in model_id:
            kwargs.update(
                {
                    "max_model_len": 43376,
                    "dtype": torch.bfloat16,
                    "tensor_parallel_size": 2,
                    # "load_format": "mistral",
                    # "config_format": "mistral",
                }
            )

        if self.enable_lora:
            kwargs.update(
                {
                    "enable_lora": True,   # use underscore, not hyphen
                    # "max_loras": 1,
                    "max_lora_rank": 32,
                }
            )            

        print(kwargs)
        
        # if "max_model_len" not in kwargs and False:
        #     # For "mistralai/Mistral-Nemo-Instruct-2407", if unset, we get
        #     #
        #     # ValueError: The model's max seq len (128000) is larger
        #     # than the maximum number of tokens that can be stored in
        #     # KV cache (121888).  Try increasing
        #     # `gpu_memory_utilization` or decreasing `max_model_len`
        #     # when initializing the engine.
        #     #
        #     # If set to 121887, we get CUDA out of memory.
        #     #
        #     # It's supposed to be the max content length, i.e. the
        #     # size of the input.  But in chat context, it looks like
        #     # it also limits the output as well.
        #     kwargs["max_model_len"] = MAX_MODEL_LEN
        # print(f"VLLMBatchInference: model_id={model_id}, kwargs={kwargs}")
        self.llm = LLM(
            model=model_id,
            **kwargs,
        )

    def prompt(
        self, prompts: list[str], system: str | None = None, **kwargs
    ) -> list[str]:
        # See https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py#L87
        # for supported kwargs.
        if isinstance(prompts, str):
            raise RuntimeError("prompts should be list[str], not str")
        batch = []
        for prompt in prompts:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            batch.append(messages)
        if "max_tokens" not in kwargs:
            kwargs["max_tokens"] = MAX_TOKENS
        sampling_params = SamplingParams(**kwargs)
        
        # CHANGE 3: Pass chat_template to llm.chat() if provided
        chat_kwargs = {}
        if self.custom_chat_template:
            chat_kwargs['chat_template'] = self.custom_chat_template
        
        if self.enable_lora:
            results = self.llm.chat(batch, sampling_params, lora_request=self.lora_request, **chat_kwargs)
        else:
            results = self.llm.chat(batch, sampling_params, **chat_kwargs)
        return [r.outputs[0].text for r in results]

    def user_system_assistant(
        self, batch_user: Optional[List[List[str]]], batch_system: Optional[List[str]]=[], batch_assistant: Optional[List[List[str]]]=[[]], **kwargs
    ) -> list[str]:
        # See https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py#L87
        # for supported kwargs.
        if len(batch_user) != len(batch_assistant):
            raise RuntimeError("Mismatch in batche size of user and assistant")
        batch = []
        for user, system, assistant in zip(batch_user, batch_system, batch_assistant):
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
            batch.append(messages)
    
        sampling_params = SamplingParams(**kwargs)
        # print(sampling_params)
        # chat_template= "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"
        # sampling_params = SamplingParams(temperature=1, top_p=0.9, top_k=50, max_tokens=512)
        
        # CHANGE 4: Pass chat_template to llm.chat() if provided
        chat_kwargs = {}
        if self.custom_chat_template:
            chat_kwargs['chat_template'] = self.custom_chat_template
        
        if self.enable_lora:
            results = self.llm.chat(batch, sampling_params, lora_request=self.lora_request, **chat_kwargs)
        else:
            results = self.llm.chat(batch, sampling_params, **chat_kwargs)

        if 'max_model_len' in kwargs:
            for r in results:
                if len(r.outputs[0].token_ids) + len(r.prompt_token_ids) > kwargs['max_model_len']:
                    raise RuntimeError("token length exceeded")
        return [r.outputs[0].text for r in results]
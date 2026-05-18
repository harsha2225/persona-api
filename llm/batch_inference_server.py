# uvicorn server for batch inference
#
# To start this server:
#   uvicorn llm.batch_inference_server:app --host 0.0.0.0 --port 8997

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api_utils.common import init_logging
from api_utils.request_types import BatchInferenceRequest, BatchInferenceRequestUserAssistant
from llm.batch_inference import VLLMBatchInference

LOGGER = logging.getLogger(__name__)


def create_app(model_id: str = "google/gemma-2-27b-it", **kwargs):
    init_logging(None, "INFO", log_peak_mem=True)
    app = FastAPI(title="batch inference server")
    vllm = VLLMBatchInference(model_id, **kwargs)

    @app.post("/predic_user_system_assistant")
    async def predict_user_system_assistant(request: BatchInferenceRequestUserAssistant) -> list[str]:
        LOGGER.info(f"request: {request}")
        return vllm.user_system_assistant(request.batch_user, request.batch_system, request.batch_assistant, **request.kwargs)

    @app.post("/predict")
    async def predict(request: BatchInferenceRequest) -> list[str]:
        LOGGER.info(f"request: {request}")
        return vllm.prompt(request.prompts, system=request.system, **request.kwargs)

    @app.exception_handler(Exception)
    async def handler_errors(_: Request, e: Exception):
        LOGGER.exception(e)
        msg = f"{type(e).__name__}: {e}. See server log for details."
        return JSONResponse(
            status_code=500,
            content={"error": msg},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, e: RequestValidationError):
        LOGGER.exception(e)
        msg = f"{type(e).__name__}: {e}. See server log for details.xxxx"
        return JSONResponse(
            status_code=400,
            content={"error": msg},
        )

    return app

def create_app_mistral():
    return create_app(model_id="mistralai/Mistral-Nemo-Instruct-2407")

def create_app_gemma_2():
    # return create_app(model_id="google/gemma-2-27b-it")
    return create_app(model_id="/home/harshava/.cache/huggingface/hub/models--google--gemma-2-27b-it/snapshots/aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0")

def create_app_llama_3_1_8():
    return create_app(model_id="meta-llama/Llama-3.1-8B-Instruct")
 
def create_app_llama_3_1_8_finetuned():
    return create_app(model_id="/project2/swabhas_1716/Meta-Llama-3-8B-Instruct_wp_fine_tuned/final_model")

def create_app_llama_3_1_8_dpo():
    return create_app(model_id="/project2/swabhas_1716/Meta-Llama-3-8B-Instruct-dpo/checkpoint-500")

def create_app_llama_3_1_8_sft_5():
    return create_app(model_id="/project2/swabhas_1716/_sft/Meta-Llama-3-8B-1000")

def create_app_llama_3_1_70():
    return create_app(model_id="meta-llama/Llama-3.1-70B-Instruct")

def create_app_llama_3_3_70():
    return create_app(model_id="meta-llama/Llama-3.3-70B-Instruct")

def create_app_llama_3_70():
    return create_app(model_id="/home/shared/Llama3-70B-Instruct")

def create_app_llama_3_8():
    return create_app(model_id="meta-llama/Meta-Llama-3-8B-Instruct")

def create_app_olmo_2_13b():
    return create_app(model_id="allenai/OLMo-2-1124-13B-Instruct")

def create_app_olmo_2_7b():
    return create_app(model_id="allenai/OLMo-2-1124-7B-Instruct")

def create_app_qwen():
    # return create_app(model_id="Qwen/Qwen2.5-14B-Instruct-1M")
    return create_app(model_id="/home/harshava/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-1M/snapshots/620fad32de7bdd2293b3d99b39eba2fe63e97438")

def create_app_deepseek():
    return create_app(model_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")

def create_app_gemma_3():
    return create_app(model_id="google/gemma-3-27b-it")

def create_app_qwen_2_5_14():
    return create_app(model_id="Qwen/Qwen2.5-14B-Instruct")

def create_app_qwen_2_5_32():
    return create_app(model_id="Qwen/Qwen2.5-32B-Instruct")

def create_app_llama_3_1_8_base():
    chat_template = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = message['content'] | trim + '\n\n' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}"
    return create_app(model_id="meta-llama/Meta-Llama-3-8B",custom_chat_template = chat_template)

def create_app_llama_3_1_8_sft_1():
    return create_app(model_id="meta-llama/Meta-Llama-3-8B-Instruct")

def create_app_llama_3_1_8_sft_2():
    return create_app(model_id="/project2/swabhas_1716/sft/trl_model_name_Meta-Llama-3-8B-Instruct_lr_5.0e-5_epochs_5_warmup_ratio_0.1_gradient_accumulation_steps_8_batch_size_2_sample_data_wp_system_message")

def create_app_llama_3_1_8_sft_3():
    return create_app(model_id="/project2/swabhas_1716/sft/trl_model_name_Meta-Llama-3-8B-Instruct_lr_5.0e-6_epochs_3_warmup_ratio_0.1_gradient_accumulation_steps_8_batch_size_2")

def create_app_llama_3_1_8_sft_4():
    return create_app(model_id="/project2/swabhas_1716/sft/trl_model_name_Meta-Llama-3-8B-Instruct_lr_1.0e-5_epochs_3_warmup_ratio_0.1_gradient_accumulation_steps_8_batch_size_2")

def create_app_llama_3_1_8_sft_5():
    return create_app(model_id="/project2/swabhas_1716/sft/trl_model_name_Meta-Llama-3-8B-Instruct_lr_5.0e-5_epochs_5_warmup_ratio_0.1_gradient_accumulation_steps_8_batch_size_2_sample_data_wp_system_message/checkpoint-500")

def create_app_llama_3_8_sft_instruct_lora():
    model_id="meta-llama/Meta-Llama-3-8B-Instruct"
    kwargs = {
            "base_model_name": model_id,
            "lora_name": "sft_lora",
            "lora_int_id": 1,
            "lora_path": "/project2/swabhas_1716/Meta-Llama-3-8B-Instruct_sft_lora/{wandb_run_name}",
            }
    return create_app(model_id=model_id + "_lora", **kwargs)

def create_app_llama_3_8_dpo_instruct_lora():
    model_id="meta-llama/Meta-Llama-3-8B-Instruct"
    kwargs = {
            "base_model_name": model_id,
            "lora_name": "dpo_lora",
            "lora_int_id": 1,
            "lora_path": "/project2/swabhas_1716/Meta-Llama-3-8B-Instruct-dpo/lr_3.0e-6_epochs_3_beta_0.3_max_grad_norm_1.0_filename_all_filtered_lora_32_16",
            }
    return create_app(model_id=model_id + "_lora", **kwargs)

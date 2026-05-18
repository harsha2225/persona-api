#!/bin/bash
#SBATCH --account=swabhas_1625    
#SBATCH --partition=nlp_hiprio
#SBATCH --time=1-10:00:00                  
#SBATCH --mem=64GB                        
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2                
#SBATCH --gpus-per-task=2
#SBATCH --job-name=inference_server      
#SBATCH --output=logs/%x/%j.out
#SBATCH --error=logs/%x/%j.err

source ~/anaconda3/etc/profile.d/conda.sh
conda activate nyc-connections
module load conda
cd /home1/harshava/projects/persona-api
export PYTHONPATH=$(pwd)
export HF_HOME=/project2/swabhas_1716/hf_home
export VLLM_USE_FLASH_ATTENTION=1

# uvicorn --factory llm.batch_inference_server:create_app_qwen --host 0.0.0.0 --port 8805
# # uvicorn --factory llm.batch_inference_server:create_app_llama_3_1_8 --host 0.0.0.0 --port 8808
# # uvicorn --factory llm.batch_inference_server:create_app_olmo_2_13b --host 0.0.0.0 --port 8808
# uvicorn --factory llm.batch_inference_server:create_app_gemma_2 --host 0.0.0.0 --port 8808

# CUDA_VISIBLE_DEVICES=2,3 uvicorn --factory llm.batch_inference_server:create_app_qwen --host 0.0.0.0 --port 8808




# uvicorn --factory llm.batch_inference_server:create_app_llama_3_70 --host 0.0.0.0 --port 8805

# uvicorn --factory llm.batch_inference_server:create_app_llama_3_1_70 --host 0.0.0.0 --port 8809

# uvicorn --factory llm.batch_inference_server:create_app_llama_3_1_8_sft_2 --host 0.0.0.0 --port 8808

# uvicorn --factory llm.batch_inference_server:create_app_llama_3_1_8_sft_ --host 0.0.0.0 --port 8806

# uvicorn --factory llm.batch_inference_server:create_app_qwen_2_5_14 --host 0.0.0.0 --port 8807

# uvicorn --factory llm.batch_inference_server:create_app_gemma_3 --host 0.0.0.0 --port 8801    # 06-02

# uvicorn --factory llm.batch_inference_server:create_app_qwen_2_5_32 --host 0.0.0.0 --port 8802  # 05-01

uvicorn --factory llm.batch_inference_server:create_app_deepseek --host 0.0.0.0 --port 8803     # 

# uvicorn --factory llm.batch_inference_server:create_app_llama_3_3_70 --host 0.0.0.0 --port 8804   # c05-04

# --job-name=q_2_5_14
# --job-name=q_2_5_32
# --job-name=l_3_70
# c05-01    02
# c05-02    03
# c06-01    04
# c05-03    06
from model_utility import (
    get_model_architecture,
    get_model_num_params,
    get_use_liger,
    disable_flash_attention,
    get_data_size,
    get_gpu_count,
)
from copy import deepcopy
from lrs_lookup import get_instruct_lr
import json
# 'adamw_torch', 'adamw_torch_fused', 'adamw_torch_xla', 
# 'adamw_torch_npu_fused', 'adamw_apex_fused', 'adafactor', 'adamw_anyprecision', 
# 'adamw_torch_4bit', 'adamw_torch_8bit', 'ademamix', 'sgd', 'adagrad', 'adamw_bnb_8bit', 
# 'adamw_8bit', 'ademamix_8bit', 'lion_8bit', 'lion_32bit', 'paged_adamw_32bit', 'paged_adamw_8bit', 
# 'paged_ademamix_32bit', 'paged_ademamix_8bit', 'paged_lion_32bit', 'paged_lion_8bit', 
# 'rmsprop', 'rmsprop_bnb', 'rmsprop_bnb_8bit', 'rmsprop_bnb_32bit', 'galore_adamw', 
# 'galore_adamw_8bit', 'galore_adafactor', 'galore_adamw_layerwise', 'galore_adamw_8bit_layerwise', 
# 'galore_adafactor_layerwise', 'lomo', 'adalomo', 'grokadamw', 'schedule_free_radam', 
# 'schedule_free_adamw', 'schedule_free_sgd', 'apollo_adamw', 'apollo_adamw_layerwise'

OPTIMIZER_CONFIGS = {
    "paged_adamw_8bit": {
        "optimizer": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 35,
        "weight_decay": 0.1,
    },
    "adamw_torch_fused": {
        "optimizer": "adamw_torch_fused",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 35,
        "weight_decay": 0.1,
    },
    "ademamix": {
        "optimizer": "ademamix",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 50,
        "weight_decay": 0.1,
    },
    "paged_ademamix_8bit": {
        "optimizer": "paged_ademamix_8bit",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 50,
        "weight_decay": 0.1,
    },
    "lion_8bit": {
        "optimizer": "lion_8bit",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 35,
        "weight_decay": 0.2,
    },
    "paged_lion_8bit": {
        "optimizer": "paged_lion_8bit",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 35,
        "weight_decay": 0.2,
    },
}

def get_optimizer_info(optimizer_name: str) -> dict:
    if optimizer_name not in OPTIMIZER_CONFIGS:
        print(f"Optimizer {optimizer_name} not found, defaulting to paged_adamw_8bit")
        return OPTIMIZER_CONFIGS["paged_adamw_8bit"]
    return OPTIMIZER_CONFIGS[optimizer_name]

FIXED_BS_CONFIG = {
    "EleutherAI/gpt-neo-1.3B": {"batch_size": 36},
    "EleutherAI/gpt-neo-125m": {"batch_size": 48},
    "bigscience/bloom-560m": {"batch_size": 10},
    "facebook/opt-1.3b" : {"batch_size": 38},
    "facebook/opt-350m": {"batch_size": 36},
    "facebook/opt-125m": {"batch_size": 48},
}

INSTRUCT_CONFIG = {
    "0_1_b": {
        "lr": 0.0001,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 64,
        "use_lora": False
    },
    "1_2_b": {
        "lr": 0.0001,
        "distributed": "ddp",
        "gpu_count": 1,
        "use_lora": True,
        "batch_size": 64,
    },
    "2_4_b": {
        "lr": 7.5e-5,
        "distributed": "ddp",
        "gpu_count": 1,
        "use_lora": True,
        "batch_size": 42,
    },
    "4_5_b": {
        "lr": 7e-5,
        "distributed": "ddp",
        "gpu_count": 2,
        "use_lora": True,
        "batch_size": 32,
    },
    "5_9_b": {
        "lr": 3.5e-5,
        "distributed": "ddp",
        "gpu_count": 2,
        "use_lora": True,
        "batch_size": 24,
    },
    "9_12_b": {
        "lr": 1e-4,
        "distributed": "ddp",
        "gpu_count": 2,
        "use_lora": True,
        "batch_size": 32,
    },
    "12_15_b": {
        "lr": 1e-4,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 28,
    },
    "15_40_b": {
        "lr": 8e-5,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 16,
    },
    "40_80_b": {
        "lr": 8e-5,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 8,
    }        
}

for key in INSTRUCT_CONFIG:
    INSTRUCT_CONFIG[key]["label"] = key
    

def get_instruct_config(param_nums: int) -> dict:
    result = {
            "lr": 4e-5,
            "distributed": "ds",
            "gpu_count": 8,
            "batch_size": 6,
            "use_lora": True
        }
    if param_nums < 1_000_000_000:
        result = INSTRUCT_CONFIG["0_1_b"]
    elif param_nums < 2_000_000_000:
        result = INSTRUCT_CONFIG["1_2_b"]
    elif param_nums < 4_000_000_000:
        result = INSTRUCT_CONFIG["2_4_b"]
    elif param_nums < 5_000_000_000:
        result = INSTRUCT_CONFIG["4_5_b"]
    elif param_nums < 9_000_000_000:
        result = INSTRUCT_CONFIG["5_9_b"]
    elif param_nums < 12_000_000_000:
        result = INSTRUCT_CONFIG["9_12_b"]
    elif param_nums < 15_000_000_000:  
        result = INSTRUCT_CONFIG["12_15_b"]
    elif param_nums < 35_000_000_000:
        result = INSTRUCT_CONFIG["15_40_b"]
    elif param_nums < 80_000_000_000:
        result = INSTRUCT_CONFIG["40_80_b"]
    else:
        print(f"Model size {param_nums} is not supported")
    result = deepcopy(result)
    if param_nums < 9_000_000_000 and param_nums > 8_000_000_000:
        result["batch_size"] = int(2 * result["batch_size"] / 3)
    return result


def get_run_cmd(config: dict, gpu_nums: int):
    required_keys = [
        "epoch_num",
        "batch_size",
        "learning_rate",
        "min_lr_rate",
        "use_liger",
        "optimizer",
        "use_lora",
        "packing",
        "disable_fa",
        "lr_scheduler_type",
        "lr_scheduler_kwargs",
        "warmup_steps",
        "weight_decay",
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key {key} not found in config")

    gpu_nums = get_gpu_count()
    start_cmd = "python"
    run_type = config["distributed"]
    if gpu_nums > 1 and run_type == "ddp":
        start_cmd = f"torchrun --nproc_per_node={gpu_nums}"
    elif run_type == "ds":
        start_cmd = f"deepspeed"

    template = (
        start_cmd
        + """ train_instruct.py \
    --bf16 True \
    --request_path {request_path} \
    --report_to wandb \
    --output_dir {output_dir} \
    --num_train_epochs {epoch_num} \
    --per_device_train_batch_size {batch_size} \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps {gradient_accumulation_steps} \
    --eval_accumulation_steps 1 \
    --auto_find_batch_size True \
    --load_best_model_at_end True \
    --eval_strategy epoch \
    --save_strategy epoch \
    --logging_steps 5 \
    --learning_rate {learning_rate} \
    --weight_decay {weight_decay} \
    --warmup_steps {warmup_steps} \
    --lr_scheduler_type {lr_scheduler_type} \
    --lr_scheduler_kwargs "{lr_scheduler_kwargs}" \
    --tf32 True \
    --gradient_checkpointing {gradient_checkpointing} \
    --optim {optimizer} \
    --use_liger {use_liger} \
    --packing {packing} --disable_fa {disable_fa}"""
    )
    
    if run_type == "ds":
        template = template + """ --deepspeed ds_config/zero3.json"""

    if config["use_lora"]:
        template = template + """ --use_lora True"""

    for key, value in config.items():
        if key == "lr_scheduler_kwargs":
             value = json.dumps(value).replace('"', '\\"')
        template = template.replace("{" + key + "}", str(value))

    if config.get("use_attn_implementation", ""):
        use_attn_implementation = config["use_attn_implementation"]
        template = (
            template + f""" --use_attn_implementation {use_attn_implementation}"""
        )

    if config.get("optim_target_modules"):
        modules = " ".join(config["optim_target_modules"])
        template = template + f" --optim_target_modules {modules}"

    if config.get("enable_hpo"):
        template = template + f" --enable_hpo True --n_trials {config.get('n_trials', 5)} --hpo_max_steps {config.get('hpo_max_steps', 10)}"

    return template


def get_training_json(train_info: dict) -> dict:
    model_name = train_info["model_name"]
    model_path = train_info["model_path"]
    model_architecture = get_model_architecture(model_path)
    param_nums = get_model_num_params(model_name, model_path)
    config = get_instruct_config(param_nums)

    # Get optimizer type from config
    optimizer_type = train_info.get("optimizer_type", "lion_8bit")
    
    # Auto-switch to paged version for very large models (>35B params)
    if param_nums > 35_000_000_000:
        if optimizer_type == "adamw_torch_fused":
            optimizer_type = "paged_adamw_8bit"
        elif optimizer_type == "ademamix":
            optimizer_type = "paged_ademamix_8bit"
        elif optimizer_type == "lion_8bit":
            optimizer_type = "paged_lion_8bit"
        else: 
            optimizer_type = "adamw_torch_fused"
    opt_config = get_optimizer_info(optimizer_type)

    enable_hpo = train_info.get("enable_hpo", True)
    if enable_hpo:
        run_type = config.get("distributed", "ddp")
        if run_type != "ddp":
            print(f"WARNING: HPO enabled but distributed mode is {run_type}. HPO requires DDP. Disabling HPO.", flush=True)
            enable_hpo = False

    run_config = {
        "epoch_num": 3,
        "batch_size": config["batch_size"],
        "learning_rate": config["lr"],
        "min_lr_rate": 0.15,
        "use_liger": get_use_liger(model_architecture),
        "optimizer": opt_config["optimizer"],
        "optim_target_modules": opt_config.get("optim_target_modules", []),
        "lr_scheduler_type": opt_config["lr_scheduler_type"],
        "lr_scheduler_kwargs": opt_config["lr_scheduler_kwargs"],
        "warmup_steps": opt_config["warmup_steps"],
        "weight_decay": opt_config["weight_decay"],
        "use_lora": config.get("use_lora", False),
        "disable_fa": disable_flash_attention(model_architecture, model_name),
        "packing": "True",
        "gpu_nums": config["gpu_count"],
        "output_dir": train_info["output_dir"],
        "request_path": train_info["request_path"],
        "distributed": config.get("distributed", "ddp"),
        "gradient_checkpointing": "True",
        "gradient_accumulation_steps": 4,
        "enable_hpo": enable_hpo,
        "n_trials": train_info.get("n_trials", 5),
        "hpo_max_steps": train_info.get("hpo_max_steps", 10),
        "use_attn_implementation": "kernels-community/vllm-flash-attn3" if train_info.get("is_openai", False) else ""
    }
    
    # there are models that do not support packing, so we need to check if the model supports packing
    if run_config["disable_fa"] == "True" or model_architecture.strip().lower() in ["optforcausallm"]:
        run_config["packing"] = "False"
    
    # data_size = get_data_size(train_info["request_path"])
    
    # if run_config["disable_fa"]: # if FA is not usable
    #     run_config["batch_size"] = run_config["batch_size"] * 2

    if model_name in FIXED_BS_CONFIG:
        run_config["batch_size"] = FIXED_BS_CONFIG[model_name]["batch_size"]
    
    if model_architecture.strip().lower() in [
        "gptneoxforcausallm",
        "gptjforcausallm",
        "phiforcausallm",
        "falconforcausallm",
    ]:
        run_config["batch_size"] = int(run_config["batch_size"] // 2)
        if model_name == "EleutherAI/pythia-160m":  # reduce more
            run_config["batch_size"] = int(run_config["batch_size"] / 1.5)
        elif "pythia" in model_name.lower():
            run_config["batch_size"] = int(run_config["batch_size"] / 1.8)
    
    if (
        model_name in ["microsoft/phi-2", "microsoft/phi-1_5"]
    ): 
        run_config["batch_size"] = int(run_config["batch_size"] / 4)
    
    if "bloom-560m" in model_name or "bloomz-560m" in model_name:
        run_config["batch_size"] = 8
    
    if model_name == "mistralai/Mistral-7B-v0.1":
        run_config["batch_size"] = int(3 * run_config["batch_size"] / 4)
    
    if "falcon" in model_name.lower():
        run_config["batch_size"] = int(run_config["batch_size"] / 2)
    
    data_per_step = run_config["batch_size"] * run_config["gpu_nums"]
    if data_per_step >= 64:
        run_config["gradient_accumulation_steps"] = 1
    else:
        run_config["gradient_accumulation_steps"] = int(64 / data_per_step)
    
    if model_architecture.strip().lower() in ["gptossforcausallm"]:
        run_config["use_lora"] = False # currently, gptoss does not support lora
    
    if train_info["find_lk_lr"]:
        # get lr from lrs_lookup.py
        lr = get_instruct_lr(model_name)
        if lr is not None:
            print(f"Using lr from lk: {lr}", flush=True)
            run_config["learning_rate"] = lr
        else:
            print(f"Using lr from config: {run_config['learning_rate']}", flush=True)
    
    run_config["learning_rate"] *= train_info["reg_ratio"]
    run_cmd = get_run_cmd(run_config, run_config["gpu_nums"])
    train_request = deepcopy(train_info)
    train_request["save_before_remaining_time"] = 3
    train_request["adjust_batch_size"] = False
    train_request["periodic_save_steps"] = 100
    
    if param_nums < 1_000_000_000:
        train_request["min_steps"] = max(int(train_info["hours_to_complete"] * 100), train_request["min_steps"])
    
    elif param_nums < 9_000_000_000:
        train_request["min_steps"] = max(int(train_info["hours_to_complete"] * 70), train_request["min_steps"])
    
    return {
        "train_request": train_request,
        "run_cmd": run_cmd
    }

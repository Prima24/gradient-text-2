from model_utility import get_model_architecture, get_model_num_params, get_use_liger, disable_flash_attention, get_gradient_checkpointing, get_gpu_count
from copy import deepcopy
from lrs_lookup import get_dpo_lr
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
    "adamw_torch_fused": {
        "optimizer": "adamw_torch_fused",
        "lr_scheduler_type": "cosine_with_min_lr",
        "lr_scheduler_kwargs": {"min_lr_rate": 0.1},
        "warmup_steps": 35,
        "weight_decay": 0.1,
    },
    "paged_adamw_8bit": {
        "optimizer": "paged_adamw_8bit",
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


DPO_CONFIG = {
    "0_1_b": {
        "lr": 1.35e-5,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 16,
    },
    "1_2_b": {
        "lr": 8.7e-6,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 12,
    },
    "2_4_b": {
        "lr": 6.5e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 12,
        "use_lora": True
    },
    "4_5_b": {
        "lr": 6.25e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "batch_size": 12,
        "use_lora": True
    },
    "5_9_b": {
        "lr": 7.5e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "batch_size": 8,
        "use_lora": True
    },
    "9_12_b": {
        "lr": 5e-6,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 32,
        "gradient_checkpointing": False
    },
    "12_14_b": {
        "lr": 8.5e-6,
        "distributed": "ds",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 24,
        "gradient_checkpointing": False
    },
    "14_15_b": {
        "lr": 8.5e-6,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 18,
        "gradient_checkpointing": False
    },
    "15_40_b": {
        "lr": 8e-6,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 16,
        "gradient_checkpointing": False
    },
    "40_80_b": {
        "lr": 8e-6,
        "distributed": "ds",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 8,
        "gradient_checkpointing": False
    }        
}

for key in DPO_CONFIG:
    DPO_CONFIG[key]["label"] = key
    

def get_config(param_nums: int) -> dict:
    result = None
    if param_nums < 1_000_000_000:
        result = DPO_CONFIG["0_1_b"]
    elif param_nums < 2_000_000_000:
        result = DPO_CONFIG["1_2_b"]
    elif param_nums < 4_000_000_000:
        result = DPO_CONFIG["2_4_b"]
    elif param_nums < 5_000_000_000:
        result = DPO_CONFIG["4_5_b"]
    elif param_nums < 9_000_000_000:
        result = DPO_CONFIG["5_9_b"]
    elif param_nums < 12_000_000_000:
        result = DPO_CONFIG["9_12_b"]
    elif param_nums < 14_000_000_000:
        result = DPO_CONFIG["12_14_b"]
    elif param_nums < 15_000_000_000:  
        result = DPO_CONFIG["14_15_b"]
    elif param_nums < 35_000_000_000:
        result = DPO_CONFIG["15_40_b"]
    elif param_nums < 80_000_000_000:
        result = DPO_CONFIG["40_80_b"]
    else:
        print(f"Model size {param_nums} is not supported", flush=True)
        result = {
            "lr": 4e-5,
            "distributed": "ds",
            "gpu_count": 8,
            "batch_size": 6,
            "use_lora": True
        }
    if param_nums < 4_000_000_000 and param_nums > 1_330_000_000:
        result["gpu_count"] = 2
    if param_nums > 13_330_000_000: # 8 GPUs for 13.3B
        result["gpu_count"] = 8
    return result


def get_run_cmd(config: dict, gpu_nums: int):
    required_keys = [
        "epoch_num",
        "batch_size",
        "learning_rate",
        "min_lr_rate",
        "use_liger",
        "optimizer",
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
    run_type = config.get("distributed", "ddp")
    if gpu_nums > 1 and run_type == "ddp":
        start_cmd = f"torchrun --nproc_per_node={gpu_nums}"
    elif run_type == "ds":
        start_cmd = f"deepspeed"

    template = (
        start_cmd
        + """ train_dpo.py \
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
    --use_liger {use_liger} --disable_fa {disable_fa}"""
    )

    if config.get("enable_hpo"):
        template = template + f" --enable_hpo True --n_trials {config.get('n_trials', 5)} --hpo_max_steps {config.get('hpo_max_steps', 10)}"

    if config.get("use_lora", False):
        # Optimal LoRA config for DPO (research-backed):
        # r=32, alpha=64 (2x ratio), dropout=0.05
        # Prevents catastrophic forgetting in preference alignment
        template += (
            " --use_peft --lora_r 128 --lora_alpha 256 --lora_dropout 0.05 --lora_target_modules all-linear"
        )

    if run_type == "ds":
        template = template + """ --deepspeed ds_config/zero3.json"""

    for key, value in config.items():
        if key == "lr_scheduler_kwargs":
             value = json.dumps(value).replace('"', '\\"')
        template = template.replace("{" + key + "}", str(value))
    
    if config.get("optim_target_modules"):
        modules = " ".join(config["optim_target_modules"])
        template = template + f" --optim_target_modules {modules}"

    if config.get("use_attn_implementation", ""):
        use_attn_implementation = config["use_attn_implementation"]
        template = template + f""" --use_attn_implementation {use_attn_implementation}"""
        
    return template


def get_training_json(train_info: dict) -> dict:
    model_name = train_info["model_name"]
    model_path = train_info["model_path"]
    model_architecture = get_model_architecture(model_path)
    param_nums = get_model_num_params(model_name, model_path)
    config = get_config(param_nums)
    
    optimizer_type = train_info.get("optimizer_type", "ademamix")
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
        "gpu_nums": config["gpu_count"],
        "output_dir": train_info["output_dir"],
        "request_path": train_info["request_path"],
        "distributed": config.get("distributed", "ddp"),
        "gradient_checkpointing": get_gradient_checkpointing(model_name),
        "gradient_accumulation_steps": 1,
        "use_attn_implementation": "kernels-community/vllm-flash-attn3" if train_info.get("is_openai", False) else ""
    }
    
    enable_hpo = train_info.get("enable_hpo", True)
    if enable_hpo and run_config["distributed"] != "ddp":
        print("Warning: HPO requires DDP (distributed data parallel). Disabling HPO.", flush=True)
        enable_hpo = False
        
    run_config.update({
        "enable_hpo": enable_hpo,
        "n_trials": train_info.get("n_trials", 5),
        "hpo_max_steps": train_info.get("hpo_max_steps", 10),
    })

    
    if not config.get("gradient_checkpointing", True):
        run_config["gradient_checkpointing"] = False
    
    total_batch_size = run_config["batch_size"] * run_config["gpu_nums"]
    if total_batch_size < 64:
        run_config["gradient_accumulation_steps"] = min(4, int(64 / total_batch_size))
    
    if train_info["find_lk_lr"]:
        # get lr from lrs_lookup.py
        lr = get_dpo_lr(model_name)
        if lr is not None:
            print(f"Using lr from lk: {lr}", flush=True)
            run_config["learning_rate"] = lr
        else:
            print(f"Using lr from config: {run_config['learning_rate']}", flush=True)
    
    run_config["learning_rate"] *= train_info["reg_ratio"]
    run_cmd = get_run_cmd(run_config, run_config["gpu_nums"])
    if run_config["disable_fa"] == "False":
        run_cmd = run_cmd + " --padding_free True"
    train_request = deepcopy(train_info)
    train_request["save_before_remaining_time"] = 3
    train_request["min_steps"] = 100
    train_request["adjust_batch_size"] = False
    train_request["periodic_save_steps"] = 100
    
    return {
        "train_request": train_request,
        "run_cmd": run_cmd
    }

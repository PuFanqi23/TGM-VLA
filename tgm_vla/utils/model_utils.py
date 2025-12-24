import logging
from pathlib import Path
import yaml
import torch
from typing import List, Dict, Optional
from difflib import get_close_matches
import os

from rlbench.backend import task as rlbench_task
from rlbench.backend.utils import task_file_to_task_class

from colosseum import TASKS_PY_FOLDER
from colosseum.rlbench.utils import name_to_class

# Custom logging formatter
class ColorFormatter(logging.Formatter):
    # ANSI codes for colors
    COLORS = {
        'DEBUG':    '\033[94m',  # blue
        'INFO':     '\033[92m',  # green
        'WARNING':  '\033[93m',  # yellow
        'ERROR':    '\033[91m',  # red
        'CRITICAL': '\033[91;1m' # bold red
    }
    RESET = '\033[0m' 

    def format(self, record):
        # add colors
        color = self.COLORS.get(record.levelname, '')
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        record.msg = f"{color}{record.msg}{self.RESET}"
        return super().format(record)

def get_logger(name):
    # Initialize logging
    logger = logging.getLogger(name)
    logger.propagate = False 
    logger.setLevel(logging.INFO)

    # create console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ColorFormatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))

    logger.addHandler(console_handler)

    return logger

logger = get_logger(__name__)


def get_model_index(filename):
    """
    :param filenam: path of file of format /.../model_idx.pth
    :return: idx or None
    """
    if len(filename) >= 9 and filename[-4:] == ".pth":
        try:
            index = int(filename[:-4].split("_")[-1])
        except:
            index = None
    else:
        index = None
    return index


def get_model_size(model):
    """
    Calculate the size of a PyTorch model in bytes.
    """
    param_size = 0
    trainable_param_size = 0
    param_num = 0
    trainable_para_num = 0
    for param in model.parameters():
        param_num += param.nelement() 
        param_size += param.nelement() * param.element_size()
        trainable_para_num += param.nelement() if param.requires_grad else 0
        trainable_param_size += param.nelement() * param.element_size() if param.requires_grad else 0
        
    
    logger.info(f'{model.__class__.__name__}\'s parameter size: {param_size/1024/1024}MB')
    logger.info(f'{model.__class__.__name__}\'s trainable parameter size: {trainable_param_size/1024/1024}MB')
    
    logger.info(f'{model.__class__.__name__}\'s parameter num: {param_num/1000/1000}M')
    logger.info(f'{model.__class__.__name__}\'s trainable parameter num: {trainable_para_num/1000/1000}M \n')


def get_task_classes(task_names):
    """Validate and load RLBench task classes with enhanced error handling."""
    try:
        from tgm_vla.utils.rvt_utils import RLBENCH_TASKS  # make sure import from proper location
    except ImportError as e:
        logger.error("Missing required dependencies: %s", str(e))
        raise

    # get all available tasks
    task_dir = Path(rlbench_task.TASKS_PATH)
    if not task_dir.exists():
        raise FileNotFoundError(f"RLBench task directory not found: {task_dir}")

    available_tasks = {
        f.stem: f for f in task_dir.glob("*.py") 
        if f.name != "__init__.py" and f.name.endswith(".py")
    }

    # load 'all' tasks
    if len(task_names) == 1 and task_names[0].lower() == "all":
        task_names = RLBENCH_TASKS
        logger.info("Loading all %d predefined tasks", len(task_names))

    # validate the task names
    invalid_tasks = [name for name in task_names if name not in available_tasks]
    if invalid_tasks:
        closest_matches = [
            get_close_matches(name, available_tasks.keys(), n=3, cutoff=0.6)
            for name in invalid_tasks
        ]
        error_msg = "Invalid task names:\n"
        for name, matches in zip(invalid_tasks, closest_matches):
            suggestions = f" (Did you mean: {', '.join(matches)})" if matches else ""
            error_msg += f"- {name}{suggestions}\n"
        error_msg += f"Available tasks ({len(available_tasks)}):\n{', '.join(available_tasks.keys())}"
        raise ValueError(error_msg)

    # load task classes
    task_classes = []
    for name in task_names:
        try:
            task_class = task_file_to_task_class(name)
            task_classes.append(task_class)
            logger.debug("Successfully loaded task: %s", name)
        except Exception as e:
            raise ImportError(f"Failed to load task '{name}': {str(e)}") from e

    logger.info("Loaded %d/%d valid task classes\n", 
               len(task_classes), len(task_names))
    
    return task_classes


def get_colosseum_task_classes(task_names):
    task_files = [
        t.replace(".py", "")
        for t in os.listdir(rlbench_task.TASKS_PATH)
        if t != "__init__.py" and t.endswith(".py")
    ]

    task_classes = []
    if task_names[0] == "all":
        task_names = COLOSSEUM_TASKS
        if verbose:
            print(f"evaluate on {len(task_names)} tasks: ", task_names)

    task_class_variation_idx = []
    task_class_base = []
    for name in task_names:
        task_class_base.append('_'.join(name.split('_')[:-1]))
        if task_class_base[-1] not in task_files:
            raise ValueError('Task %s not recognised!.' % name)
        task_class = name_to_class(task_class_base[-1], TASKS_PY_FOLDER) # task_file_to_task_class(task_class_base)
        task_class_variation_idx.append(int(name.split('_')[-1]))
        task_classes.append(task_class)
    # print("!!!!!!!!!!!!!!!!!!")
    # print('')
    # print(task_classes, task_class_base, task_class_variation_idx)
    return task_classes, task_class_base, task_class_variation_idx
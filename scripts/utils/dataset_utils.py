import numpy as np
import logging
import re
from pathlib import Path
from datetime import datetime

def episode_rows(dataset, episode_index):
    # A cached parquet shard can include other episodes even when episodes=[index].
    column = dataset.hf_dataset.select_columns("episode_index").with_format("numpy")["episode_index"]
    rows = np.flatnonzero(np.asarray(column) == episode_index)
    if not rows.size:
        raise ValueError(f"Episode {episode_index} has no loaded frames.")
    return rows.tolist()


def generate_dataset_name(cfg):
    """
    Generate dataset name: [description]_[YYYYMMDD]_[vXX]
    Determine next version based on existing folders in the dataset root parent.
    Return (dataset_name, version_str).
    """
    if cfg.resume:
        # If resuming, use the provided dataset name directly
        resume_dataset = cfg.resume_dataset
        dataset_name = resume_dataset
        version_str = resume_dataset.split("_")[-1]  # extract version from the name
        return dataset_name, version_str
    else:
        # description extracted from cfg.repo_id (format: "<user>/<description>")
        repo_id = cfg.repo_id  # e.g. "scylearning/pick_greencube_into_trashbin"
        dataset = cfg.dataset_path
        user = repo_id.split("/", 1)[0]
        description = repo_id.split("/", 1)[1]

        # dataset.root points to HF_LEROBOT_HOME / repo_id; parent is datasets storage dir
        root_path = Path(dataset)
        base_path = root_path.parent  # location where all dataset folders are stored

        # ensure the parent directory exists
        base_path.mkdir(parents=True, exist_ok=True)

        # list folders that start with the description
        existing = [p.name for p in base_path.iterdir() if p.is_dir() and p.name.startswith(description + "_")]

        # find the largest existing vNN for this description
        max_v = 0
        pattern = re.compile(rf"^{re.escape(description)}_\d{{8}}_v(\d+)$")
        for name in existing:
            m = pattern.match(name)
            if m:
                try:
                    vnum = int(m.group(1))
                    if vnum > max_v:
                        max_v = vnum
                except ValueError:
                    continue

        next_v = max_v + 1
        today_str = datetime.today().strftime("%Y%m%d")
        version_str = f"v{str(next_v).zfill(2)}"
        dataset_name = f"{user}/{description}_{today_str}_{version_str}"

        return dataset_name, version_str


def format_duration(seconds):
    hours, remainder = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def update_dataset_info(cfg, dataset_name, version_str, record_seconds, total_seconds, attempts):
    """
    Append a single-line record to a readme file under info_path.
    Line format:
      record_id="<N>", name="<dataset_name>", task="<original task>", date="<YYYY-MM-DD HH:MM:SS>", version="<vXX>"
    Simply append chronologically (no sorting).
    """
    task_description = cfg.task_description
    info_path = Path(cfg.dataset_path).parent
    reset_seconds = max(0.0, total_seconds - record_seconds)
    count = max(1, attempts)
    durations = (
        f"record_time={format_duration(record_seconds)}, reset_time={format_duration(reset_seconds)}, "
        f"total_time={format_duration(total_seconds)}, avg_record_time={format_duration(record_seconds / count)}, "
        f"avg_reset_time={format_duration(reset_seconds / count)}"
    )
    user_info = f"{cfg.user_info}; {durations}" if cfg.user_info else durations
    info_file = info_path / "dataset_info.txt"

    # ====== [COUNT EXISTING VALID LINES] ======
    if info_file.exists():
        with open(info_file, "r") as f:
            lines = [line for line in f.readlines() if line.strip()]
        record_id = len(lines) + 1
    else:
        record_id = 1

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    type_ = "resumed" if cfg.resume else "record"

    info_line = (
        f'record_id="{record_id}", name="{dataset_name}", task="{task_description}", '
        f'date="{now_str}", version="{version_str}", user_info="{user_info}", type="{type_}"\n'
    )

    # ====== [APPEND LINE] ======
    with open(info_file, "a") as f:
        f.write(info_line)
    logging.info(f"====== [INFO] Dataset info updated at {info_file} ======")

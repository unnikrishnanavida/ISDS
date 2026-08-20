from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def setup_logger(name: str, log_dir: Optional[Path | str] = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / f"{name}.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def structured_log(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    payload = {"message": message}
    payload.update(fields)
    logger.log(level, json.dumps(payload, sort_keys=True, default=str))


class ExperimentLogger:
    def __init__(self, name: str, log_dir: Optional[Path | str] = None):
        self.logger = setup_logger(name, log_dir=log_dir)
        self._metrics: Dict[str, Any] = {}

    @property
    def metrics(self) -> Dict[str, Any]:
        return self._metrics

    def log_event(self, event: str, **fields: Any) -> None:
        self.logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))

    def log_metric(self, name: str, value: Any) -> None:
        self._metrics[name] = value
        self.logger.info(json.dumps({"metric": name, "value": value}, sort_keys=True, default=str))

    def log_phase(self, phase: str, **fields: Any) -> None:
        payload = {"phase": phase}
        payload.update(fields)
        self.logger.info(json.dumps(payload, sort_keys=True, default=str))

    def log_start(self) -> None:
        self.log_event("start", timestamp=datetime.utcnow().isoformat(timespec="seconds") + "Z")

    def log_end(self) -> None:
        self.log_event("end", timestamp=datetime.utcnow().isoformat(timespec="seconds") + "Z")

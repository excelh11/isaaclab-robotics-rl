"""Isaac Lab 과제 패키지. import하면 과제가 gym에 등록됩니다."""

from .registry import TASKS, register_tasks

__all__ = ["TASKS", "register_tasks"]

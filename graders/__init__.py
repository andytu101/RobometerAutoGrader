"""Pluggable autograder backends."""

from graders.base import GraderConfig, ScoreResult, get_grader

__all__ = ["GraderConfig", "ScoreResult", "get_grader"]

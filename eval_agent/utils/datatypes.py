import enum
from copy import deepcopy
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict


class State:
    """This should contains everything needed to continue the conversation.

    For example, the history of the conversation, the current task (success/failure) at each step, etc.
    """

    def __init__(
        self,
        reward: float = None,
        finished: bool = False,
        success: bool = False,
        terminate_reason: str = None,
    ):
        """
        The history should be a format like:
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Who won the world series in 2020?"},
            {"role": "assistant", "content": "The Los Angeles Dodgers won the World Series in 2020."},
            {"role": "user", "content": "Where was it played?"}
        ]
        """
        self.history: List[Dict[str, Any]] = []
        self.reward: float = reward
        self.finished: bool = finished
        self.success: bool = success
        self.terminate_reason: str = terminate_reason
        self.error: Optional[str] = None
        self.steps = 0
        # memory metadata
        self.memory_used = False
        self.memory_match_method = ""
        self.memory_matched_task = ""
        self.memory_similarity = 0.0

    @classmethod
    def load_json(cls, json_dict: Dict[str, Any]):
        state = cls()
        state.history = json_dict['conversations']
        info = json_dict['meta']
        state.reward = info["reward"]
        state.finished = info["finished"]
        state.success = info["success"]
        state.terminate_reason = info["terminate_reason"]
        state.error = info["error"]
        state.steps = info["steps"]
        # optional memory meta
        state.memory_used = info.get("memory_used", False)
        state.memory_match_method = info.get("memory_match_method", "")
        state.memory_matched_task = info.get("memory_matched_task", "")
        state.memory_similarity = info.get("memory_similarity", 0.0)
        return state

    @property
    def empty(self):
        return len(self.history) == 0

    def to_dict(self, format="fastchat") -> Dict[str, Any]:
        if format == 'openai':
            history = deepcopy(self.history)
        elif format == 'fastchat':
            history = []
            # Be tolerant of arbitrary role sequences. Map roles to fastchat format as:
            #  - 'user' -> 'human'
            #  - 'assistant' -> 'gpt'
            #  - other roles are preserved in the 'from' field
            for conv in self.history:
                role = conv.get('role', '')
                content = conv.get('content', '').strip()
                if role == 'user':
                    history.append({
                        "from": "human",
                        "value": content,
                    })
                elif role == 'assistant':
                    history.append({
                        "from": "gpt",
                        "value": content,
                    })
                else:
                    # preserve other roles; downstream code may choose to ignore or handle them
                    history.append({
                        "from": role if role else "system",
                        "value": content,
                    })
        meta_info = {
            "steps": self.steps,
            "reward": self.reward,
            "finished": self.finished,
            "success": self.success,
            "terminate_reason": self.terminate_reason,
            "error": self.error,
            # memory meta
            "memory_used": getattr(self, 'memory_used', False),
            "memory_match_method": getattr(self, 'memory_match_method', ''),
            "memory_matched_task": getattr(self, 'memory_matched_task', ''),
            "memory_similarity": getattr(self, 'memory_similarity', 0.0),
        }
        res_dict = {
            "meta": meta_info,
            "conversations": history
        }
        return res_dict

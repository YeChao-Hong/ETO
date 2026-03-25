import re
import json
import logging
from typing import Tuple, Optional, List

import torch
from transformers import AutoTokenizer, AutoModel

from eval_agent.envs import BaseEnv
from eval_agent.tasks import WebShopTask
from eval_agent.prompt import prompt_with_icl
from eval_agent.utils.datatypes import State
from webshop.web_agent_site.envs import WebAgentTextEnv


logger = logging.getLogger("agent_frame")


class WebShopEnv(BaseEnv):
    def __init__(
        self,
        task: WebShopTask,
        env: WebAgentTextEnv,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.task: WebShopTask = task
        self.session_id = self.task.session_id
        self.session = {}
        self.env = env
        
        self.state = State()
        # agentic memory settings
        self.use_memory: bool = kwargs.get('use_memory', False)
        # self.memory_path: str = kwargs.get('memory_path', "data/webshop_sft_extracted.json")
        self.memory_path: str = kwargs.get('memory_path', "data/webshop_sft_filterred.json")
        self.use_embedding = kwargs.get('use_embedding', False)
        self.memory_similarity_threshold = kwargs.get('memory_similarity_threshold', 0.2)

        self.memory_entries = None
        self._memory_embeddings = None
        self._tokenizer = None
        self._model = None

        if self.use_memory:
            try:
                with open(self.memory_path, 'r') as f:
                    self.memory_entries = json.load(f)
                logger.info(f"Loaded {len(self.memory_entries)} memory entries from {self.memory_path}")
            except Exception as e:
                logger.warning(f"Failed to load memory file {self.memory_path}: {e}")
                self.memory_entries = None

            # prepare embedding model and compute cached embeddings if requested
            if self.use_embedding and self.memory_entries:
                try:
                    # 默认 embedding 模型，用于 memory 匹配
                    # 使用更稳定的模型: sentence-transformers/all-MiniLM-L6-v2 或 BAAI/bge-small-en-v1.5
                    # model_name = kwargs.get('memory_model', 'sentence-transformers/all-MiniLM-L6-v2')
                    model_name = kwargs.get('memory_model', 'BAAI/bge-large-en-v1.5')
                    logger.info(f"Loading embedding model {model_name} for memory matching...")
                    self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self._model = AutoModel.from_pretrained(model_name)
                    # compute embeddings
                    texts = [e.get('task') or e.get('instruction') or '' for e in self.memory_entries]
                    # batch encode
                    batch_size = 64
                    embs = []
                    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                    self._model.to(device)
                    for i in range(0, len(texts), batch_size):
                        batch_texts = texts[i:i+batch_size]
                        encoded = self._tokenizer(batch_texts, padding=True, truncation=True, return_tensors='pt')
                        for k in encoded:
                            encoded[k] = encoded[k].to(device)
                        with torch.no_grad():
                            out = self._model(**encoded)
                            last = out.last_hidden_state  # (B, T, D)
                            mask = encoded['attention_mask'].unsqueeze(-1)
                            summed = (last * mask).sum(1)
                            denom = mask.sum(1).clamp(min=1e-9)
                            pooled = summed / denom
                            # normalize
                            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                            embs.append(pooled.cpu())
                    if embs:
                        self._memory_embeddings = torch.cat(embs, dim=0)
                        logger.info(f"Computed memory embeddings: {self._memory_embeddings.shape}")
                except Exception as e:
                    logger.warning(f"Failed to initialize embedding model or compute memory embeddings: {e}")
                    self._memory_embeddings = None
    
    def parse_action(self, llm_output: str) -> str:
        llm_output = llm_output.strip()
        pattern = re.compile(r"Action: (.*)", re.DOTALL)
        action = re.findall(pattern, llm_output)[0]
        assert action is not None
        return action
    
    def step(self, llm_output: str) -> Tuple[str, State]:
        self.state.history.append({
            "role": "assistant",
            "content": llm_output
        })
        try:
            action = self.parse_action(llm_output)
        except:
            observation = f"Observation: Invalid format. The input must contains 'Action: '"
            self.state.history.append({
                "role": "user",
                "content": observation,
            })
            self.state.steps += 1
            self.state.reward = 0
            if self.state.steps >= self.max_steps:
                self.state.finished = True
                self.state.success = False
                self.state.terminate_reason = "max_steps"
                self.state.reward = 0
            return observation, self.state
        try:
            observation, reward, done, info = self.env.step(action=action)
            observation = f"Observation:\n{observation}"
            # available_actions = self.env.get_available_actions()
            # observation = f"Observation:\n{observation}\n\nAvailable Actions:\n{available_actions}"
        except AssertionError:
            observation = 'Observation: Invalid action!'
            done = False

        self.state.history.append({
            "role": "user",
            "content": f"{observation}",
        })

        self.state.steps += 1
        if self.state.steps >= self.max_steps:
            self.state.finished = True
            self.state.success = False
            self.state.terminate_reason = "max_steps"
            self.state.reward = 0

        if done:
            self.state.finished = True
            self.state.success = True
            self.state.terminate_reason = "success"
            self.state.reward = reward

        return observation, self.state
    
    def reset(self) -> Tuple[str, State]:
        self.state = State()
        self.env.reset(self.session_id)
        cur_task = self.env.observation
        # if memory is enabled and we have loaded entries, find best match and prepend trajectory to instruction
        instruction_to_use = self.instruction
        memory_block = None
        # default memory meta
        self.state.memory_used = False
        self.state.memory_match_method = ''
        self.state.memory_matched_task = ''
        self.state.memory_similarity = 0.0

        if self.use_memory and self.memory_entries:
            # If embeddings available, use them; otherwise fall back to token overlap
            best_entry = None
            best_score = 0.0

            if self.use_embedding and self._memory_embeddings is not None and self._tokenizer is not None and self._model is not None:
                try:
                    device = next(self._model.parameters()).device
                    encoded = self._tokenizer([cur_task], padding=True, truncation=True, return_tensors='pt')
                    for k in encoded:
                        encoded[k] = encoded[k].to(device)
                    with torch.no_grad():
                        out = self._model(**encoded)
                        last = out.last_hidden_state
                        mask = encoded['attention_mask'].unsqueeze(-1)
                        summed = (last * mask).sum(1)
                        denom = mask.sum(1).clamp(min=1e-9)
                        pooled = summed / denom
                        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu()
                    # cosine similarity via dot product (both normalized)
                    sims = (self._memory_embeddings @ pooled.T).squeeze(1)
                    idx = int(torch.argmax(sims).item())
                    best_score = float(sims[idx].item())
                    best_entry = self.memory_entries[idx]
                except Exception as e:
                    logger.warning(f"Embedding-based matching failed: {e}")
                    best_entry = None

            # fallback: token overlap (Jaccard)
            if best_entry is None:
                def normalize(s: str) -> set:
                    return set(re.findall(r"\w+", s.lower()))

                cur_tokens = normalize(cur_task)
                if cur_tokens:
                    for entry in self.memory_entries:
                        cand = entry.get('task') or entry.get('instruction') or ''
                        cand_tokens = normalize(cand)
                        if not cand_tokens:
                            continue
                        score = len(cur_tokens & cand_tokens) / len(cur_tokens | cand_tokens)
                        if score > best_score:
                            best_score = score
                            best_entry = entry

            # only use memory when similarity exceeds threshold and we have a match
            if best_entry is not None and best_score > 0 and best_score >= self.memory_similarity_threshold:
                traj = best_entry.get('trajectory') or best_entry.get('conversations') or ''
                # limit trajectory length to avoid blowing up prompts
                max_chars = 1500
                if isinstance(traj, list):
                    traj_str = "\n".join(traj)
                else:
                    traj_str = str(traj)
                # if len(traj_str) > max_chars:
                #     traj_str = traj_str[:max_chars] + "\n...[truncated]"
                # build a richer memory block that includes task and trajectory and guidance for webshop tasks
                matched_task_text = best_entry.get('task', '')
                #                 memory_block = (
                #     "Here is a relevant example from memory that may help you solve similar WebShop tasks:\n\n"
                #     f"Example Task: {matched_task_text}\n\n"
                #     "Example Trajectory:\n"
                #     f"{traj_str}\n\n"
                #     # "Use this example as guidance: adapt the steps to the current observation and available actions rather than copying verbatim."
                # )
                memory_block = (
                    # ""
                    # "---\nHere is an example:\n\n"
                    "Here is a relevant example from memory that may help you solve similar WebShop tasks:\n\n---\n"
                    # """Here is a relevant example from memory that may help you solve similar WebShop tasks. Use it strategically and remember: Only click buttons or options that explicitly appear in the current Observation—never invent options. Never repeat a search on the same content you already tried; If the correct variant or attribute appears (e.g., the right flavor, size, or type), do NOT click it repeatedly.\n\n---\n"""
                    # """Here is a relevant example from memory that may help you solve similar WebShop tasks. Use it strategically and remember: Click only the buttons or options that explicitly appear in the current Observation. Perform each search with new or refined content rather than repeating the same query. When the correct variant or attribute appears (e.g., flavor, size, type), click it once to select it and then continue with the next appropriate step.\n\n---\n"""
                    # """Here is a relevant example from memory that may help you solve similar WebShop tasks. Use it strategically and remember: Click only the buttons or options that explicitly appear in the current Observation. Perform each search with new or refined content rather than repeating the same query. If you perform more than two consecutive clicks on product attributes, you must stop clicking attributes. Pause, assess the product, and choose the next action: click[Buy Now] if the product is acceptable; otherwise, go back to the search page.\n\n"""
                    # "Here is a relevant example\n---\n"
#                                         """Here is a relevant example from memory that may help you solve similar WebShop tasks, use it strategically:

# Extract the MAIN STRATEGY: Understand the overall goal (e.g., "search for product → evaluate options → make a purchase").
# Identify CRUCIAL STEPS: Focus on key actions such as searching for specific items, filtering results, or clicking on product details.
# Adapt to YOUR CONTEXT: Product availability and descriptions may vary—use the current observation to guide your actions, rather than relying solely on past examples.
# Learn from the REASONING: Pay attention to the thought process in previous examples, especially how they navigate challenges or refine searches.\n\n---\n
# """
                    f"Example Task: {matched_task_text}\n\n"
                    "Example Trajectory:\n"
                    f"{traj_str}\n"
                    # f"{traj_str}\n\n---\n"
#                     """Use it strategically, and always act based on the current observation. Focus on the main goal (search → evaluate → buy) and adapt your steps to the products actually shown.
# Remember: Only click buttons or options that explicitly appear in the current Observation—never invent options. Never repeat a search or click action you have already performed; if selecting the correct variant or attribute does not change the page, treat it as already selected and proceed to ‘Buy Now’ instead of clicking it again.
#                     """
                    # "Use this example as guidance: adapt the steps to the current observation and available actions rather than copying verbatim."
                )
                instruction_to_use = self.instruction
                logger.info(f"Injected memory from entry task='{matched_task_text[:80]}' score={best_score:.3f}")
                # set state memory meta for downstream output
                self.state.memory_used = True
                self.state.memory_match_method = 'embedding' if self.use_embedding and self._memory_embeddings is not None else 'jaccard'
                self.state.memory_matched_task = matched_task_text
                self.state.memory_similarity = float(best_score)

        observation, messages = prompt_with_icl(instruction_to_use, self.raw_icl, cur_task, 1, memory_block=memory_block)
        if self.icl_format == 'first':
            self.state.history.append({
                "role": "user",
                "content": observation,
            })
        elif self.icl_format == 'conversation':
            self.state.history = messages
        return observation, self.state

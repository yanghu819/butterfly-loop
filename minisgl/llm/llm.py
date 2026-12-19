from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from minisgl.core import SamplingParams
from minisgl.distributed import DistributedInfo
from minisgl.message import (
    BaseBackendMsg,
    DetokenizeMsg,
    UserMsg,
)
from minisgl.scheduler import Scheduler, SchedulerConfig


class RequestAllFinished(Exception):
    pass


@dataclass
class RequestStatus:
    uid: int
    input_ids: List[int]
    output_ids: List[int]
    include_stop_token: bool = False
    sampled_logp: List[float] | None = None
    topk_ids: List[List[int]] | None = None
    topk_logp: List[List[float]] | None = None
    finished_by_eos: bool = False


class LLM(Scheduler):
    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, **kwargs):
        config = SchedulerConfig(
            model_path=model_path,
            tp_info=DistributedInfo(0, 1),
            dtype=dtype,
            offline_mode=True,
            **kwargs,
        )
        super().__init__(config)
        self.pending_requests: List[Tuple[List[int] | str, SamplingParams]] = []
        self.status_map: Dict[int, RequestStatus] = {}
        self.counter = 0

    def _tokenize_one(self, prompt: List[int] | str) -> torch.Tensor:
        if isinstance(prompt, str):
            return self.tokenizer.encode(prompt, return_tensors="pt").view(-1).to(torch.int32)
        else:
            return torch.tensor(prompt, dtype=torch.int32, device="cpu")

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        if blocking and len(self.pending_requests) == 0:
            raise RequestAllFinished()
        results: List[BaseBackendMsg] = []
        added, sum_input_len = 0, 0
        for tokens_or_prompt, sampling_params in self.pending_requests:
            if sum_input_len >= self.prefill_budget:
                break
            input_ids = self._tokenize_one(tokens_or_prompt)
            sum_input_len += len(input_ids)
            uid, added = self.counter + added, added + 1
            results.append(UserMsg(uid=uid, input_ids=input_ids, sampling_params=sampling_params))
            self.status_map[uid] = RequestStatus(
                uid=uid,
                input_ids=(
                    input_ids.tolist() if isinstance(tokens_or_prompt, str) else tokens_or_prompt
                ),
                output_ids=[],
                include_stop_token=bool(sampling_params.include_stop_token),
                sampled_logp=[] if sampling_params.return_topk_logp > 0 else None,
                topk_ids=[] if sampling_params.return_topk_logp > 0 else None,
                topk_logp=[] if sampling_params.return_topk_logp > 0 else None,
            )
        self.counter += added
        self.pending_requests = self.pending_requests[added:]
        return results

    def offline_send_result(self, reply: List[DetokenizeMsg]) -> None:
        for msg in reply:
            status = self.status_map[msg.uid]
            is_stop = msg.finished and (msg.next_token in self.stop_ids)
            if is_stop:
                status.finished_by_eos = True
            if status.include_stop_token or (not is_stop):
                status.output_ids.append(msg.next_token)
                if status.sampled_logp is not None and msg.sampled_logp is not None:
                    status.sampled_logp.append(msg.sampled_logp)
                    status.topk_ids.append(msg.topk_ids)
                    status.topk_logp.append(msg.topk_logp)

    def generate(
        self,
        prompts: List[str] | List[List[int]],
        sampling_params: List[SamplingParams] | SamplingParams,
    ) -> List[Dict[str, object]]:
        self.pending_requests = []
        self.status_map = {}
        self.counter = 0
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.pending_requests.append((prompt, sp))
        try:
            self.run_forever()
        except RequestAllFinished:
            pass
        results: List[Dict[str, object]] = []
        for i in range(len(prompts)):
            status = self.status_map[i]
            decode_ids = (
                status.output_ids[:-1]
                if (status.include_stop_token and status.finished_by_eos and status.output_ids)
                else status.output_ids
            )
            output_text = self.tokenizer.decode(decode_ids)
            item: Dict[str, object] = {
                "text": output_text,
                "token_ids": status.output_ids,
                "finished_by_eos": status.finished_by_eos,
            }
            if status.sampled_logp is not None:
                item["sampled_logp"] = status.sampled_logp
                item["topk_ids"] = status.topk_ids
                item["topk_logp"] = status.topk_logp
            results.append(item)
        return results

    def score(self, prompts: List[List[int]]) -> List[torch.Tensor]:
        """Each prompt's logits at every position, in float32 on the CPU. Under `cache_type="radix"` a prompt's
        prefix another prompt has filled is not scored again."""
        self.engine.ctx.all_logits = True
        try:
            self.generate(prompts, SamplingParams(max_tokens=1))
        finally:
            self.engine.ctx.all_logits = False
        logits, self.engine.prefill_logits = self.engine.prefill_logits, {}
        return [torch.cat(logits[uid]) for uid in range(len(prompts))]

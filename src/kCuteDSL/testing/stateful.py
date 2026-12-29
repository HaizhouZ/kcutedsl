"""Hypothesis RuleBasedStateMachine suites for OOP linear resources and SMEM pipelines."""

from __future__ import annotations

from collections import deque

from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

from kCuteDSL.core.views import SMemConsumer, SmemPipeline, SMemProducer
from kCuteDSL.traits import ConceptError
from kCuteDSL.types import F32


class SmemPipelineStateMachine(RuleBasedStateMachine):
    """Stateful model check verifying ``SmemPipeline`` typestate and FIFO stage ordering."""

    def __init__(self) -> None:
        super().__init__()
        self.pipe: SmemPipeline[F32] | None = None
        self.active_prod: SMemProducer[F32] | None = None
        self.active_cons: SMemConsumer[F32] | None = None
        self.model_queue: deque[int] = deque()
        self.next_token: int = 0
        self.slot_values: list[int] = []

    @initialize(num_stages=st.integers(min_value=1, max_value=6))
    def init_pipeline(self, num_stages: int) -> None:
        self.slot_values = [-1] * num_stages
        # Stage backing slots carry simple integer box objects to check FIFO ordering.
        stages = tuple({"slot": i, "value": -1} for i in range(num_stages))
        self.pipe = SmemPipeline(stages, alignment_bytes=128)
        self.active_prod = None
        self.active_cons = None
        self.model_queue = deque()
        self.next_token = 0

    @precondition(lambda self: self.pipe is not None and self.pipe.can_produce())
    @rule()
    def begin_produce(self) -> None:
        assert self.pipe is not None
        self.active_prod = self.pipe.produce()
        assert self.pipe.has_active_producer

    @precondition(lambda self: self.active_prod is not None)
    @rule()
    def commit_produce(self) -> None:
        assert self.pipe is not None
        assert self.active_prod is not None
        token = self.next_token
        self.next_token += 1
        idx = self.active_prod.stage_index
        self.slot_values[idx] = token
        self.model_queue.append(token)
        self.active_prod.commit()

        # Verify use-after-commit raises ConceptError
        try:
            self.active_prod.commit()
            raise AssertionError("Double commit should have raised ConceptError")
        except ConceptError:
            pass
        self.active_prod = None

    @precondition(lambda self: self.pipe is not None and self.pipe.can_consume())
    @rule()
    def begin_consume(self) -> None:
        assert self.pipe is not None
        self.active_cons = self.pipe.consume()
        assert self.pipe.has_active_consumer

    @precondition(lambda self: self.active_cons is not None)
    @rule()
    def release_consume(self) -> None:
        assert self.pipe is not None
        assert self.active_cons is not None
        idx = self.active_cons.stage_index
        expected = self.model_queue.popleft()
        assert self.slot_values[idx] == expected, (
            f"FIFO violation at stage {idx}: expected {expected}, got {self.slot_values[idx]}"
        )
        _ = self.active_cons.as_read_view()
        self.active_cons.release()

        # Verify use-after-release raises ConceptError
        try:
            _ = self.active_cons.as_read_view()
            raise AssertionError("Use-after-release should have raised ConceptError")
        except ConceptError:
            pass
        self.active_cons = None

    @invariant()
    def invariant_pipeline_state(self) -> None:
        if self.pipe is None:
            return
        assert self.pipe.ready_count == len(self.model_queue)
        assert 0 <= self.pipe.ready_count <= self.pipe.num_stages
        assert self.pipe.has_active_producer == (self.active_prod is not None)
        assert self.pipe.has_active_consumer == (self.active_cons is not None)

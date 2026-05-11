"""
RLM - Recursive Language Model with Context Folding

Extended from rlm-main/rlm/core/rlm.py with context folding integration.
"""

import asyncio
import re
import time
from contextlib import contextmanager
from typing import Any

from src.rlm.clients import BaseLM, get_client
from src.rlm.core.lm_handler import LMHandler
from src.rlm.core.types import (
    ClientBackend,
    CodeBlock,
    EnvironmentType,
    REPLResult,
    RLMChatCompletion,
    RLMIteration,
    RLMMetadata,
)
from src.rlm.environments import BaseEnv, SupportsPersistence, get_environment
from src.rlm.logger import RLMLogger, VerbosePrinter
from src.rlm.utils.parsing import (
    find_code_blocks,
    find_final_answer,
    format_iteration,
)
from src.rlm.utils.prompts import (
    RLM_SYSTEM_PROMPT,
    build_rlm_system_prompt,
    build_user_prompt,
)
from src.rlm.utils.rlm_utils import filter_sensitive_keys
from src.folding.context_folder import ContextFoldingEngine, FoldingConfig
from src.folding.prompts import get_summary_prompt


COMPACT_FOLDING_SUMMARY_PROMPT = """Summarize the conversation so a continuation session can answer the original query.

Preserve:
- the original user query or objective
- facts, identifiers, values, and constraints needed for the answer
- any retrieved memory and whether it is newer or more specific than context
- completed REPL observations and the next useful step

Be concise. Put only the summary inside <summary></summary> tags."""


class RLM:
    """
    Recursive Language Model class with Context Folding support.

    Each completion() call spawns its own environment and LM handler, which are
    cleaned up when the call completes. Context folding allows processing of
    unlimited context by summarizing and continuing across sessions.
    """

    def __init__(
        self,
        backend: ClientBackend = "openai",
        backend_kwargs: dict[str, Any] | None = None,
        environment: EnvironmentType = "local",
        environment_kwargs: dict[str, Any] | None = None,
        depth: int = 0,
        max_depth: int = 1,
        max_iterations: int = 30,
        custom_system_prompt: str | None = None,
        other_backends: list[ClientBackend] | None = None,
        other_backend_kwargs: list[dict[str, Any]] | None = None,
        logger: RLMLogger | None = None,
        verbose: bool = False,
        persistent: bool = False,
        # Folding configuration
        fold_enabled: bool = True,
        fold_config: FoldingConfig | None = None,
    ):
        """
        Args:
            backend: The backend to use for the RLM.
            backend_kwargs: The kwargs to pass to the backend.
            environment: The environment to use for the RLM.
            environment_kwargs: The kwargs to pass to the environment.
            depth: The current depth of the RLM (0-indexed).
            max_depth: The maximum depth of the RLM.
            max_iterations: The maximum number of iterations of the RLM.
            custom_system_prompt: The custom system prompt to use for the RLM.
            other_backends: A list of other client backends for sub-calls.
            other_backend_kwargs: The kwargs for the other client backends.
            logger: The logger to use for the RLM.
            verbose: Whether to print verbose output in rich to console.
            persistent: If True, reuse the environment across completion() calls.
            fold_enabled: Whether to enable context folding.
            fold_config: Configuration for context folding.
        """
        self.backend = backend
        self.backend_kwargs = backend_kwargs or {}
        self.environment_type = environment
        self.environment_kwargs = (
            environment_kwargs.copy() if environment_kwargs is not None else {}
        )

        if other_backends is not None:
            if len(other_backends) != 1:
                raise ValueError(
                    "We currently only support one additional backend for recursive sub-calls!"
                )

        self.other_backends = other_backends
        self.other_backend_kwargs = other_backend_kwargs

        self.depth = depth
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.system_prompt = custom_system_prompt if custom_system_prompt else RLM_SYSTEM_PROMPT
        self.logger = logger
        self.verbose = VerbosePrinter(enabled=verbose)

        self.persistent = persistent
        self._persistent_env: SupportsPersistence | None = None

        if self.persistent:
            self._validate_persistent_environment_support()

        # Folding configuration
        self.fold_enabled = fold_enabled
        self.fold_config = fold_config or FoldingConfig()
        self.folding_engine: ContextFoldingEngine | None = None

        if self.logger or verbose:
            metadata = RLMMetadata(
                root_model=self.backend_kwargs.get("model_name", "unknown"),
                max_depth=max_depth,
                max_iterations=max_iterations,
                backend=backend,
                backend_kwargs=filter_sensitive_keys(self.backend_kwargs),
                environment_type=environment,
                environment_kwargs=filter_sensitive_keys(environment_kwargs)
                if environment_kwargs
                else {},
                other_backends=other_backends,
            )
            if self.logger:
                self.logger.log_metadata(metadata)
            self.verbose.print_metadata(metadata)

    @contextmanager
    def _spawn_completion_context(self, prompt: str | dict[str, Any]):
        """Spawn an LM handler and environment for a single completion call."""
        client: BaseLM = get_client(self.backend, self.backend_kwargs)

        other_backend_client: BaseLM | None = None
        if self.other_backends and self.other_backend_kwargs:
            other_backend_client = get_client(self.other_backends[0], self.other_backend_kwargs[0])

        lm_handler = LMHandler(client, other_backend_client=other_backend_client)

        if self.other_backends and self.other_backend_kwargs:
            for backend, kwargs in zip(self.other_backends, self.other_backend_kwargs, strict=True):
                other_client: BaseLM = get_client(backend, kwargs)
                lm_handler.register_client(other_client.model_name, other_client)

        lm_handler.start()

        if self.persistent and self._persistent_env is not None:
            environment = self._persistent_env
            if not self._env_supports_persistence(environment):
                raise RuntimeError(
                    f"Persistent environment of type '{type(environment).__name__}' does not "
                    f"implement required methods."
                )
            environment.update_handler_address((lm_handler.host, lm_handler.port))
            environment.add_context(prompt)
        else:
            env_kwargs = self.environment_kwargs.copy()
            env_kwargs["lm_handler_address"] = (lm_handler.host, lm_handler.port)
            env_kwargs["context_payload"] = prompt
            env_kwargs["depth"] = self.depth + 1
            environment: BaseEnv = get_environment(self.environment_type, env_kwargs)

            if self.persistent:
                self._persistent_env = environment

        try:
            yield lm_handler, environment
        finally:
            lm_handler.stop()
            if not self.persistent and hasattr(environment, "cleanup"):
                environment.cleanup()

    def _setup_prompt(self, prompt: str | dict[str, Any]) -> list[dict[str, Any]]:
        """Setup the system prompt for the RLM."""
        from src.rlm.core.types import QueryMetadata
        metadata = QueryMetadata(prompt)
        message_history = build_rlm_system_prompt(
            system_prompt=self.system_prompt, query_metadata=metadata
        )
        return message_history

    async def _create_summary(self, messages: list[dict], lm_handler: LMHandler) -> str:
        """Use LLM to summarize the conversation history."""
        summary_prompt = self._get_summary_prompt()
        prompt = self._summary_messages(messages) + [{"role": "user", "content": summary_prompt}]
        response = lm_handler.completion(prompt)

        # Extract from <summary> tags
        matches = re.findall(r'<summary>(.*?)</summary>', response, re.DOTALL)
        return matches[-1].strip() if matches else response

    def _init_folding_engine(self, lm_handler: LMHandler):
        """Initialize the folding engine with the summarizer."""
        async def summarizer(messages: list[dict]) -> str:
            return await asyncio.to_thread(
                lambda: self._create_summary_sync(messages, lm_handler)
            )

        self.folding_engine = ContextFoldingEngine(
            config=self.fold_config,
            summarizer=summarizer,
        )

    def _create_summary_sync(self, messages: list[dict], lm_handler: LMHandler) -> str:
        """Synchronous version of summary creation."""
        summary_prompt = self._get_summary_prompt()
        prompt = self._summary_messages(messages) + [{"role": "user", "content": summary_prompt}]
        response = lm_handler.completion(prompt)

        matches = re.findall(r'<summary>(.*?)</summary>', response, re.DOTALL)
        return matches[-1].strip() if matches else response

    def _get_summary_prompt(self) -> str:
        """Return a folding summary prompt sized for live model windows."""
        if self.fold_config.workflow == "general":
            return COMPACT_FOLDING_SUMMARY_PROMPT
        return get_summary_prompt(self.fold_config.workflow)

    def _summary_messages(self, messages: list[dict]) -> list[dict]:
        """Drop static RLM instructions from folding summaries."""
        return [message for message in messages if message.get("role") != "system"]

    def completion(
        self, prompt: str | dict[str, Any], root_prompt: str | None = None
    ) -> RLMChatCompletion:
        """
        Recursive Language Model completion call with context folding.

        Args:
            prompt: A single string or dictionary of messages as context.
            root_prompt: Optional small prompt visible to root LM.

        Returns:
            A final answer as RLMChatCompletion.
        """
        time_start = time.perf_counter()

        if self.depth >= self.max_depth:
            return self._fallback_answer(prompt)

        with self._spawn_completion_context(prompt) as (lm_handler, environment):
            # Initialize folding engine if enabled
            if self.fold_enabled:
                self._init_folding_engine(lm_handler)

            message_history = self._setup_prompt(prompt)

            for i in range(self.max_iterations):
                # Check if folding needed
                if self.fold_enabled and self.folding_engine:
                    if self.folding_engine.should_fold(message_history):
                        # Run folding synchronously
                        folded = asyncio.run(self.folding_engine.fold(message_history))
                        # Re-add system prompt after folding
                        message_history = self._setup_prompt(prompt) + folded

                context_count = (
                    environment.get_context_count()
                    if isinstance(environment, SupportsPersistence)
                    else 1
                )
                history_count = (
                    environment.get_history_count()
                    if isinstance(environment, SupportsPersistence)
                    else 0
                )
                current_prompt = message_history + [
                    build_user_prompt(root_prompt, i, context_count, history_count)
                ]

                iteration: RLMIteration = self._completion_turn(
                    prompt=current_prompt,
                    lm_handler=lm_handler,
                    environment=environment,
                )

                final_answer = find_final_answer(iteration.response, environment=environment)
                iteration.final_answer = final_answer

                if self.logger:
                    self.logger.log(iteration)

                self.verbose.print_iteration(iteration, i + 1)

                if final_answer is not None:
                    time_end = time.perf_counter()
                    usage = lm_handler.get_usage_summary()
                    self.verbose.print_final_answer(final_answer)
                    self.verbose.print_summary(i + 1, time_end - time_start, usage.to_dict())

                    if self.persistent and isinstance(environment, SupportsPersistence):
                        environment.add_history(message_history)

                    return RLMChatCompletion(
                        root_model=self.backend_kwargs.get("model_name", "unknown"),
                        prompt=prompt,
                        response=final_answer,
                        usage_summary=usage,
                        execution_time=time_end - time_start,
                    )

                new_messages = format_iteration(iteration)
                message_history.extend(new_messages)

            # Default behavior: generate final answer when iterations exhausted
            time_end = time.perf_counter()
            final_answer = self._default_answer(message_history, lm_handler)
            usage = lm_handler.get_usage_summary()
            self.verbose.print_final_answer(final_answer)
            self.verbose.print_summary(self.max_iterations, time_end - time_start, usage.to_dict())

            if self.persistent and isinstance(environment, SupportsPersistence):
                environment.add_history(message_history)

            return RLMChatCompletion(
                root_model=self.backend_kwargs.get("model_name", "unknown"),
                prompt=prompt,
                response=final_answer,
                usage_summary=usage,
                execution_time=time_end - time_start,
            )

    def _completion_turn(
        self,
        prompt: str | dict[str, Any],
        lm_handler: LMHandler,
        environment: BaseEnv,
    ) -> RLMIteration:
        """Perform a single iteration of the RLM."""
        iter_start = time.perf_counter()
        response = lm_handler.completion(prompt)
        code_block_strs = find_code_blocks(response)
        code_blocks = []

        for code_block_str in code_block_strs:
            code_result: REPLResult = environment.execute_code(code_block_str)
            code_blocks.append(CodeBlock(code=code_block_str, result=code_result))

        iteration_time = time.perf_counter() - iter_start
        return RLMIteration(
            prompt=prompt,
            response=response,
            code_blocks=code_blocks,
            iteration_time=iteration_time,
        )

    def _default_answer(self, message_history: list[dict[str, Any]], lm_handler: LMHandler) -> str:
        """Default behavior if RLM runs out of iterations."""
        current_prompt = message_history + [
            {
                "role": "assistant",
                "content": "Please provide a final answer to the user's question based on the information provided.",
            }
        ]
        response = lm_handler.completion(current_prompt)

        if self.logger:
            self.logger.log(
                RLMIteration(
                    prompt=current_prompt,
                    response=response,
                    final_answer=response,
                    code_blocks=[],
                )
            )

        return response

    def _fallback_answer(self, message: str | dict[str, Any]) -> RLMChatCompletion:
        """Fallback behavior if RLM is at max depth."""
        time_start = time.perf_counter()
        client: BaseLM = get_client(self.backend, self.backend_kwargs)
        response = client.completion(message)
        time_end = time.perf_counter()

        return RLMChatCompletion(
            root_model=self.backend_kwargs.get("model_name", "unknown"),
            prompt=message,
            response=response,
            usage_summary=client.get_usage_summary(),
            execution_time=time_end - time_start,
        )

    def _validate_persistent_environment_support(self) -> None:
        """Validate that the configured environment type supports persistent mode."""
        persistent_supported_environments = {"local"}

        if self.environment_type not in persistent_supported_environments:
            raise ValueError(
                f"persistent=True is not supported for environment type '{self.environment_type}'. "
                f"Supported environments: {sorted(persistent_supported_environments)}"
            )

    @staticmethod
    def _env_supports_persistence(env: BaseEnv) -> bool:
        """Check if an environment instance supports persistent mode methods."""
        return isinstance(env, SupportsPersistence)

    def get_folding_stats(self) -> dict | None:
        """Get statistics about context folding."""
        if self.folding_engine:
            return self.folding_engine.get_stats()
        return None

    def close(self) -> None:
        """Clean up persistent environment."""
        if self._persistent_env is not None:
            if hasattr(self._persistent_env, "cleanup"):
                self._persistent_env.cleanup()
            self._persistent_env = None

    def __enter__(self) -> "RLM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

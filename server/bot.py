#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""interview-buddy-pipecat - Pipecat Voice Agent

A local, offline mock technical interview. Curated question-bank rounds
(behavioral / DSA / system design / generic technical) drive a Pipecat Flow;
the LLM asks each question, decides whether to probe with one follow-up or
move on, and a background timer forces the closing question once the
wrap-up window is reached. See interview_flow.py for the flow logic and
report.py for the end-of-interview feedback report.

Run the bot using::

    python bot.py
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import HTTPException
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.flows import FlowManager
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

import interview_flow
import report

VOICE_DIR = Path(__file__).parent.parent.parent / "interview-buddy" / "voices"

load_dotenv(override=True)

# In-memory report store, keyed by session_id -- the frontend polls
# GET /api/interview/report/{session_id} after the flow ends.
_reports: dict[str, str] = {}

# Registering routes on the dev runner's shared FastAPI app (see
# "Adding your own routes" in the Pipecat runner docs). CORS is wide open
# since this only ever runs on localhost for a single local user.
from fastapi.middleware.cors import CORSMiddleware
from pipecat.runner.run import app as runner_app

runner_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@runner_app.get("/api/interview/report/{session_id}")
async def get_report(session_id: str):
    report_markdown = _reports.get(session_id)
    if report_markdown is None:
        raise HTTPException(404, "Report not ready")
    return {"report_markdown": report_markdown}


@runner_app.get("/api/round_types")
async def round_types():
    return [
        {"value": "behavioral", "label": "Behavioral"},
        {"value": "dsa", "label": "DSA / Coding"},
        {"value": "system_design", "label": "System Design"},
        {"value": "generic_technical", "label": "Generic Technical"},
    ]


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    """Run the voice bot for this session."""
    logger.info("Starting bot")

    body = runner_args.body if isinstance(runner_args.body, dict) else {}
    company = (body.get("company") or "a company").strip()
    round_type = body.get("round_type") or "behavioral"
    duration_minutes = float(body.get("duration_minutes") or 45)
    bank = interview_flow.load_bank(round_type)

    # Speech-to-Text service (MLX Whisper, Apple Silicon Metal-accelerated).
    # large-v3-turbo instead of small.en: it's a multilingual model (small.en
    # is English-only, trained overwhelmingly on US/UK-accented audio) and
    # noticeably more robust on non-native English accents, at the cost of a
    # bigger one-time download and slightly higher latency.
    stt = WhisperSTTServiceMLX(
        settings=WhisperSTTServiceMLX.Settings(
            model="mlx-community/whisper-large-v3-turbo",
        ),
    )

    # Text-to-Speech service (reuses the voice already downloaded for the
    # original interview-buddy app, avoiding a second ~63MB download)
    tts = PiperTTSService(
        download_dir=VOICE_DIR,
        settings=PiperTTSService.Settings(
            voice="en_US-lessac-medium",
        ),
    )

    # LLM service -- qwen2.5:7b-instruct (no thinking-mode tax). qwen3.5's
    # thinking is reserved for the one-time end-of-interview feedback report
    # (report.py), generated via a direct native-API call outside this pipeline.
    llm = OLLamaLLMService(
        settings=OLLamaLLMService.Settings(
            model=os.getenv("OLLAMA_MODEL"),
        ),
    )

    context = LLMContext()
    # The default stop strategy (an AI "smart turn" model judging semantic
    # completeness) was cutting continuous natural speech into fragments,
    # each one interrupting the previous still-in-flight response -- which
    # looked like the bot never responding. A fixed, generous silence window
    # is more predictable and better suited to an interview where people
    # pause mid-answer to think.
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=1.2)],
            ),
        ),
    )

    dsa_hint_guard = interview_flow.DsaHintGuard(context, round_type)
    intro_advance_watchdog = interview_flow.IntroAdvanceWatchdog(bank, company, round_type, context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            dsa_hint_guard,
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
            intro_advance_watchdog,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[],
    )

    flow_manager = FlowManager(
        worker=worker,
        llm=llm,
        context_aggregator=context_aggregator,
        transport=transport,
    )
    dsa_hint_guard.flow_manager = flow_manager
    intro_advance_watchdog.flow_manager = flow_manager

    async def _generate_and_store_report(session_id: str, messages: list[dict]):
        # Deliberately NOT a worker.create_task() -- that ties this task's
        # lifecycle to the pipeline worker, which gets cancelled right after
        # this fires. qwen3.5's thinking mode can take 1-3+ minutes, so this
        # needs to survive well past the worker/pipeline tearing down.
        try:
            logger.info("Generating feedback report...")
            report_markdown = await report.generate_report(company, round_type, messages)
            _reports[session_id] = report_markdown
            logger.info("Feedback report ready")
        except Exception:
            logger.exception("Feedback report generation failed")

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        initial_node = interview_flow.build_intro_node(bank, company, round_type, context)
        await flow_manager.initialize(initial_node=initial_node)
        interview_flow.start_wrap_up_timer(
            flow_manager, bank, company, round_type, duration_minutes, context
        )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        if runner_args.session_id is not None:
            try:
                messages = flow_manager.get_current_context()
            except Exception:
                logger.exception("Could not read context for feedback report")
                messages = None
            logger.info(f"Context has {len(messages) if messages else 0} messages at disconnect")
            if messages:
                asyncio.create_task(_generate_and_store_report(runner_args.session_id, messages))
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)

    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""

    transport_params = {
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
        # Behavioral evals: run with `-t eval` to drive this bot via `pipecat eval`.
        "eval": lambda: EvalTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    }

    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()

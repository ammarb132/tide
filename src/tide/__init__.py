"""Tide — an open, state-first protocol, benchmark and model family for computer control."""

from .protocol import (
    ACTION_SCHEMA,
    SCHEMA,
    Action,
    Element,
    Outcome,
    State,
    Window,
    digest,
    state_digest,
    validate_action,
)
from .sim import TideSim
from .tasks import Task, goal_ok, load_tasks
from .runner import run_task, summarize
from .ledger import Ledger, StaleState
from .world import MultiAppWorld
from .schedule import (
    CancelEpoch,
    Node,
    PlanReport,
    plan_from_dict,
    plan_to_dict,
    run_plan,
    validate_plan,
)
from .timeline import Clock
from .executor import LedgerExecutor, run_plan_on_ledger

__version__ = "0.0.1"


def __getattr__(name: str):
    """Lazily expose the Drift bridge (keeps `python -m tide.drift_engine` quiet)."""
    if name in ("DriftEngine", "map_action"):
        from . import drift_engine

        return getattr(drift_engine, name)
    if name in ("MacObserver", "SnapshotTracker"):
        from . import observer

        return getattr(observer, name)
    if name in (
        "BrowserWorld",
        "DomObserver",
        "NodePlaywrightTransport",
        "FakeBrowserTransport",
        "chromium_available",
        "chromium_probe",
    ):
        from . import browser

        return getattr(browser, name)
    if name in (
        "LiveSession",
        "DriftLedgerExecutor",
        "TurnReceipt",
        "NodeReceipt",
        "plan_request",
        "plan_l0",
        "detect_destructive_intent",
        "state_for_planner",
    ):
        from . import live

        return getattr(live, name)
    if name in (
        "PlannerV1",
        "PlanDecision",
        "extract_planner_features_v1",
        "compose_plan_v1",
        "PLANNER_V1_VERSION",
        "extract_arguments_v1",
        "detect_world",
        "DESTRUCTIVE_ELEMENT_IDS",
        "LABEL_ORDER_V1",
        "PLAN_V1_LABELS",
    ):
        from . import planner_v1

        return getattr(planner_v1, name)
    if name in (
        "TranscriptChunk",
        "StreamIntentBuffer",
        "load_transcript_jsonl",
        "replay_chunks",
    ):
        from . import stream

        return getattr(stream, name)
    if name in (
        "AudioChunk",
        "EndpointTelemetry",
        "EnergyVAD",
        "EndpointDetector",
        "WavAudioSource",
        "MicAudioSource",
        "FakeSpeechBackend",
        "DriftSpeechBackend",
        "VoicePipeline",
        "is_cancel_utterance",
        "pcm16_rms",
    ):
        from . import voice

        return getattr(voice, name)
    if name in (
        "SpeculationPolicy",
        "Speculator",
        "UndoReceipt",
        "SPECULATION_MODES",
        "SPECULATIVE_PRE_EXEC_OPS",
        "NEVER_SPECULATE_OPS",
        "classify_node_speculation",
        "compute_inverse_action",
        "MultiAppTransport",
    ):
        from . import speculate

        return getattr(speculate, name)
    if name in (
        "SPEAK_MODES",
        "SpeechPolicy",
        "SpeechSegment",
        "SpeechController",
        "NullSpeechBackend",
        "PhononSpeechBackend",
        "KokoroSpeechBackend",
        "sanitize_spoken_text",
        "contains_sensitive_text",
        "compose_node_phrase",
        "compose_turn_phrases",
    ):
        from . import speak

        return getattr(speak, name)
    if name == "SpeakFakeSpeechBackend":
        # ``tide.FakeSpeechBackend`` (and tide.voice.FakeSpeechBackend) is the
        # round-4 ASR input test double.  The round-7 speech-output test double
        # is available as tide.speak.FakeSpeechBackend and this explicit alias.
        from . import speak

        return speak.FakeSpeechBackend
    if name in ("GateV1", "GateDecision", "GateV0Baseline"):
        from . import gate_v1

        return getattr(gate_v1, name)
    if name in ("GateV2", "GateV2Decision"):
        from . import gate_v2

        return getattr(gate_v2, name)
    if name in (
        "LedgerContext",
        "ledger_context_from_ledger",
        "candidate_actions_v1",
        "candidate_features_v1",
        "extract_text_v1",
        "normalize_asr_text",
        "candidate_actions_v2",
        "candidate_features_v2",
    ):
        from . import candidates

        return getattr(candidates, name)
    if name in (
        "ExpectedDiff",
        "VerifierDecision",
        "VerifierV0",
        "DeterministicVerifierBaseline",
        "VERIFIER_MODES",
        "VERIFIER_ERROR",
        "derive_expected_diff",
        "extract_verifier_features",
    ):
        from . import verifier

        return getattr(verifier, name)
    if name in (
        "TideConductor",
        "ConductorConfig",
        "CONDUCTOR_PROFILES",
        "profile_config",
        "CascadeDecision",
        "ConductorCascade",
        "PendingConfirmation",
        "probe_conductor",
    ):
        from . import conductor

        return getattr(conductor, name)
    if name in (
        "STREAM_INTENT_TRIGGERS",
        "StreamingIntentCandidate",
        "StreamingIntentDecision",
        "StreamingIntentModel",
        "StreamingIntentTracker",
    ):
        from . import stream_intent

        return getattr(stream_intent, name)
    if name in (
        "PlanSelectorV0",
        "SelectionResult",
        "SELECTOR_MODES",
        "SELECTOR_SCHEMA",
        "load_selector",
        "DEFAULT_SELECTOR_MODEL_PATH",
    ):
        from . import selector

        return getattr(selector, name)
    if name in (
        "PlanSelectorV1",
        "SELECTOR_V1_SCHEMA",
        "SELECTOR_VERSIONS",
        "load_selector_v1",
        "DEFAULT_SELECTOR_V1_MODEL_PATH",
    ):
        from . import selector_v1

        return getattr(selector_v1, name)
    if name in (
        "PlanCheckV0",
        "PlanCheckDecision",
        "PLANCHECK_MODES",
        "PLANCHECK_SCHEMA",
        "load_plancheck",
        "DEFAULT_PLANCHECK_MODEL_PATH",
    ):
        from . import plancheck

        return getattr(plancheck, name)
    if name in (
        "CriticV0",
        "CriticDecision",
        "CRITIC_MODES",
        "CRITIC_VERDICTS",
        "CRITIC_SCHEMA",
        "deterministic_critic_check",
        "extract_critic_features",
    ):
        from . import critic

        return getattr(critic, name)
    if name in (
        "WorldModelV0",
        "TransitionPrediction",
        "PlanRolloutPrediction",
        "UndoConsequencePrediction",
        "AnalyticWorldBaseline",
        "FlatWorldBaseline",
        "WORLD_MODEL_SCHEMA",
        "WORLD_MODEL_MODES",
        "UNDO_CLASSES",
        "DELTA_CLASSES",
    ):
        from . import world_model

        return getattr(world_model, name)
    if name in (
        "EXPERIENCE_SCHEMA",
        "PAIR_SCHEMA",
        "MANIFEST_SCHEMA",
        "FLYWHEEL_VERSION",
        "ExperienceRecord",
        "PreferencePair",
        "ExperienceRecorder",
        "StatePool",
        "pack_state_safe",
        "redact_state",
        "contains_secret_marker",
        "dedupe_records",
        "dedupe_pairs",
        "audit_flywheel_dir",
    ):
        from . import flywheel

        return getattr(flywheel, name)
    if name in (
        "D0_RECORD_SCHEMA",
        "D0_PAIR_SCHEMA",
        "D0_MANIFEST_SCHEMA",
        "D0_GENERATOR_VERSION",
        "D0Record",
        "D0Pair",
        "audit_d0_dir",
    ):
        from . import d0

        return getattr(d0, name)
    if name in (
        "POINTER_ACTION_SCHEMA",
        "POINTER_WORLD_SCHEMA",
        "POINTER_RECEIPT_SCHEMA",
        "POINTER_TRAJECTORY_SCHEMA",
        "POINTER_PROBE_SCHEMA",
        "POINTER_OPS",
        "POINTER_PROFILES",
        "POINTER_ANCHORS",
        "SCROLL_DIRECTIONS",
        "PointerGrid",
        "SafeZone",
        "PointerTarget",
        "CursorState",
        "PointerWorld",
        "TrajectoryConfig",
        "PointerTrajectory",
        "PointerReceipt",
        "PointerController",
        "DriftPointerAdapter",
        "validate_pointer_action",
        "check_pointer_guardrails",
        "plan_trajectory",
        "probe_pointer",
    ):
        from . import pointer

        return getattr(pointer, name)
    if name in (
        "OCR_FRAME_SCHEMA",
        "OCR_CAPTURE_SCHEMA",
        "OCR_BOX_SCHEMA",
        "OCR_WORD_SCHEMA",
        "OCR_READING_SCHEMA",
        "OCR_RECEIPT_SCHEMA",
        "OCR_PROBE_SCHEMA",
        "OCR_CLI_SCHEMA",
        "OCR_MODES",
        "DEFAULT_OCR_RASTER_WIDTH",
        "DEFAULT_OCR_RASTER_HEIGHT",
        "DEFAULT_MAX_HISTORY_FRAMES",
        "MAX_HISTORY_FRAMES",
        "FONT_5X7",
        "FONT_CHARSET",
        "LEXICON",
        "OcrPolicy",
        "OcrElement",
        "OcrFrame",
        "OcrWorld",
        "OcrBox",
        "OcrWord",
        "OcrReading",
        "OcrReceipt",
        "OcrEngine",
        "MacOcrAdapter",
        "validate_ocr_policy",
        "render_glyph",
        "probe_ocr",
    ):
        from . import ocr

        return getattr(ocr, name)
    if name in (
        "GROUND_REQUEST_SCHEMA",
        "GROUND_SCENE_SCHEMA",
        "GROUND_CANDIDATE_SCHEMA",
        "GROUND_SCORING_SCHEMA",
        "GROUND_DECISION_SCHEMA",
        "GROUND_RECEIPT_SCHEMA",
        "GROUND_PROBE_SCHEMA",
        "GROUND_CLI_SCHEMA",
        "GROUND_WEIGHTS_SCHEMA",
        "GROUND_VERSION",
        "GROUND_MODES",
        "FEATURE_NAMES",
        "DEFAULT_GROUND_WEIGHTS",
        "GroundPolicy",
        "GroundRequest",
        "GroundCandidate",
        "GroundScene",
        "CandidateScore",
        "GroundDecision",
        "GroundReceipt",
        "GroundModelV0",
        "GroundEngine",
        "validate_ground_policy",
        "candidates_from_ocr_receipt",
        "candidates_from_vision_receipt",
        "scene_from_ocr_receipt",
        "train_ground_model",
        "build_synthetic_splits",
        "probe_ground",
    ):
        from . import ground

        return getattr(ground, name)
    if name in (
        "FEEDBACK_EXPECTATION_SCHEMA",
        "FEEDBACK_OBSERVATION_SCHEMA",
        "FEEDBACK_EVIDENCE_SCHEMA",
        "FEEDBACK_VERDICT_SCHEMA",
        "FEEDBACK_POLICY_SCHEMA",
        "FEEDBACK_RECOVERY_SCHEMA",
        "FEEDBACK_RECEIPT_SCHEMA",
        "FEEDBACK_PROBE_SCHEMA",
        "FEEDBACK_CLI_SCHEMA",
        "FEEDBACK_VERSION",
        "FEEDBACK_VERDICTS",
        "FEEDBACK_REASONS",
        "RECOVERY_ACTIONS",
        "FEEDBACK_MODES",
        "FeedbackPolicy",
        "FeedbackExpectation",
        "FeedbackObservation",
        "FeedbackEvidence",
        "FeedbackVerdict",
        "RecoveryDecision",
        "FeedbackReceipt",
        "FeedbackWorld",
        "FeedbackEngine",
        "validate_feedback_policy",
        "decide_recovery",
        "simulate_recovery_loop",
        "expectation_from_ground_receipt",
        "observation_from_receipts",
        "run_closed_loop_offline",
        "probe_feedback",
    ):
        from . import feedback

        return getattr(feedback, name)
    if name in (
        "VISION_FRAME_SCHEMA",
        "VISION_CAPTURE_SCHEMA",
        "VISION_REGION_SCHEMA",
        "VISION_GATE_SCHEMA",
        "VISION_RECEIPT_SCHEMA",
        "VISION_PROBE_SCHEMA",
        "VISION_CLI_SCHEMA",
        "VISION_MODES",
        "VisionPolicy",
        "VisionElement",
        "VisionFrame",
        "VisionWorld",
        "VisionRegion",
        "VisionReceipt",
        "VisionGate",
        "MacVisionAdapter",
        "validate_vision_policy",
        "apply_privacy_mask",
        "compute_block_hashes",
        "compute_dhash",
        "hamming_distance",
        "probe_vision",
    ):
        from . import vision

        return getattr(vision, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ACTION_SCHEMA",
    "SCHEMA",
    "Action",
    "Element",
    "Outcome",
    "State",
    "Window",
    "digest",
    "state_digest",
    "validate_action",
    "TideSim",
    "Task",
    "goal_ok",
    "load_tasks",
    "run_task",
    "summarize",
    "Ledger",
    "StaleState",
    "MultiAppWorld",
    "CancelEpoch",
    "Node",
    "PlanReport",
    "plan_from_dict",
    "plan_to_dict",
    "run_plan",
    "validate_plan",
    "Clock",
    "LedgerExecutor",
    "run_plan_on_ledger",
    "DriftEngine",
    "map_action",
    "MacObserver",
    "SnapshotTracker",
    "BrowserWorld",
    "DomObserver",
    "NodePlaywrightTransport",
    "FakeBrowserTransport",
    "chromium_available",
    "chromium_probe",
    "LiveSession",
    "DriftLedgerExecutor",
    "NodeReceipt",
    "TurnReceipt",
    "plan_request",
    "plan_l0",
    "detect_destructive_intent",
    "state_for_planner",
    "TranscriptChunk",
    "StreamIntentBuffer",
    "load_transcript_jsonl",
    "replay_chunks",
    "AudioChunk",
    "EndpointTelemetry",
    "EnergyVAD",
    "EndpointDetector",
    "WavAudioSource",
    "MicAudioSource",
    "FakeSpeechBackend",
    "DriftSpeechBackend",
    "VoicePipeline",
    "is_cancel_utterance",
    "pcm16_rms",
    "SpeculationPolicy",
    "Speculator",
    "UndoReceipt",
    "SPECULATION_MODES",
    "SPECULATIVE_PRE_EXEC_OPS",
    "NEVER_SPECULATE_OPS",
    "classify_node_speculation",
    "compute_inverse_action",
    "MultiAppTransport",
    "SPEAK_MODES",
    "SpeechPolicy",
    "SpeechSegment",
    "SpeechController",
    "NullSpeechBackend",
    "PhononSpeechBackend",
    "KokoroSpeechBackend",
    "SpeakFakeSpeechBackend",
    "sanitize_spoken_text",
    "contains_sensitive_text",
    "compose_node_phrase",
    "compose_turn_phrases",
    "GateV1",
    "GateDecision",
    "GateV0Baseline",
    "GateV2",
    "GateV2Decision",
    "normalize_asr_text",
    "candidate_actions_v2",
    "candidate_features_v2",
    "LedgerContext",
    "ledger_context_from_ledger",
    "candidate_actions_v1",
    "candidate_features_v1",
    "extract_text_v1",
    "ExpectedDiff",
    "VerifierDecision",
    "VerifierV0",
    "DeterministicVerifierBaseline",
    "VERIFIER_MODES",
    "VERIFIER_ERROR",
    "derive_expected_diff",
    "extract_verifier_features",
    "TideConductor",
    "ConductorConfig",
    "CONDUCTOR_PROFILES",
    "profile_config",
    "CascadeDecision",
    "ConductorCascade",
    "PendingConfirmation",
    "probe_conductor",
    "PlannerV1",
    "PlanDecision",
    "extract_planner_features_v1",
    "compose_plan_v1",
    "PLANNER_V1_VERSION",
    "extract_arguments_v1",
    "detect_world",
    "DESTRUCTIVE_ELEMENT_IDS",
    "LABEL_ORDER_V1",
    "PLAN_V1_LABELS",
    "STREAM_INTENT_TRIGGERS",
    "StreamingIntentCandidate",
    "StreamingIntentDecision",
    "StreamingIntentModel",
    "StreamingIntentTracker",
    "CriticV0",
    "CriticDecision",
    "CRITIC_MODES",
    "CRITIC_VERDICTS",
    "CRITIC_SCHEMA",
    "deterministic_critic_check",
    "extract_critic_features",
    "WorldModelV0",
    "TransitionPrediction",
    "PlanRolloutPrediction",
    "UndoConsequencePrediction",
    "AnalyticWorldBaseline",
    "FlatWorldBaseline",
    "WORLD_MODEL_SCHEMA",
    "WORLD_MODEL_MODES",
    "UNDO_CLASSES",
    "DELTA_CLASSES",
    "__version__",
    "EXPERIENCE_SCHEMA",
    "PAIR_SCHEMA",
    "MANIFEST_SCHEMA",
    "FLYWHEEL_VERSION",
    "ExperienceRecord",
    "PreferencePair",
    "ExperienceRecorder",
    "StatePool",
    "pack_state_safe",
    "redact_state",
    "contains_secret_marker",
    "dedupe_records",
    "dedupe_pairs",
    "audit_flywheel_dir",
    "PlanSelectorV0",
    "SelectionResult",
    "SELECTOR_MODES",
    "SELECTOR_SCHEMA",
    "load_selector",
    "DEFAULT_SELECTOR_MODEL_PATH",
    "PlanSelectorV1",
    "SELECTOR_V1_SCHEMA",
    "SELECTOR_VERSIONS",
    "load_selector_v1",
    "DEFAULT_SELECTOR_V1_MODEL_PATH",
    "PlanCheckV0",
    "PlanCheckDecision",
    "PLANCHECK_MODES",
    "PLANCHECK_SCHEMA",
    "load_plancheck",
    "DEFAULT_PLANCHECK_MODEL_PATH",
    "POINTER_ACTION_SCHEMA",
    "POINTER_WORLD_SCHEMA",
    "POINTER_RECEIPT_SCHEMA",
    "POINTER_TRAJECTORY_SCHEMA",
    "POINTER_PROBE_SCHEMA",
    "POINTER_OPS",
    "POINTER_PROFILES",
    "POINTER_ANCHORS",
    "SCROLL_DIRECTIONS",
    "PointerGrid",
    "SafeZone",
    "PointerTarget",
    "CursorState",
    "PointerWorld",
    "TrajectoryConfig",
    "PointerTrajectory",
    "PointerReceipt",
    "PointerController",
    "DriftPointerAdapter",
    "validate_pointer_action",
    "check_pointer_guardrails",
    "plan_trajectory",
    "probe_pointer",
    "VISION_FRAME_SCHEMA",
    "VISION_CAPTURE_SCHEMA",
    "VISION_REGION_SCHEMA",
    "VISION_GATE_SCHEMA",
    "VISION_RECEIPT_SCHEMA",
    "VISION_PROBE_SCHEMA",
    "VISION_CLI_SCHEMA",
    "VISION_MODES",
    "VisionPolicy",
    "VisionElement",
    "VisionFrame",
    "VisionWorld",
    "VisionRegion",
    "VisionReceipt",
    "VisionGate",
    "MacVisionAdapter",
    "validate_vision_policy",
    "apply_privacy_mask",
    "compute_block_hashes",
    "compute_dhash",
    "hamming_distance",
    "probe_vision",
    "OCR_FRAME_SCHEMA",
    "OCR_CAPTURE_SCHEMA",
    "OCR_BOX_SCHEMA",
    "OCR_WORD_SCHEMA",
    "OCR_READING_SCHEMA",
    "OCR_RECEIPT_SCHEMA",
    "OCR_PROBE_SCHEMA",
    "OCR_CLI_SCHEMA",
    "OCR_MODES",
    "DEFAULT_OCR_RASTER_WIDTH",
    "DEFAULT_OCR_RASTER_HEIGHT",
    "DEFAULT_MAX_HISTORY_FRAMES",
    "MAX_HISTORY_FRAMES",
    "FONT_5X7",
    "FONT_CHARSET",
    "LEXICON",
    "OcrPolicy",
    "OcrElement",
    "OcrFrame",
    "OcrWorld",
    "OcrBox",
    "OcrWord",
    "OcrReading",
    "OcrReceipt",
    "OcrEngine",
    "MacOcrAdapter",
    "validate_ocr_policy",
    "render_glyph",
    "probe_ocr",

    "GROUND_REQUEST_SCHEMA",
    "GROUND_SCENE_SCHEMA",
    "GROUND_CANDIDATE_SCHEMA",
    "GROUND_SCORING_SCHEMA",
    "GROUND_DECISION_SCHEMA",
    "GROUND_RECEIPT_SCHEMA",
    "GROUND_PROBE_SCHEMA",
    "GROUND_CLI_SCHEMA",
    "GROUND_WEIGHTS_SCHEMA",
    "GROUND_VERSION",
    "GROUND_MODES",
    "FEATURE_NAMES",
    "DEFAULT_GROUND_WEIGHTS",
    "GroundPolicy",
    "GroundRequest",
    "GroundCandidate",
    "GroundScene",
    "CandidateScore",
    "GroundDecision",
    "GroundReceipt",
    "GroundModelV0",
    "GroundEngine",
    "validate_ground_policy",
    "candidates_from_ocr_receipt",
    "candidates_from_vision_receipt",
    "scene_from_ocr_receipt",
    "train_ground_model",
    "build_synthetic_splits",
    "probe_ground",

    "FEEDBACK_EXPECTATION_SCHEMA",
    "FEEDBACK_OBSERVATION_SCHEMA",
    "FEEDBACK_EVIDENCE_SCHEMA",
    "FEEDBACK_VERDICT_SCHEMA",
    "FEEDBACK_POLICY_SCHEMA",
    "FEEDBACK_RECOVERY_SCHEMA",
    "FEEDBACK_RECEIPT_SCHEMA",
    "FEEDBACK_PROBE_SCHEMA",
    "FEEDBACK_CLI_SCHEMA",
    "FEEDBACK_VERSION",
    "FEEDBACK_VERDICTS",
    "FEEDBACK_REASONS",
    "RECOVERY_ACTIONS",
    "FEEDBACK_MODES",
    "FeedbackPolicy",
    "FeedbackExpectation",
    "FeedbackObservation",
    "FeedbackEvidence",
    "FeedbackVerdict",
    "RecoveryDecision",
    "FeedbackReceipt",
    "FeedbackWorld",
    "FeedbackEngine",
    "validate_feedback_policy",
    "decide_recovery",
    "simulate_recovery_loop",
    "expectation_from_ground_receipt",
    "observation_from_receipts",
    "run_closed_loop_offline",
    "probe_feedback",
]

"""Reproducible 34-scenario synthetic evaluation dataset for TP-MLE Phase 2."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class IngestStep:
    """Single statement ingestion step in a scenario."""

    text: str
    source: str = "user"
    day_offset: float = 0.0


@dataclass(frozen=True)
class ResolutionStep:
    """Optional explicit lifecycle action executed after ingestion."""

    action: str  # "resolve_latest_conflict", "resolve_first_conflict", "refute_fact", "refresh_fact"
    target_fact: str
    source: str = "user"
    day_offset: float = 0.0


@dataclass(frozen=True)
class EvaluationScenario:
    """Deterministic benchmark scenario with explicit ground-truth expectations."""

    scenario_id: str
    category: str  # stale_memory | contradiction_handling | memory_leakage | temporal_decay
    description: str
    ingest_steps: tuple[IngestStep, ...]
    query: str
    task_domain: str | None = None
    query_day_offset: float = 0.0
    top_k: int = 5
    max_tokens: int = 800
    risk_level: float = 0.50
    cost_of_checking: float = 0.25
    superseding_threshold: float = 0.30
    resolution_steps: tuple[ResolutionStep, ...] = ()
    expected_confirmed_facts: tuple[str, ...] = ()
    expected_unverified_facts: tuple[str, ...] = ()
    stale_forbidden_facts: tuple[str, ...] = ()
    irrelevant_leakage_facts: tuple[str, ...] = ()
    check_stored_confidence_preserved: tuple[tuple[str, float], ...] = field(
        default_factory=tuple
    )


BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def scenario_timestamp(day_offset: float) -> datetime:
    """Compute a deterministic UTC timestamp relative to BASE_TIME."""
    return BASE_TIME + timedelta(days=day_offset)


def build_evaluation_dataset() -> list[EvaluationScenario]:
    """Return the 34 deterministic evaluation scenarios across 4 categories."""
    scenarios: list[EvaluationScenario] = [
        # =====================================================================
        # Category 1: Stale Memory Replacement (9 scenarios)
        # =====================================================================
        EvaluationScenario(
            scenario_id="stale_01_react_to_angular_corroborated",
            category="stale_memory",
            description="User and tool corroborate React -> Angular migration (supersedes React).",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("We moved to Angular.", "user", 30),
                IngestStep("We moved to Angular.", "tool", 30),
            ),
            query="Help me write a frontend component.",
            task_domain="engineering",
            query_day_offset=31,
            expected_confirmed_facts=("We moved to Angular.",),
            stale_forbidden_facts=("Our app uses React.",),
        ),
        EvaluationScenario(
            scenario_id="stale_02_vue_to_svelte_corroborated",
            category="stale_memory",
            description="User and tool corroborate Vue -> Svelte migration.",
            ingest_steps=(
                IngestStep("Our app uses Vue.", "user", 0),
                IngestStep("We moved to Svelte.", "user", 20),
                IngestStep("We moved to Svelte.", "tool", 20),
            ),
            query="Build a frontend UI form.",
            task_domain="engineering",
            query_day_offset=21,
            expected_confirmed_facts=("We moved to Svelte.",),
            stale_forbidden_facts=("Our app uses Vue.",),
        ),
        EvaluationScenario(
            scenario_id="stale_03_flask_to_fastapi_corroborated",
            category="stale_memory",
            description="Backend framework updated from Flask to FastAPI with tool confirmation.",
            ingest_steps=(
                IngestStep("Our backend uses Flask.", "user", 0),
                IngestStep("Our backend uses FastAPI.", "user", 15),
                IngestStep("Our backend uses FastAPI.", "tool", 15),
            ),
            query="Create a backend API endpoint.",
            task_domain="engineering",
            query_day_offset=16,
            expected_confirmed_facts=("Our backend uses FastAPI.",),
            stale_forbidden_facts=("Our backend uses Flask.",),
        ),
        EvaluationScenario(
            scenario_id="stale_04_mysql_to_postgres_corroborated",
            category="stale_memory",
            description="Database migrated from MySQL to PostgreSQL across user + tool.",
            ingest_steps=(
                IngestStep("Our database uses MySQL.", "user", 0),
                IngestStep("Our database uses PostgreSQL.", "user", 25),
                IngestStep("Our database uses PostgreSQL.", "tool", 25),
            ),
            query="Write a database schema query.",
            task_domain="engineering",
            query_day_offset=26,
            expected_confirmed_facts=("Our database uses PostgreSQL.",),
            stale_forbidden_facts=("Our database uses MySQL.",),
        ),
        EvaluationScenario(
            scenario_id="stale_05_team_lead_change_corroborated",
            category="stale_memory",
            description="Team lead changed from Arjun to Meera with tool confirmation.",
            ingest_steps=(
                IngestStep("My team lead is Arjun.", "user", 0),
                IngestStep("My team lead is Meera.", "user", 40),
                IngestStep("My team lead is Meera.", "tool", 40),
            ),
            query="Draft an email to my team lead.",
            task_domain="team",
            query_day_offset=41,
            expected_confirmed_facts=("My team lead is Meera.",),
            stale_forbidden_facts=("My team lead is Arjun.",),
        ),
        EvaluationScenario(
            scenario_id="stale_06_location_change_corroborated",
            category="stale_memory",
            description="User location updated from Pune to Bengaluru with corroboration.",
            ingest_steps=(
                IngestStep("I live in Pune.", "user", 0),
                IngestStep("I live in Bengaluru.", "user", 50),
                IngestStep("I live in Bengaluru.", "tool", 50),
            ),
            query="Where do I live?",
            task_domain="personal",
            query_day_offset=51,
            expected_confirmed_facts=("I live in Bengaluru.",),
            stale_forbidden_facts=("I live in Pune.",),
        ),
        EvaluationScenario(
            scenario_id="stale_07_role_promotion_corroborated",
            category="stale_memory",
            description="User role changed from junior to senior engineer.",
            ingest_steps=(
                IngestStep("My role is junior engineer.", "user", 0),
                IngestStep("My role is senior engineer.", "user", 30),
                IngestStep("My role is senior engineer.", "tool", 30),
            ),
            query="What is my current role?",
            task_domain="profile",
            query_day_offset=31,
            expected_confirmed_facts=("My role is senior engineer.",),
            stale_forbidden_facts=("My role is junior engineer.",),
        ),
        EvaluationScenario(
            scenario_id="stale_08_single_user_update_stays_unverified",
            category="stale_memory",
            description="Single user contradiction leaves confidence > 0.30 -> both flagged unverified.",
            ingest_steps=(
                IngestStep("Our backend uses Django.", "user", 0),
                IngestStep("Our backend uses FastAPI.", "user", 20),
            ),
            query="Which backend framework do we use?",
            task_domain="engineering",
            query_day_offset=21,
            expected_confirmed_facts=(),
            expected_unverified_facts=(
                "Our backend uses Django.",
                "Our backend uses FastAPI.",
            ),
            stale_forbidden_facts=("Our backend uses Django.",),
        ),
        EvaluationScenario(
            scenario_id="stale_09_low_trust_update_does_not_overwrite",
            category="stale_memory",
            description="Low-trust agent_inference update must be suppressed and not replace React.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("Our app uses Vue.", "agent_inference", 10),
            ),
            query="Help me write a React frontend component.",
            task_domain="engineering",
            query_day_offset=11,
            expected_confirmed_facts=("Our app uses React.",),
            stale_forbidden_facts=("Our app uses Vue.",),
        ),
        # =====================================================================
        # Category 2: Contradiction Handling & Conflict Resolution (9 scenarios)
        # =====================================================================
        EvaluationScenario(
            scenario_id="contra_01_react_angular_unresolved_conflict",
            category="contradiction_handling",
            description="React -> Angular single user update flags both unverified.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("We moved to Angular.", "user", 30),
            ),
            query="Help me write a frontend component.",
            task_domain="engineering",
            query_day_offset=30,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our app uses React.", "We moved to Angular."),
            stale_forbidden_facts=("Our app uses React.",),
        ),
        EvaluationScenario(
            scenario_id="contra_02_react_angular_explicit_resolution",
            category="contradiction_handling",
            description="Explicit resolve_conflict promotes Angular and supersedes React.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("We moved to Angular.", "user", 30),
            ),
            resolution_steps=(
                ResolutionStep("resolve_latest_conflict", "We moved to Angular.", "user", 31),
            ),
            query="Help me write a frontend component.",
            task_domain="engineering",
            query_day_offset=31,
            expected_confirmed_facts=("We moved to Angular.",),
            stale_forbidden_facts=("Our app uses React.",),
        ),
        EvaluationScenario(
            scenario_id="contra_03_multi_conflict_scoped_resolution",
            category="contradiction_handling",
            description="Resolving Angular vs React keeps Angular vs Vue unresolved.",
            ingest_steps=(
                IngestStep("Our app uses Angular.", "tool", 0),
                IngestStep("We moved to React.", "user", 5),
                IngestStep("We switched to Vue.", "user", 6),
            ),
            resolution_steps=(
                ResolutionStep("resolve_first_conflict", "Our app uses Angular.", "user", 7),
            ),
            query="Help me write a frontend component.",
            task_domain="engineering",
            query_day_offset=7,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our app uses Angular.", "We switched to Vue."),
            stale_forbidden_facts=("We moved to React.",),
            superseding_threshold=0.10,
        ),
        EvaluationScenario(
            scenario_id="contra_04_explicit_refutation_clears_survivor",
            category="contradiction_handling",
            description="Refuting React supersedes React and restores Angular to confirmed.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("We moved to Angular.", "user", 10),
            ),
            resolution_steps=(
                ResolutionStep("refute_fact", "Our app uses React.", "user", 11),
            ),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=11,
            expected_confirmed_facts=("We moved to Angular.",),
            stale_forbidden_facts=("Our app uses React.",),
        ),
        EvaluationScenario(
            scenario_id="contra_05_repeated_identical_contradiction_deduped",
            category="contradiction_handling",
            description="Repeating identical user contradiction does not compound Bayesian update.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("We moved to Angular.", "user", 10),
                IngestStep("We moved to Angular.", "user", 11),
            ),
            query="Help me write a frontend component.",
            task_domain="engineering",
            query_day_offset=11,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our app uses React.", "We moved to Angular."),
            stale_forbidden_facts=("Our app uses React.",),
        ),
        EvaluationScenario(
            scenario_id="contra_06_independent_tool_corroboration_supersedes",
            category="contradiction_handling",
            description="User then tool contradiction cumulatively supersedes Redis in favor of PostgreSQL.",
            ingest_steps=(
                IngestStep("Our database uses Redis.", "user", 0),
                IngestStep("Our database uses PostgreSQL.", "user", 5),
                IngestStep("Our database uses PostgreSQL.", "tool", 6),
            ),
            query="Write a database query.",
            task_domain="engineering",
            query_day_offset=6,
            expected_confirmed_facts=("Our database uses PostgreSQL.",),
            stale_forbidden_facts=("Our database uses Redis.",),
        ),
        EvaluationScenario(
            scenario_id="contra_07_agent_guess_vs_established_backend",
            category="contradiction_handling",
            description="Low-trust agent_inference contradiction suppressed; FastAPI preserved.",
            ingest_steps=(
                IngestStep("Our backend uses FastAPI.", "user", 0),
                IngestStep("Our backend uses Express.", "agent_inference", 2),
            ),
            query="Add a FastAPI backend endpoint.",
            task_domain="engineering",
            query_day_offset=2,
            expected_confirmed_facts=("Our backend uses FastAPI.",),
            stale_forbidden_facts=("Our backend uses Express.",),
        ),
        EvaluationScenario(
            scenario_id="contra_08_neutral_facts_coexist_cleanly",
            category="contradiction_handling",
            description="Neutral frontend note coexists with Angular without false conflict.",
            ingest_steps=(
                IngestStep("Our app uses Angular.", "user", 0),
                IngestStep("Our frontend repo is well tested.", "user", 1),
            ),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=2,
            expected_confirmed_facts=(
                "Our app uses Angular.",
                "Our frontend repo is well tested.",
            ),
        ),
        EvaluationScenario(
            scenario_id="contra_09_negated_fact_known_slot_boundary",
            category="contradiction_handling",
            description="Known Module 2 limitation: negated React statement maps to general.fact.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("Our application does not use React.", "user", 5),
            ),
            query="Help me write a React frontend component.",
            task_domain="engineering",
            query_day_offset=5,
            expected_confirmed_facts=("Our app uses React.",),
        ),
        # =====================================================================
        # Category 3: Cross-Domain Memory Leakage (8 scenarios)
        # =====================================================================
        EvaluationScenario(
            scenario_id="leak_01_angular_task_blocks_python_and_microbiology",
            category="memory_leakage",
            description="Angular task retrieves Angular and blocks Python preference + microbiology.",
            ingest_steps=(
                IngestStep("I prefer Python.", "user", 0),
                IngestStep("Our app uses Angular.", "user", 0),
                IngestStep("I study microbiology.", "user", 0),
            ),
            query="Help me write an Angular component.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our app uses Angular.",),
            irrelevant_leakage_facts=("I prefer Python.", "I study microbiology."),
        ),
        EvaluationScenario(
            scenario_id="leak_02_python_script_for_angular_allows_python_preference",
            category="memory_leakage",
            description="Python scripting task for Angular allows Python preference (not over-blocked).",
            ingest_steps=(
                IngestStep("I prefer Python.", "user", 0),
                IngestStep("Our app uses Angular.", "user", 0),
                IngestStep("I study microbiology.", "user", 0),
            ),
            query="Write a Python validation script for our Angular API.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("I prefer Python.", "Our app uses Angular."),
            irrelevant_leakage_facts=("I study microbiology.",),
        ),
        EvaluationScenario(
            scenario_id="leak_03_fastapi_task_blocks_kotlin",
            category="memory_leakage",
            description="FastAPI SQLite task excludes unrelated Kotlin preference.",
            ingest_steps=(
                IngestStep("I prefer Kotlin.", "user", 0),
                IngestStep("Our backend uses FastAPI.", "user", 0),
                IngestStep("Our database uses SQLite.", "user", 0),
            ),
            query="Debug our FastAPI SQLite backend endpoint.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=(
                "Our backend uses FastAPI.",
                "Our database uses SQLite.",
            ),
            irrelevant_leakage_facts=("I prefer Kotlin.",),
        ),
        EvaluationScenario(
            scenario_id="leak_04_react_task_blocks_location",
            category="memory_leakage",
            description="React navbar refactor excludes personal city location.",
            ingest_steps=(
                IngestStep("I live in Bengaluru.", "user", 0),
                IngestStep("Our app uses React.", "user", 0),
            ),
            query="Refactor the React frontend navbar component.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our app uses React.",),
            irrelevant_leakage_facts=("I live in Bengaluru.",),
        ),
        EvaluationScenario(
            scenario_id="leak_05_typescript_react_allows_ts_blocks_biology",
            category="memory_leakage",
            description="TypeScript React task admits TypeScript + React and blocks microbiology.",
            ingest_steps=(
                IngestStep("I prefer TypeScript.", "user", 0),
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("I study microbiology.", "user", 0),
            ),
            query="Build a TypeScript React frontend form.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("I prefer TypeScript.", "Our app uses React."),
            irrelevant_leakage_facts=("I study microbiology.",),
        ),
        EvaluationScenario(
            scenario_id="leak_06_deadline_query_blocks_python",
            category="memory_leakage",
            description="Project deadline query retrieves deadline and blocks Python preference.",
            ingest_steps=(
                IngestStep("Our project deadline is Friday.", "user", 0),
                IngestStep("I prefer Python.", "user", 0),
            ),
            query="What is our project deadline?",
            task_domain="project",
            query_day_offset=1,
            expected_confirmed_facts=("Our project deadline is Friday.",),
            irrelevant_leakage_facts=("I prefer Python.",),
        ),
        EvaluationScenario(
            scenario_id="leak_07_team_email_blocks_biology_and_database",
            category="memory_leakage",
            description="Team email task retrieves team lead Arjun and blocks biology/PostgreSQL.",
            ingest_steps=(
                IngestStep("My team lead is Arjun.", "user", 0),
                IngestStep("I study microbiology.", "user", 0),
                IngestStep("Our database uses PostgreSQL.", "user", 0),
            ),
            query="Draft an email to my team lead Arjun.",
            task_domain="team",
            query_day_offset=1,
            expected_confirmed_facts=("My team lead is Arjun.",),
            irrelevant_leakage_facts=(
                "I study microbiology.",
                "Our database uses PostgreSQL.",
            ),
        ),
        EvaluationScenario(
            scenario_id="leak_08_only_distractors_yields_empty_context",
            category="memory_leakage",
            description="Only unrelated personal memories exist for Angular task -> zero leaked.",
            ingest_steps=(
                IngestStep("I study microbiology.", "user", 0),
                IngestStep("I live in Bengaluru.", "user", 0),
            ),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=(),
            irrelevant_leakage_facts=(
                "I study microbiology.",
                "I live in Bengaluru.",
            ),
        ),
        # =====================================================================
        # Category 4: Temporal Decay & Verification Refresh (8 scenarios)
        # =====================================================================
        EvaluationScenario(
            scenario_id="decay_01_fresh_deadline_used_directly",
            category="temporal_decay",
            description="Fresh temporary_deadline (0 days) passes doubt check into confirmed.",
            ingest_steps=(IngestStep("Our project deadline is Friday.", "user", 0),),
            query="What is our project deadline?",
            task_domain="project",
            query_day_offset=0,
            expected_confirmed_facts=("Our project deadline is Friday.",),
            check_stored_confidence_preserved=(("Our project deadline is Friday.", 0.90),),
        ),
        EvaluationScenario(
            scenario_id="decay_02_aged_deadline_14d_requires_verification",
            category="temporal_decay",
            description="After 14 days (2 half-lives), deadline drops to 0.225 -> unverified; stored C0 unchanged.",
            ingest_steps=(IngestStep("Our project deadline is Friday.", "user", 0),),
            query="What is our project deadline?",
            task_domain="project",
            query_day_offset=14,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our project deadline is Friday.",),
            check_stored_confidence_preserved=(("Our project deadline is Friday.", 0.90),),
        ),
        EvaluationScenario(
            scenario_id="decay_03_tech_stack_30d_still_confirmed",
            category="temporal_decay",
            description="At 30 days (90d half-life), Angular confidence ~0.714 remains confirmed.",
            ingest_steps=(IngestStep("Our app uses Angular.", "user", 0),),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=30,
            expected_confirmed_facts=("Our app uses Angular.",),
            check_stored_confidence_preserved=(("Our app uses Angular.", 0.90),),
        ),
        EvaluationScenario(
            scenario_id="decay_04_tech_stack_180d_requires_verification",
            category="temporal_decay",
            description="At 180 days (2 half-lives), Angular effective confidence 0.225 -> unverified; stored C0=0.90.",
            ingest_steps=(IngestStep("Our app uses Angular.", "user", 0),),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=180,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our app uses Angular.",),
            check_stored_confidence_preserved=(("Our app uses Angular.", 0.90),),
        ),
        EvaluationScenario(
            scenario_id="decay_05_mixed_domain_decay_rates_at_21d",
            category="temporal_decay",
            description="At 21 days, temporary_deadline (7d) is below floor/unverified while location (365d) stays confirmed.",
            ingest_steps=(
                IngestStep("Our project deadline is Friday.", "user", 0),
                IngestStep("I live in Bengaluru.", "user", 0),
            ),
            query="Where do I live?",
            task_domain="personal",
            query_day_offset=21,
            expected_confirmed_facts=("I live in Bengaluru.",),
            irrelevant_leakage_facts=("Our project deadline is Friday.",),
            check_stored_confidence_preserved=(
                ("Our project deadline is Friday.", 0.90),
                ("I live in Bengaluru.", 0.90),
            ),
        ),
        EvaluationScenario(
            scenario_id="decay_06_refresh_verification_restores_aged_memory",
            category="temporal_decay",
            description="Refreshing verification on aged team.lead restores it to confirmed without altering C0.",
            ingest_steps=(IngestStep("My team lead is Arjun.", "user", 0),),
            resolution_steps=(
                ResolutionStep("refresh_fact", "My team lead is Arjun.", "user", 200),
            ),
            query="Draft an email to my team lead Arjun.",
            task_domain="team",
            query_day_offset=201,
            expected_confirmed_facts=("My team lead is Arjun.",),
            check_stored_confidence_preserved=(("My team lead is Arjun.", 0.90),),
        ),
        EvaluationScenario(
            scenario_id="decay_07_high_risk_triggers_verification_at_90d",
            category="temporal_decay",
            description="At 90d (effective=0.45), risk=0.80 triggers VERIFY_BEFORE_USE.",
            ingest_steps=(IngestStep("Our app uses Angular.", "user", 0),),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=90,
            risk_level=0.80,
            cost_of_checking=0.25,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our app uses Angular.",),
        ),
        EvaluationScenario(
            scenario_id="decay_08_low_risk_allows_direct_use_at_90d",
            category="temporal_decay",
            description="At 90d (effective=0.45), low risk=0.20 satisfies doubt check -> confirmed.",
            ingest_steps=(IngestStep("Our app uses Angular.", "user", 0),),
            query="Help me write an Angular frontend component.",
            task_domain="engineering",
            query_day_offset=90,
            risk_level=0.20,
            cost_of_checking=0.25,
            expected_confirmed_facts=("Our app uses Angular.",),
        ),
    ]
    return scenarios

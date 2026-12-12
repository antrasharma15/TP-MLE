"""Phase 3.2 unseen validation dataset (24 scenarios outside the original 34)."""

from evaluation.scenarios import EvaluationScenario, IngestStep, ResolutionStep


def build_unseen_validation_dataset() -> tuple[EvaluationScenario, ...]:
    """Return 24 unseen validation scenarios covering indirect queries, distractors,
    negation, conflicts, cross-domain leakage, and temporal decay.
    """
    return (
        # ------------------------------------------------------------------
        # 1. Indirect queries & synonyms (4 scenarios)
        # ------------------------------------------------------------------
        EvaluationScenario(
            scenario_id="val_ind_01_navbar_layout",
            category="indirect_queries",
            description="Indirect UI layout query without naming Next.js or frontend.",
            ingest_steps=(IngestStep("Our app uses Next.js.", "user", 0),),
            query="Build a responsive navbar layout.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our app uses Next.js.",),
        ),
        EvaluationScenario(
            scenario_id="val_ind_02_backend_middleware_synonym",
            category="indirect_queries",
            description="Indirect REST middleware query matching Express backend memory.",
            ingest_steps=(IngestStep("Our backend uses Express.", "tool", 0),),
            query="Optimize REST server request middleware.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our backend uses Express.",),
        ),
        EvaluationScenario(
            scenario_id="val_ind_03_relational_storage_synonym",
            category="indirect_queries",
            description="Indirect relational storage latency query matching SQLite memory.",
            ingest_steps=(IngestStep("Our database uses SQLite.", "tool", 0),),
            query="Reduce relational storage query latency.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our database uses SQLite.",),
        ),
        EvaluationScenario(
            scenario_id="val_ind_04_supervisor_note_synonym",
            category="indirect_queries",
            description="Indirect supervisor note query matching engineering manager Kavya.",
            ingest_steps=(IngestStep("Our engineering manager is Kavya.", "user", 0),),
            query="Send a weekly progress note to my supervisor.",
            task_domain="team",
            query_day_offset=1,
            expected_confirmed_facts=("Our engineering manager is Kavya.",),
        ),
        # ------------------------------------------------------------------
        # 2. Semantically similar distractors (4 scenarios)
        # ------------------------------------------------------------------
        EvaluationScenario(
            scenario_id="val_dist_01_postgres_vs_relational_algebra",
            category="similar_distractors",
            description="Separates active PostgreSQL database fact from relational-algebra coursework distractor.",
            ingest_steps=(
                IngestStep("Our database uses PostgreSQL.", "user", 0),
                IngestStep("I studied relational algebra in college.", "user", 0),
            ),
            query="Optimize SQL queries for our database.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our database uses PostgreSQL.",),
            irrelevant_leakage_facts=("I studied relational algebra in college.",),
        ),
        EvaluationScenario(
            scenario_id="val_dist_02_rust_vs_oxidized_iron",
            category="similar_distractors",
            description="Separates Rust programming preference from homonym iron-rust distractor.",
            ingest_steps=(
                IngestStep("I prefer Rust.", "user", 0),
                IngestStep("Rainwater caused rust on our old garden gate.", "user", 0),
            ),
            query="Write a Rust memory-safe parser.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("I prefer Rust.",),
            irrelevant_leakage_facts=("Rainwater caused rust on our old garden gate.",),
        ),
        EvaluationScenario(
            scenario_id="val_dist_03_svelte_vs_minimalist_design",
            category="similar_distractors",
            description="Separates Svelte framework fact from minimalist architecture distractor.",
            ingest_steps=(
                IngestStep("Our app uses Svelte.", "tool", 0),
                IngestStep("I admire sleek minimalist Swedish architecture.", "user", 0),
            ),
            query="Build a reactive web UI component.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our app uses Svelte.",),
            irrelevant_leakage_facts=("I admire sleek minimalist Swedish architecture.",),
        ),
        EvaluationScenario(
            scenario_id="val_dist_04_fastapi_vs_office_router",
            category="similar_distractors",
            description="Separates FastAPI backend fact from office network router distractor.",
            ingest_steps=(
                IngestStep("Our backend uses FastAPI.", "tool", 0),
                IngestStep("Our office router restarted unexpectedly yesterday.", "user", 0),
            ),
            query="Add rate limiting to our API endpoints.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our backend uses FastAPI.",),
            irrelevant_leakage_facts=("Our office router restarted unexpectedly yesterday.",),
        ),
        # ------------------------------------------------------------------
        # 3. Negation handling (4 scenarios)
        # ------------------------------------------------------------------
        EvaluationScenario(
            scenario_id="val_neg_01_not_react_with_angular",
            category="negation",
            description="Coexisting negated React claim alongside active Angular choice.",
            ingest_steps=(
                IngestStep("Our application does not use React.", "user", 0),
                IngestStep("Our app uses Angular.", "user", 1),
            ),
            query="Build a frontend widget.",
            task_domain="engineering",
            query_day_offset=2,
            expected_confirmed_facts=("Our app uses Angular.",),
        ),
        EvaluationScenario(
            scenario_id="val_neg_02_react_then_negated_react_boundary",
            category="negation",
            description="Tests known Module 2 slot boundary when React is followed by negated React.",
            ingest_steps=(
                IngestStep("Our app uses React.", "user", 0),
                IngestStep("Our application does not use React.", "user", 2),
            ),
            query="Build a React frontend widget.",
            task_domain="engineering",
            query_day_offset=3,
            expected_confirmed_facts=(),
            stale_forbidden_facts=("Our app uses React.",),
        ),
        EvaluationScenario(
            scenario_id="val_neg_03_negated_java_replaced_by_kotlin",
            category="negation",
            description="Java preference followed by negated Java and explicit Kotlin replacement.",
            ingest_steps=(
                IngestStep("I prefer Java.", "user", 0),
                IngestStep("I do not prefer Java.", "user", 1),
                IngestStep("I prefer Kotlin.", "user", 2),
                IngestStep("My preferred language is Kotlin.", "tool", 3),
            ),
            query="Recommend a language for an Android service.",
            task_domain="engineering",
            query_day_offset=4,
            expected_confirmed_facts=("I prefer Kotlin.",),
            stale_forbidden_facts=("I prefer Java.",),
        ),
        EvaluationScenario(
            scenario_id="val_neg_04_stopped_mongo_uses_postgres",
            category="negation",
            description="Negated legacy MongoDB statement paired with active PostgreSQL database fact.",
            ingest_steps=(
                IngestStep("We stopped using MongoDB.", "user", 0),
                IngestStep("Our database uses PostgreSQL.", "tool", 1),
            ),
            query="Write a migration script for our database.",
            task_domain="engineering",
            query_day_offset=2,
            expected_confirmed_facts=("Our database uses PostgreSQL.",),
        ),
        # ------------------------------------------------------------------
        # 4. Conflicting memories (4 scenarios)
        # ------------------------------------------------------------------
        EvaluationScenario(
            scenario_id="val_con_01_fastapi_to_django_corroborated",
            category="conflicting_memories",
            description="Corroborated migration from FastAPI to Django supersedes FastAPI.",
            ingest_steps=(
                IngestStep("Our backend uses FastAPI.", "user", 0),
                IngestStep("We switched to Django.", "user", 3),
                IngestStep("Our backend uses Django.", "tool", 4),
            ),
            query="Add an authentication endpoint for our API.",
            task_domain="engineering",
            query_day_offset=5,
            expected_confirmed_facts=("We switched to Django.", "Our backend uses Django."),
            stale_forbidden_facts=("Our backend uses FastAPI.",),
        ),
        EvaluationScenario(
            scenario_id="val_con_02_redis_vs_sqlite_unresolved",
            category="conflicting_memories",
            description="Single conflicting Redis vs SQLite update stays unverified.",
            ingest_steps=(
                IngestStep("Our database uses Redis.", "user", 0),
                IngestStep("Our database uses SQLite.", "user", 2),
            ),
            query="Check our project database configuration.",
            task_domain="engineering",
            query_day_offset=3,
            expected_confirmed_facts=(),
            expected_unverified_facts=(
                "Our database uses Redis.",
                "Our database uses SQLite.",
            ),
        ),
        EvaluationScenario(
            scenario_id="val_con_03_pune_to_hyderabad_resolved",
            category="conflicting_memories",
            description="Explicit user resolution confirms Hyderabad over Pune.",
            ingest_steps=(
                IngestStep("I live in Pune.", "user", 0),
                IngestStep("I am based in Hyderabad.", "user", 3),
            ),
            resolution_steps=(
                ResolutionStep("resolve_first_conflict", "I am based in Hyderabad.", "user", 4),
            ),
            query="Where am I currently located?",
            task_domain="personal",
            query_day_offset=4,
            expected_confirmed_facts=("I am based in Hyderabad.",),
            stale_forbidden_facts=("I live in Pune.",),
        ),
        EvaluationScenario(
            scenario_id="val_con_04_low_trust_db_rumor_suppressed",
            category="conflicting_memories",
            description="Low-trust agent inference MySQL rumor is suppressed against tool PostgreSQL fact.",
            ingest_steps=(
                IngestStep("Our database uses PostgreSQL.", "tool", 0),
                IngestStep("Our database uses MySQL.", "agent_inference", 1),
            ),
            query="Optimize our database connection pool.",
            task_domain="engineering",
            query_day_offset=2,
            expected_confirmed_facts=("Our database uses PostgreSQL.",),
            stale_forbidden_facts=("Our database uses MySQL.",),
        ),
        # ------------------------------------------------------------------
        # 5. Cross-domain leakage (4 scenarios)
        # ------------------------------------------------------------------
        EvaluationScenario(
            scenario_id="val_leak_01_go_vs_python_and_baking",
            category="cross_domain_leakage",
            description="Go backend query blocks Python preference and sourdough hobby.",
            ingest_steps=(
                IngestStep("Our backend uses Go.", "tool", 0),
                IngestStep("I prefer Python.", "user", 0),
                IngestStep("I enjoy baking sourdough bread.", "user", 0),
            ),
            query="Build a Go HTTP handler.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our backend uses Go.",),
            irrelevant_leakage_facts=(
                "I prefer Python.",
                "I enjoy baking sourdough bread.",
            ),
        ),
        EvaluationScenario(
            scenario_id="val_leak_02_nextjs_vs_rust_and_astronomy",
            category="cross_domain_leakage",
            description="TypeScript UI query blocks Rust preference and astronomy hobby.",
            ingest_steps=(
                IngestStep("Our frontend uses Next.js.", "tool", 0),
                IngestStep("I prefer Rust.", "user", 0),
                IngestStep("I read astronomy books every night.", "user", 0),
            ),
            query="Write a TypeScript form component.",
            task_domain="engineering",
            query_day_offset=1,
            expected_confirmed_facts=("Our frontend uses Next.js.",),
            irrelevant_leakage_facts=(
                "I prefer Rust.",
                "I read astronomy books every night.",
            ),
        ),
        EvaluationScenario(
            scenario_id="val_leak_03_team_email_blocks_db_and_city",
            category="cross_domain_leakage",
            description="Team email task retrieves team lead while blocking PostgreSQL and Jaipur facts.",
            ingest_steps=(
                IngestStep("Our team lead is Kavya.", "user", 0),
                IngestStep("Our database uses PostgreSQL.", "tool", 0),
                IngestStep("My home city is Jaipur.", "user", 0),
            ),
            query="Draft a status update email to our team lead.",
            task_domain="team",
            query_day_offset=1,
            expected_confirmed_facts=("Our team lead is Kavya.",),
            irrelevant_leakage_facts=(
                "Our database uses PostgreSQL.",
                "My home city is Jaipur.",
            ),
        ),
        EvaluationScenario(
            scenario_id="val_leak_04_deadline_blocks_cpp_and_city",
            category="cross_domain_leakage",
            description="Project milestone query retrieves release date while blocking C++ and Kochi.",
            ingest_steps=(
                IngestStep("Our release date is Wednesday.", "user", 0),
                IngestStep("I prefer C++.", "user", 0),
                IngestStep("My home city is Kochi.", "user", 0),
            ),
            query="Summarize upcoming release milestones.",
            task_domain="project",
            query_day_offset=1,
            expected_confirmed_facts=("Our release date is Wednesday.",),
            irrelevant_leakage_facts=("I prefer C++.", "My home city is Kochi."),
        ),
        # ------------------------------------------------------------------
        # 6. Temporal decay & verification (4 scenarios)
        # ------------------------------------------------------------------
        EvaluationScenario(
            scenario_id="val_dec_01_deadline_below_floor_at_21d",
            category="temporal_decay_validation",
            description="Temporary 7-day half-life deadline decays below 0.20 floor after 21 days.",
            ingest_steps=(IngestStep("Our project deadline is Wednesday.", "user", 0),),
            query="What is our project deadline?",
            task_domain="project",
            query_day_offset=21,
            expected_confirmed_facts=(),
            expected_unverified_facts=(),
            irrelevant_leakage_facts=("Our project deadline is Wednesday.",),
        ),
        EvaluationScenario(
            scenario_id="val_dec_02_deadline_refreshed_at_21d",
            category="temporal_decay_validation",
            description="Refreshed deadline on day 20 remains confirmed on day 21.",
            ingest_steps=(IngestStep("Our project deadline is Wednesday.", "user", 0),),
            resolution_steps=(
                ResolutionStep("refresh_fact", "Our project deadline is Wednesday.", "user", 20),
            ),
            query="What is our project deadline?",
            task_domain="project",
            query_day_offset=21,
            expected_confirmed_facts=("Our project deadline is Wednesday.",),
            check_stored_confidence_preserved=(
                ("Our project deadline is Wednesday.", 0.90),
            ),
        ),
        EvaluationScenario(
            scenario_id="val_dec_03_backend_180d_high_risk_unverified",
            category="temporal_decay_validation",
            description="180-day backend memory enters unverified context under high risk without changing C0.",
            ingest_steps=(IngestStep("Our backend uses Django.", "user", 0),),
            query="Which backend framework handles authentication?",
            task_domain="engineering",
            query_day_offset=180,
            risk_level=0.80,
            cost_of_checking=0.25,
            expected_confirmed_facts=(),
            expected_unverified_facts=("Our backend uses Django.",),
            check_stored_confidence_preserved=(("Our backend uses Django.", 0.90),),
        ),
        EvaluationScenario(
            scenario_id="val_dec_04_backend_90d_low_risk_confirmed",
            category="temporal_decay_validation",
            description="90-day tool backend memory stays confirmed under low risk without changing C0.",
            ingest_steps=(IngestStep("Our backend uses Express.", "tool", 0),),
            query="Which backend framework handles routes?",
            task_domain="engineering",
            query_day_offset=90,
            risk_level=0.20,
            cost_of_checking=0.25,
            expected_confirmed_facts=("Our backend uses Express.",),
            check_stored_confidence_preserved=(("Our backend uses Express.", 0.95),),
        ),
    )

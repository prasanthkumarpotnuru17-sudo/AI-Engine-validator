"""
Scoring multipliers for Consistency, JD Disqualifiers, Geography, and behavioral signals.
"""

from __future__ import annotations

import logging
from datetime import date
from app.config.scoring_config import ScoringConfig
from app.models.candidate import Candidate, SkillProficiency
from app.utils.text import contains_any, normalize_for_matching

logger = logging.getLogger(__name__)


def calculate_consistency_multiplier(
    candidate: Candidate,
    config: ScoringConfig
) -> float:
    """
    Consistency Multiplier (0.5 to 1.0): Checks if claimed expert/advanced
    skills are actually mentioned in career history description texts.
    """
    cfg = config.consistency
    skills = candidate.skills
    if not skills:
        return cfg.ceiling

    consistency_scores = []
    descriptions = " ".join(entry.description.lower() for entry in candidate.career_history)

    for skill in skills:
        if skill.proficiency in (SkillProficiency.EXPERT, SkillProficiency.ADVANCED):
            norm_name = normalize_for_matching(skill.name)
            # Check if skill name or sub-phrases exist in role descriptions
            if norm_name in descriptions or skill.name.lower() in descriptions:
                consistency_scores.append(1.0)
            else:
                consistency_scores.append(0.5)  # Inconsistency penalty
        else:
            # Beginner/Intermediate skill claims do not trigger penalty if omitted
            consistency_scores.append(1.0)

    avg_consistency = sum(consistency_scores) / len(consistency_scores)
    multiplier = cfg.floor + (cfg.ceiling - cfg.floor) * avg_consistency
    return float(multiplier)


def calculate_jd_disqualifier_multiplier(
    candidate: Candidate,
    config: ScoringConfig,
    reference_date: date
) -> tuple[float, list[str]]:
    """
    JD Disqualifier Multipliers: Checks academic-only, consulting-only,
    wrong domain, LangChain-only, architecture drift, or job hoppers.
    Returns (multiplier_value, list of triggered disqualifiers).
    """
    cfg = config.jd_disqualifiers
    triggered: list[str] = []
    multipliers: list[float] = []

    history = candidate.career_history
    descriptions_combined = " ".join(entry.description.lower() for entry in history)

    # 1. Pure Research Only Exclusions
    has_research = contains_any(descriptions_combined, cfg.research_keywords)
    has_production = contains_any(descriptions_combined, config.production_keywords)
    if has_research and not has_production:
        triggered.append("pure_research_only")
        multipliers.append(cfg.pure_research_only)

    # 2. Consulting Only Career Exclusions
    firm_keywords = config.consulting_firms.firms
    all_consulting = True
    for entry in history:
        comp = entry.company.lower()
        # If any company is not matching a known consulting firm prefix/substring, it's not consulting-only
        is_consulting = any(firm in comp for firm in firm_keywords)
        if not is_consulting:
            all_consulting = False
            break
    if all_consulting:
        triggered.append("consulting_only_career")
        multipliers.append(cfg.consulting_only_career)

    # 3. Wrong Domain Primary Exclusions (CV/Speech/Robotics without NLP/IR)
    has_wrong_domain = contains_any(descriptions_combined, cfg.wrong_domain_keywords)
    has_right_domain = contains_any(descriptions_combined, config.ai_ml_keywords)
    if has_wrong_domain and not has_right_domain:
        triggered.append("wrong_domain_primary")
        multipliers.append(cfg.wrong_domain_primary)

    # 4. Recent Only LLM Wrapper Exclusions
    has_llm_wrapper = contains_any(descriptions_combined, ("langchain", "openai", "wrapper", "gpt-4"))
    total_months = sum(entry.duration_months for entry in history)
    if has_llm_wrapper and total_months <= cfg.recent_only_llm_wrapper_months:
        triggered.append("recent_only_llm_wrapper")
        multipliers.append(cfg.recent_only_llm_wrapper)

    # 5. Architecture Drift Exclusions
    current_role = next((entry for entry in history if entry.is_current), None)
    if current_role:
        title = current_role.title.lower()
        is_lead_architect = any(word in title for word in ("architect", "lead", "manager", "director", "head"))
        has_coding = contains_any(current_role.description, ("python", "code", "coding", "write", "develop", "implement", "build"))
        
        # Check start date to see if they've been in it > 18 months
        months_in_role = (reference_date.year - current_role.start_date.year) * 12 + (reference_date.month - current_role.start_date.month)
        
        if is_lead_architect and not has_coding and months_in_role >= cfg.architecture_drift_months:
            triggered.append("architecture_drift")
            multipliers.append(cfg.architecture_drift)

    # 6. Title Chaser (Job Hoppers) Exclusions
    if len(history) >= 2:
        avg_months = sum(entry.duration_months for entry in history) / len(history)
        if avg_months < cfg.title_chaser_duration_threshold_months:
            triggered.append("title_chaser")
            multipliers.append(cfg.title_chaser)

    if not multipliers:
        return cfg.none_triggered, ["none_triggered"]
    
    # Apply the most severe penalty (minimum multiplier)
    min_mult = min(multipliers)
    return min_mult, triggered


def calculate_geographic_multiplier(
    candidate: Candidate,
    config: ScoringConfig
) -> tuple[float, str]:
    """
    Geographic Multiplier: Scores location fit based on hubs or relocation settings.
    Returns (multiplier_value, geographic_status_label).
    """
    cfg = config.geographic
    loc = candidate.profile.location.lower()
    country = candidate.profile.country.lower()
    
    # 1. Preferred Hub check
    if any(city in loc for city in cfg.preferred_cities):
        return cfg.preferred_hub, "preferred_hub"
        
    # 2. Welcomed Secondary Hub check
    if any(city in loc for city in cfg.welcomed_cities):
        return cfg.welcomed_city, "welcomed_city"
        
    # 3. Rest of India check
    if "india" in country or "india" in loc:
        return cfg.other_india, "other_india"
        
    # 4. Outside India depends on Relocation flag
    if candidate.redrob_signals.willing_to_relocate:
        return cfg.outside_india_relocatable, "outside_india_relocatable"
    else:
        return cfg.outside_india_not_relocatable, "outside_india_not_relocatable"


def calculate_behavioral_multiplier(
    candidate: Candidate,
    config: ScoringConfig,
    reference_date: date
) -> float:
    """
    Behavioral Multiplier (0.5 to 1.1): Scores candidate activity and availability on Redrob.
    """
    cfg = config.behavioral
    signals = candidate.redrob_signals
    
    # 1. Open to Work (+0.2)
    score_open = 0.2 if signals.open_to_work_flag else 0.0
    
    # 2. Recruiter Response Rate (+0.2 max)
    score_response = signals.recruiter_response_rate * 0.2
    
    # 3. Staleness Decay (+0.2 max)
    days_stale = (reference_date - signals.last_active_date).days
    if days_stale <= cfg.activity_decay_start_days:
        score_active = 0.2
    elif days_stale >= cfg.activity_decay_floor_days:
        score_active = 0.0
    else:
        decay_range = cfg.activity_decay_floor_days - cfg.activity_decay_start_days
        score_active = 0.2 * (1.0 - (days_stale - cfg.activity_decay_start_days) / decay_range)
        
    # 4. Notice Period (+0.2 max)
    score_notice = 0.2 if signals.notice_period_days <= cfg.notice_period_soft_threshold_days else 0.0
    
    # 5. Interview Completion Rate (+0.2 max)
    score_interview = signals.interview_completion_rate * 0.2
    
    # Sum components to get behavioral index (range 0.0 to 1.0)
    behavioral_index = score_open + score_response + score_active + score_notice + score_interview
    behavioral_index = min(1.0, max(0.0, behavioral_index))
    
    # Scale to behavioral multiplier bounds
    multiplier = cfg.floor + (cfg.ceiling - cfg.floor) * behavioral_index
    return float(multiplier)

def decide_action(p_value):
    if p_value < 0.01:
        return "fallback_to_slm"
    elif p_value < 0.05:
        return "trigger_retraining"
    else:
        return "monitor_only"

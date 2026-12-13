"""One vectorizable objective for native fits, validation and paired resampling."""


def score(ray, span, line, frc):
    """Span is the longest consecutive fraction minus the mean displaced control."""
    return 0.4 * ray + 0.4 * span + 0.1 * (line + frc)


def loss(ray, span, line, frc):
    """JAX minimizes the negative score. No additive penalties."""
    return -score(ray, span, line, frc)


def eligible(high_frequency_rms_ratio):
    return high_frequency_rms_ratio >= 0.5

"""Feature models for the Background Lab synthetic curve builder.

Qt-free computational core for the Background Lab mini-app.  Defines the
background and signal feature catalog, piecewise background composition,
amplitude normalisation, and additive Gaussian noise so the logic can be
unit-tested and reused by tuning tools without importing any GUI code.

Conventions:
    * Background features are evaluated on a *region-local* coordinate
      ``xi = x - region_start`` so polynomial and exponential coefficients
      stay well-scaled regardless of the absolute x range.  Each feature
      also accepts a ``shift`` applied to that local coordinate: the
      feature is evaluated as ``f(xi - shift)``, so ``shift = -5``
      manifests as ``f(xi + 5)``.
    * The deterministic background shape is normalised so its maximum
      equals a user-chosen value, and noise is added *after* that
      normalisation so the noise sigma stays in absolute current units.
    * Signal peaks are evaluated on the absolute x coordinate.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sympy import Symbol, lambdify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


#: Multiplier converting a Gaussian sigma to its FWHM: 2*sqrt(2*ln 2).
GAUSSIAN_FWHM_FACTOR = 2.0 * float(np.sqrt(2.0 * np.log(2.0)))


# ---------------------------------------------------------------------------
# Parameter specifications (drive automatic GUI form generation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """Describe one tunable parameter of a feature for the GUI layer.

    Attributes:
        key: Attribute name on the feature dataclass.
        label: Human-readable label shown next to the spin box.
        default: Initial value when the feature is created.
        minimum: Lowest value allowed in the GUI spin box.
        maximum: Highest value allowed in the GUI spin box.
        decimals: Number of decimals shown in the spin box.
        step: Single-step increment for the spin box arrows.
    """

    key: str
    label: str
    default: float
    minimum: float = -1e9
    maximum: float = 1e9
    decimals: int = 6
    step: float = 0.1


class Feature:
    """Base class for all evaluatable curve features."""

    #: Short display name used in menus and the feature manager dialog.
    display_name: str = "Feature"
    #: Stable type tag used for JSON recipe serialisation.
    type_tag: str = "feature"

    def param_specs(self) -> list[ParamSpec]:
        """Return the tunable parameter descriptions for this feature."""
        raise NotImplementedError

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the feature on the given coordinate array."""
        raise NotImplementedError

    def summary(self) -> str:
        """Return a one-line human summary of the current parameters."""
        parts = ", ".join(
            f"{spec.label}={getattr(self, spec.key):g}" for spec in self.param_specs()
        )
        return f"{self.display_name} ({parts})"


# ---------------------------------------------------------------------------
# Background features — evaluated on region-local xi = x - region_start
# ---------------------------------------------------------------------------


@dataclass
class PolynomialFeature(Feature):
    """Polynomial background ``y = sum_i coeffs[i] * xi**i``.

    The coefficient list length defines the polynomial order: one
    coefficient is a constant, two is linear, and so on.  Users tune the
    order and each coefficient individually.
    """

    coefficients: list[float] = field(default_factory=lambda: [0.0, 1.0])
    shift: float = 0.0

    display_name = "Polynomial"
    type_tag = "polynomial"

    def param_specs(self) -> list[ParamSpec]:
        # Coefficients are edited through a dedicated GUI widget, not the
        # generic spin-box form, so no ParamSpec entries are returned here.
        # The shift spin lives on the dedicated row widget too.
        return []

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        shifted = x - self.shift
        result = np.zeros_like(shifted, dtype=float)
        for power, coefficient in enumerate(self.coefficients):
            result += coefficient * np.power(shifted, power)
        return result

    def summary(self) -> str:
        order = len(self.coefficients) - 1
        terms = ", ".join(f"c{i}={c:g}" for i, c in enumerate(self.coefficients))
        return f"Polynomial order {order} ({terms})"


@dataclass
class AsymptoticRiseFeature(Feature):
    """Asymptotic rising background ``A * (1 - exp(-a * xi))``."""

    amplitude: float = 1.0
    rate: float = 5.0
    shift: float = 0.0

    display_name = "Asymptotic rise"
    type_tag = "asymptotic_rise"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (plateau)", 1.0),
            ParamSpec("rate", "a (rate)", 5.0, minimum=0.0),
            ParamSpec("shift", "shift", 0.0, step=0.01),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self.amplitude * (1.0 - np.exp(-self.rate * (x - self.shift)))


@dataclass
class SinusoidFeature(Feature):
    """Sinusoidal background ``A * sin(2*pi*xi/wavelength + phase)``."""

    amplitude: float = 1.0
    wavelength: float = 0.2
    phase: float = 0.0
    shift: float = 0.0

    display_name = "Sinusoid"
    type_tag = "sinusoid"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (amplitude)", 1.0),
            ParamSpec("wavelength", "wavelength", 0.2, minimum=1e-9),
            ParamSpec("phase", "phase (rad)", 0.0),
            ParamSpec("shift", "shift", 0.0, step=0.01),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        # Clamp the wavelength so a zero from a hand-edited recipe cannot
        # produce a divide-by-zero; a zero wavelength is meaningless anyway.
        wavelength = max(float(self.wavelength), 1e-12)
        shifted = x - self.shift
        return self.amplitude * np.sin(2.0 * np.pi * shifted / wavelength + self.phase)

    def periods_over(self, span: float) -> float:
        """Return how many full periods fit in the given x span."""
        if self.wavelength <= 0:
            return float("inf")
        return span / self.wavelength


@dataclass
class LogRiseFeature(Feature):
    """Logarithmic rising background ``A * ln(1 + a*xi)`` for ``xi >= 0``."""

    amplitude: float = 1.0
    rate: float = 5.0
    shift: float = 0.0

    display_name = "Logarithmic rise"
    type_tag = "log_rise"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (scale)", 1.0),
            ParamSpec("rate", "a (rate)", 5.0, minimum=0.0),
            ParamSpec("shift", "shift", 0.0, step=0.01),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        # Clip into the log domain so negative interiors cannot produce NaNs.
        return self.amplitude * np.log1p(np.clip(self.rate * (x - self.shift), 0.0, None))


@dataclass
class ExpDecayFeature(Feature):
    """Exponential decay background ``A * exp(-a * xi)``."""

    amplitude: float = 1.0
    rate: float = 5.0
    shift: float = 0.0

    display_name = "Exponential decay"
    type_tag = "exp_decay"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (start)", 1.0),
            ParamSpec("rate", "a (decay rate)", 5.0, minimum=0.0),
            ParamSpec("shift", "shift", 0.0, step=0.01),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self.amplitude * np.exp(-self.rate * (x - self.shift))


@dataclass
class ExpRiseFeature(Feature):
    """Exponential rise background ``A * exp(a * xi)``."""

    amplitude: float = 0.1
    rate: float = 5.0
    shift: float = 0.0

    display_name = "Exponential rise"
    type_tag = "exp_rise"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (scale)", 0.1),
            ParamSpec("rate", "a (growth rate)", 5.0, minimum=0.0),
            ParamSpec("shift", "shift", 0.0, step=0.01),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self.amplitude * np.exp(self.rate * (x - self.shift))


@dataclass
class CustomExpressionFeature(Feature):
    """Free-form background expression with user-named parameters.

    Accepts LaTeX (parsed with ``sympy.parsing.latex.parse_latex``) or a
    plain math string such as ``A * x**2 + b * sin(x)``, following the
    same approach as the curve fitting module's custom models.  ``x`` is
    the independent variable (region-local, like all background
    features); every other name becomes a tunable parameter.

    Attributes:
        expression: The expression text entered by the user.
        parameters: Named tunable constants used in the expression.
    """

    expression: str = "A * x**2"
    parameters: dict[str, float] = field(default_factory=lambda: {"A": 1.0})
    shift: float = 0.0

    display_name = "Custom expression"
    type_tag = "custom_expression"

    def param_specs(self) -> list[ParamSpec]:
        # Parameters are dynamic (user-named), so the GUI uses a dedicated
        # row widget rather than the generic spin-box form.
        return []

    def _compiled(self) -> tuple[Callable[..., np.ndarray], list[str]]:
        """Parse and lambdify the expression, caching by text and names."""
        names = sorted(self.parameters)
        cache = getattr(self, "_compile_cache", None)
        if cache is not None and cache[0] == self.expression and cache[1] == names:
            return cache[2], names
        function = _compile_expression(self.expression, names)
        self._compile_cache = (self.expression, names, function)
        return function, names

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        function, names = self._compiled()
        values = [float(self.parameters[name]) for name in names]
        # Custom expressions can legitimately hit singularities (1/x etc.);
        # let them produce inf/NaN, which the plotter renders as gaps.
        with np.errstate(all="ignore"):
            return np.asarray(function(x - self.shift, *values), dtype=float)

    def summary(self) -> str:
        parts = ", ".join(f"{name}={value:g}" for name, value in sorted(self.parameters.items()))
        return f"Custom expression [{self.expression}] ({parts})"


# ---------------------------------------------------------------------------
# Signal features — evaluated on the absolute x coordinate
# ---------------------------------------------------------------------------


@dataclass
class GaussianPeakFeature(Feature):
    """Symmetric Gaussian peak ``A * exp(-(x-mu)^2 / (2*sigma^2))``."""

    amplitude: float = 1.0
    center: float = 0.0
    sigma: float = 0.05

    display_name = "Symmetric peak (Gaussian)"
    type_tag = "gaussian_peak"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (height)", 1.0),
            ParamSpec("center", "mu (center)", 0.0),
            ParamSpec("sigma", "sigma (width)", 0.05, minimum=1e-9),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        # Clamp sigma so a zero width cannot divide by zero.
        sigma = max(float(self.sigma), 1e-12)
        return self.amplitude * np.exp(-0.5 * ((x - self.center) / sigma) ** 2)


@dataclass
class SkewedPeakFeature(Feature):
    """Split-Gaussian peak with independent left/right widths.

    ``x < center`` uses ``sigma_left`` and ``x >= center`` uses
    ``sigma_right``.  A wider right sigma gives a forward (right-tailed)
    skew; a wider left sigma gives a backward (left-tailed) skew.  The
    ``skew`` sign is cosmetic metadata so recipes remember the user's
    intent, and the peak stays continuous at the center by construction.
    """

    amplitude: float = 1.0
    center: float = 0.0
    sigma_left: float = 0.05
    sigma_right: float = 0.10
    skew: str = "forward"

    display_name = "Skewed peak (split Gaussian)"
    type_tag = "skewed_peak"

    def param_specs(self) -> list[ParamSpec]:
        return [
            ParamSpec("amplitude", "A (height)", 1.0),
            ParamSpec("center", "mu (center)", 0.0),
            ParamSpec("sigma_left", "sigma left", 0.05, minimum=1e-9),
            ParamSpec("sigma_right", "sigma right", 0.10, minimum=1e-9),
        ]

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        sigma = np.where(x < self.center, self.sigma_left, self.sigma_right)
        # Clamp both widths so zeros from hand-edited recipes cannot
        # divide by zero.
        sigma = np.maximum(sigma, 1e-12)
        return self.amplitude * np.exp(-0.5 * ((x - self.center) / sigma) ** 2)

    def summary(self) -> str:
        base = ", ".join(
            f"{spec.label}={getattr(self, spec.key):g}" for spec in self.param_specs()
        )
        return f"{self.display_name} [{self.skew}] ({base})"


# ---------------------------------------------------------------------------
# Registries, noise, and piecewise composition
# ---------------------------------------------------------------------------

#: Menu entries offered for the background curve, in display order.
BACKGROUND_FEATURE_MENU: list[tuple[str, Callable[[], Feature]]] = [
    ("Polynomial", PolynomialFeature),
    ("Asymptotic rise  A*(1 - exp(-a*x))", AsymptoticRiseFeature),
    ("Sinusoid  A*sin(2*pi*x/wavelength + phase)", SinusoidFeature),
    ("Logarithmic rise  A*ln(1 + a*x)", LogRiseFeature),
    ("Exponential decay  A*exp(-a*x)", ExpDecayFeature),
    ("Exponential rise  A*exp(a*x)", ExpRiseFeature),
    ("Custom expression (LaTeX or plain math)", CustomExpressionFeature),
]

#: Menu entries offered for the signal curve, in display order.  The two
#: skewed entries preset the split-Gaussian widths in the matching direction.
SIGNAL_FEATURE_MENU: list[tuple[str, Callable[[], Feature]]] = [
    ("Symmetric peak (Gaussian)", GaussianPeakFeature),
    (
        "Forward-skewed peak (right tail)",
        lambda: SkewedPeakFeature(sigma_left=0.05, sigma_right=0.15, skew="forward"),
    ),
    (
        "Backward-skewed peak (left tail)",
        lambda: SkewedPeakFeature(sigma_left=0.15, sigma_right=0.05, skew="backward"),
    ),
]

_FEATURE_TYPES: dict[str, type[Feature]] = {
    cls.type_tag: cls
    for cls in (
        PolynomialFeature,
        AsymptoticRiseFeature,
        SinusoidFeature,
        LogRiseFeature,
        ExpDecayFeature,
        ExpRiseFeature,
        CustomExpressionFeature,
        GaussianPeakFeature,
        SkewedPeakFeature,
    )
}



def _normalize_expression_text(expression_text: str) -> str:
    """Convert a small LaTeX-like subset into a SymPy-friendly expression."""
    normalized_text = expression_text.strip()
    normalized_text = normalized_text.replace("\\left", "").replace("\\right", "")
    normalized_text = normalized_text.replace("{", "(").replace("}", ")")
    normalized_text = re.sub(r"\\\s*frac\s*\(([^()]*)\)\s*\(([^()]*)\)", r"(\1)/(\2)", normalized_text)
    normalized_text = re.sub(r"([A-Za-z0-9_\)])\s+([A-Za-z_(])", r"\1*\2", normalized_text)
    normalized_text = normalized_text.replace("^", "**")
    return normalized_text


def _compile_expression(expression: str, parameter_names: list[str]) -> Callable[..., np.ndarray]:
    """Lambdify an expression over ``x`` plus the named parameters.

    The parser runs with ``x`` and the parameter names bound as symbols in
    its local namespace, so multi-character names like ``amp`` survive the
    implicit-multiplication transformation instead of being split into
    single-letter products.
    """
    if not expression.strip():
        raise ValueError("Custom expression is empty.")
    x_symbol = Symbol("x")
    parameter_symbols = [Symbol(name) for name in parameter_names]
    local_namespace = {"x": x_symbol, **{name: symbol for name, symbol in zip(parameter_names, parameter_symbols)}}
    try:
        parsed = _parse_expression_text_with_locals(expression, local_namespace)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse custom expression {expression!r}: {exc}") from exc
    allowed = {x_symbol, *parameter_symbols}
    unknown = sorted({str(symbol) for symbol in parsed.free_symbols} - {str(s) for s in allowed})
    if unknown:
        raise ValueError(
            f"Custom expression uses unknown name(s): {', '.join(unknown)}. "
            "Add them as parameters or fix the expression."
        )
    return lambdify((x_symbol, *parameter_symbols), parsed, modules="numpy")


def _parse_expression_text_with_locals(expression_text: str, local_namespace: dict[str, Symbol]):
    """Parse expression text with ``x`` and parameter names pre-bound.

    Mirrors the curve fitting module's approach: try the LaTeX parser
    first, then fall back to a normalized SymPy parse for inputs such as
    ``A x^2 + b x``.
    """
    try:
        return parse_latex(expression_text)
    except Exception:
        normalized_text = _normalize_expression_text(expression_text)
        transformations = standard_transformations + (
            convert_xor,
            implicit_multiplication_application,
        )
        return parse_expr(
            normalized_text,
            local_dict=local_namespace,
            transformations=transformations,
        )


@dataclass
class NoiseConfig:
    """Additive Gaussian noise applied to the finished background curve.

    Attributes:
        enabled: Whether noise is added at all.
        sigma: Standard deviation in absolute current units.
        seed: Fixed RNG seed so generated curves are reproducible.
    """

    enabled: bool = False
    sigma: float = 0.01
    seed: int = 42

    def apply(self, y: np.ndarray) -> np.ndarray:
        """Return ``y`` with optional Gaussian noise added."""
        if not self.enabled or self.sigma <= 0:
            return y
        rng = np.random.default_rng(self.seed)
        return y + rng.normal(0.0, self.sigma, size=y.shape)


@dataclass
class BackgroundRegion:
    """One piecewise region of the background curve.

    Attributes:
        start: Absolute x where the region begins (inclusive).
        end: Absolute x where the region ends (inclusive).
        features: Background features summed inside this region.
    """

    start: float
    end: float
    features: list[Feature] = field(default_factory=list)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the region's contribution on the full x grid.

        Points outside ``[start, end]`` contribute exactly zero so regions
        can be summed directly; jumps at boundaries are allowed by design.
        """
        result = np.zeros_like(x, dtype=float)
        mask = (x >= self.start) & (x <= self.end)
        if not np.any(mask):
            return result
        # Region-local coordinate keeps coefficients well-scaled.
        xi = x[mask] - self.start
        local = np.zeros_like(xi)
        for feature in self.features:
            local += feature.evaluate(xi)
        result[mask] = local
        return result


def evaluate_background(
    x: np.ndarray,
    regions: list[BackgroundRegion],
    target_max: float | None = None,
    noise: NoiseConfig | None = None,
) -> np.ndarray:
    """Evaluate the complete background curve.

    The deterministic shape is summed over all regions, then linearly
    rescaled so its maximum equals ``target_max`` (when given and the raw
    maximum is non-zero), and finally optional Gaussian noise is added.
    Noise is applied last so ``sigma`` stays in absolute current units.

    Args:
        x: Absolute x grid.
        regions: Piecewise regions (a single full-range region when the
            user is not in piecewise mode).
        target_max: Desired maximum of the background, or None to keep
            the raw shape amplitude.
        noise: Optional noise configuration.

    Returns:
        The finished background curve evaluated on ``x``.
    """
    shape = np.zeros_like(x, dtype=float)
    for region in regions:
        shape += region.evaluate(x)

    if target_max is not None:
        raw_max = float(np.max(shape)) if shape.size else 0.0
        if raw_max > 0:
            shape = shape * (target_max / raw_max)

    if noise is not None:
        shape = noise.apply(shape)
    return shape


def evaluate_signal(x: np.ndarray, peaks: list[Feature]) -> np.ndarray:
    """Evaluate the signal curve as the sum of all peak features."""
    result = np.zeros_like(x, dtype=float)
    for peak in peaks:
        result += peak.evaluate(x)
    return result


def evaluate_background_components(
    x: np.ndarray,
    regions: list[BackgroundRegion],
    target_max: float | None = None,
) -> list[dict[str, Any]]:
    """Evaluate every background feature individually on the full x grid.

    Each component uses the same region masking and region-local
    coordinates as :func:`evaluate_background`, and is multiplied by the
    same normalisation factor, so the faded component curves visually sum
    to the plotted total background.  Noise is excluded because it is a
    property of the finished curve, not of any single feature.

    Args:
        x: Absolute x grid.
        regions: Piecewise regions (a single full-range region when the
            user is not in piecewise mode).
        target_max: Desired maximum of the background, or None for the
            raw shape amplitude; must match the value used for the total.

    Returns:
        List of ``{"label": str, "curve": np.ndarray}`` entries, one per
        feature, ordered by region then insertion order.
    """
    # Recompute the same scale factor the total background uses.
    raw_total = np.zeros_like(x, dtype=float)
    for region in regions:
        raw_total += region.evaluate(x)
    scale = 1.0
    if target_max is not None:
        raw_max = float(np.max(raw_total)) if raw_total.size else 0.0
        if raw_max > 0:
            scale = target_max / raw_max

    components: list[dict[str, Any]] = []
    for region_index, region in enumerate(regions):
        mask = (x >= region.start) & (x <= region.end)
        xi = x[mask] - region.start
        for feature in region.features:
            curve = np.zeros_like(x, dtype=float)
            if np.any(mask):
                curve[mask] = feature.evaluate(xi)
            components.append(
                {
                    "label": f"Region {region_index + 1}: {feature.display_name}",
                    "curve": curve * scale,
                }
            )
    return components


def peak_summary(peaks: list[Feature]) -> list[dict[str, Any]]:
    """Return analytical per-peak attributes for a signal design.

    Because Background Lab builds peaks from exact parameters, the true
    FWHM is known analytically: ``2*sqrt(2*ln2)*sigma`` for a symmetric
    Gaussian and ``sqrt(2*ln2)*(sigma_left + sigma_right)`` for a split
    Gaussian.  These are properties of each isolated peak; if peaks
    overlap heavily, the measured width of the summed signal can differ.

    Args:
        peaks: Signal peak features in the design.

    Returns:
        One JSON-safe dictionary per peak with its parameters and the
        analytical FWHM in x units.
    """
    half_width_factor = GAUSSIAN_FWHM_FACTOR / 2.0  # sqrt(2*ln2)
    entries: list[dict[str, Any]] = []
    for index, peak in enumerate(peaks):
        entry: dict[str, Any] = {
            "index": index,
            "type": peak.type_tag,
            "display_name": peak.display_name,
        }
        if isinstance(peak, GaussianPeakFeature):
            entry.update(
                amplitude=peak.amplitude,
                center=peak.center,
                sigma=peak.sigma,
                fwhm=GAUSSIAN_FWHM_FACTOR * peak.sigma,
            )
        elif isinstance(peak, SkewedPeakFeature):
            entry.update(
                amplitude=peak.amplitude,
                center=peak.center,
                sigma_left=peak.sigma_left,
                sigma_right=peak.sigma_right,
                skew=peak.skew,
                left_half_width=half_width_factor * peak.sigma_left,
                right_half_width=half_width_factor * peak.sigma_right,
                fwhm=half_width_factor * (peak.sigma_left + peak.sigma_right),
            )
        else:
            entry["note"] = "No analytical FWHM for this peak type."
        entries.append(entry)
    return entries


def background_summary(regions: list[BackgroundRegion]) -> list[dict[str, Any]]:
    """Return per-feature attribute entries for the background design.

    Companion to :func:`peak_summary`: one JSON-safe dictionary per
    background feature, tagged with its piecewise region so the exported
    summary fully describes how the known true background was built.

    Args:
        regions: Piecewise background regions from the current design.

    Returns:
        One dictionary per feature, ordered by region then insertion.
    """
    entries: list[dict[str, Any]] = []
    for region_index, region in enumerate(regions):
        for feature_index, feature in enumerate(region.features):
            entry: dict[str, Any] = {
                "region_index": region_index,
                "region_start": region.start,
                "region_end": region.end,
                "index": feature_index,
                "type": feature.type_tag,
                "display_name": feature.display_name,
            }
            if isinstance(feature, PolynomialFeature):
                entry["coefficients"] = list(feature.coefficients)
                entry["shift"] = feature.shift
            elif isinstance(feature, CustomExpressionFeature):
                entry["expression"] = feature.expression
                entry["parameters"] = dict(feature.parameters)
                entry["shift"] = feature.shift
            else:
                for spec in feature.param_specs():
                    entry[spec.key] = getattr(feature, spec.key)
            if isinstance(feature, SinusoidFeature) and feature.wavelength > 0:
                entry["periods_in_region"] = feature.periods_over(region.end - region.start)
            entries.append(entry)
    return entries


def feature_to_dict(feature: Feature) -> dict[str, Any]:
    """Serialise one feature to a JSON-safe dictionary."""
    return {"type": feature.type_tag, "params": asdict(feature)}


def feature_from_dict(payload: dict[str, Any]) -> Feature:
    """Rebuild a feature from :func:`feature_to_dict` output."""
    feature_type = _FEATURE_TYPES.get(str(payload.get("type")))
    if feature_type is None:
        raise ValueError(f"Unknown feature type in recipe: {payload.get('type')!r}")
    params = payload.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("Recipe feature params must be an object.")
    return feature_type(**params)


@dataclass
class CurveRecipe:
    """Complete serialisable state of a Background Lab design.

    Attributes:
        x_min: Start of the x-axis range.
        x_max: End of the x-axis range.
        n_points: Number of sample points on the x grid.
        sample_spacing: Optional exact x step between samples.  When set,
            it overrides ``n_points`` so the curve emulates an instrument
            with a finite sampling speed.  One value covers both curves
            because background and signal share the same x grid.
        piecewise: Whether the background uses multiple regions.
        regions: Piecewise background regions (always at least one).
        target_max: User-chosen background maximum, or None for raw shape.
        noise: Background noise configuration.
        peaks: Signal peak features.
    """

    x_min: float = -0.5
    x_max: float = 0.5
    n_points: int = 2000
    sample_spacing: float | None = None
    piecewise: bool = False
    regions: list[BackgroundRegion] = field(default_factory=list)
    target_max: float | None = 1.0
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    peaks: list[Feature] = field(default_factory=list)

    def x_grid(self) -> np.ndarray:
        """Return the x sampling grid for this recipe.

        The grid always starts exactly at ``x_min`` and its last point
        never exceeds ``x_max`` (half-open sampling, like an instrument
        with a finite sampling speed).  With ``sample_spacing`` set,
        points are exactly that far apart and the last point may fall
        short of ``x_max``; otherwise the spacing is ``span / n_points``
        so the requested number of points fits inside the range.
        """
        span = self.x_max - self.x_min
        if self.sample_spacing is not None and self.sample_spacing > 0:
            count = max(2, int(np.floor(span / self.sample_spacing)) + 1)
            return self.x_min + self.sample_spacing * np.arange(count)
        count = max(2, int(self.n_points))
        return self.x_min + (span / count) * np.arange(count)

    def background(self) -> np.ndarray:
        """Evaluate the background curve on the recipe's x grid."""
        return evaluate_background(self.x_grid(), self.regions, self.target_max, self.noise)

    def signal(self) -> np.ndarray:
        """Evaluate the signal curve on the recipe's x grid."""
        return evaluate_signal(self.x_grid(), self.peaks)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the whole design to a JSON-safe dictionary."""
        return {
            "version": 1,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "n_points": self.n_points,
            "sample_spacing": self.sample_spacing,
            "piecewise": self.piecewise,
            "target_max": self.target_max,
            "noise": asdict(self.noise),
            "regions": [
                {
                    "start": region.start,
                    "end": region.end,
                    "features": [feature_to_dict(f) for f in region.features],
                }
                for region in self.regions
            ],
            "peaks": [feature_to_dict(f) for f in self.peaks],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CurveRecipe":
        """Rebuild a recipe from :func:`to_dict` output."""
        if not isinstance(payload, dict):
            raise ValueError("Recipe must be a JSON object.")
        noise_payload = payload.get("noise", {})
        noise = NoiseConfig(**noise_payload) if isinstance(noise_payload, dict) else NoiseConfig()
        regions = [
            BackgroundRegion(
                start=float(region.get("start", 0.0)),
                end=float(region.get("end", 0.0)),
                features=[feature_from_dict(f) for f in region.get("features", [])],
            )
            for region in payload.get("regions", [])
        ]
        peaks = [feature_from_dict(f) for f in payload.get("peaks", [])]
        raw_spacing = payload.get("sample_spacing")
        return cls(
            x_min=float(payload.get("x_min", -0.5)),
            x_max=float(payload.get("x_max", 0.5)),
            n_points=int(payload.get("n_points", 2000)),
            sample_spacing=None if raw_spacing is None else float(raw_spacing),
            piecewise=bool(payload.get("piecewise", False)),
            regions=regions,
            target_max=payload.get("target_max", 1.0),
            noise=noise,
            peaks=peaks,
        )

    def save(self, path: Path) -> Path:
        """Write the recipe as JSON and return the path written."""
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CurveRecipe":
        """Load a recipe previously written by :meth:`save`."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

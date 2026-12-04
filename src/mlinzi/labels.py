"""Label taxonomy and the acoustic deterrence stimulus bank.

Two vocabularies live here:

* ``TAXONOMY`` - the multi-label *listening* head: which animal groups Mlinzi
  must recognise in the field (both pests it should react to and non-target
  species it must ignore so that it never fires a false alarm).
* ``DETERRENCE_BANK`` - the *acting* side: which playback stimulus is used for
  a given pest, with the evidence and the expected habituation dynamics. The
  bank is deliberately data, not code, so a deployment can retune it per site
  (species present, livestock, noise-ordinance limits, animal-welfare rules).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence


@dataclass(frozen=True)
class TargetClass:
    name: str
    group: str            # "pest" | "non_target" | "background"
    aliases: Sequence[str] = ()
    #: AudioSet / FSD50K / ESC-50 label strings that map onto this class.
    source_labels: Sequence[str] = ()
    notes: str = ""


TAXONOMY: List[TargetClass] = [
    # --- crop / homestead pests ------------------------------------------- #
    TargetClass(
        name="monkey",
        group="pest",
        aliases=("monkeys", "monkey_sound", "primate_generic"),
        source_labels=("Monkey", "Macaque", "Vervet monkey"),
        notes="Vervet/vervet-like primates raiding maize, mango and banana plots.",
    ),
    TargetClass(
        name="baboon",
        group="pest",
        aliases=("baboon",),
        source_labels=("Baboon",),
        notes="Ground-raiding troops; mostly a southern/eastern Africa problem.",
    ),
    TargetClass(
        name="ape",
        group="pest",
        aliases=("chimpanzee", "gorilla", "chimp"),
        source_labels=("Chimpanzee, ape", "Gorilla", "Chimpanzee"),
        notes="Crop-raiding great apes near forest edges.",
    ),
    TargetClass(
        name="rodent",
        group="pest",
        aliases=("rat", "mouse", "squirrel"),
        source_labels=("Rodents, rats, mice", "Mouse", "Rat", "Squirrel"),
        notes="Stored-grain and seedling damage; also a disease vector.",
    ),
    TargetClass(
        name="bird_flock",
        group="pest",
        aliases=("birds", "chirping_birds", "quelea", "crow", "parrot"),
        source_labels=("Chirping birds", "Bird", "Crow", "Parrot", "Bird vocalization, bird call, bird song"),
        notes="Quelea/parrot flocks stripping cereal heads.",
    ),
    TargetClass(
        name="wild_pig",
        group="pest",
        aliases=("boar", "pig", "hog"),
        source_labels=("Wild boar", "Pig", "Boar"),
        notes="Roots up tubers and maize; also damages fences.",
    ),
    TargetClass(
        name="elephant",
        group="pest",
        aliases=("elephants",),
        source_labels=("Elephant",),
        notes="Crop-raiding bulls; a conservation as well as a crop problem.",
    ),
    TargetClass(
        name="insect_swarm",
        group="pest",
        aliases=("insects", "crickets", "buzz"),
        source_labels=("Insect", "Insects", "Crickets", "Buzz"),
        notes="Stored-product and field insects; acoustic proxy for density.",
    ),
    # --- non-targets that must not trigger playback ------------------------ #
    TargetClass(
        name="livestock",
        group="non_target",
        aliases=("cow", "sheep", "hen", "goat", "chicken", "rooster"),
        source_labels=("Cow", "Sheep", "Hen", "Rooster", "Goat", "Cattle, bovinae"),
        notes="Triggering playback near livestock wastes power and stresses animals.",
    ),
    TargetClass(
        name="dog",
        group="non_target",
        aliases=("bark", "dog_bark"),
        source_labels=("Dog", "Barking", "Domestic animals, pets"),
        notes="Guard dogs are a frequent source of false triggers.",
    ),
    TargetClass(
        name="human",
        group="non_target",
        aliases=("speech", "talking", "footsteps"),
        source_labels=("Speech", "Conversation", "Footsteps", "Laughter", "Human voice"),
        notes="People near the plot; ACM and welfare rules forbid playback.",
    ),
    TargetClass(
        name="frog",
        group="background",
        aliases=("frogs", "croak"),
        source_labels=("Frog", "Croak"),
        notes="Dominant night-time background in humid plots.",
    ),
    TargetClass(
        name="weather",
        group="background",
        aliases=("rain", "wind", "thunderstorm"),
        source_labels=("Rain", "Wind", "Thunderstorm", "Rain on surface", "Wind noise (microphone)"),
        notes="Absorbs the pest band and degrades the detector - the SNR gate.",
    ),
    TargetClass(
        name="engine",
        group="background",
        aliases=("vehicle", "motorcycle", "car", "engine_idling"),
        source_labels=("Vehicle", "Car", "Motorcycle", "Engine", "Engine idling"),
        notes="Motorbikes produce dog-like transients that cause false triggers.",
    ),
]

CLASS_NAMES: List[str] = [c.name for c in TAXONOMY]
CLASS_INDEX: Dict[str, int] = {n: i for i, n in enumerate(CLASS_NAMES)}
NUM_CLASSES: int = len(CLASS_NAMES)
PEST_INDICES: List[int] = [i for i, c in enumerate(TAXONOMY) if c.group == "pest"]
NON_TARGET_INDICES: List[int] = [i for i, c in enumerate(TAXONOMY) if c.group == "non_target"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


_ALIAS_LOOKUP: Dict[str, int] = {}
for _c in TAXONOMY:
    for _a in (_c.name, *_c.aliases, *_c.source_labels):
        _ALIAS_LOOKUP[_norm(_a)] = CLASS_INDEX[_c.name]


def canonical_index(label: str) -> int | None:
    """Map an arbitrary dataset label onto a Mlinzi class index (or None)."""
    return _ALIAS_LOOKUP.get(_norm(label))


def label_vector(labels: Iterable[str]) -> List[float]:
    """Multi-hot target vector for a list of raw dataset labels."""
    vec = [0.0] * NUM_CLASSES
    for lab in labels:
        idx = canonical_index(lab)
        if idx is not None:
            vec[idx] = 1.0
    return vec


def group_of(index: int) -> str:
    return TAXONOMY[index].group


# --------------------------------------------------------------------------- #
# Deterrence stimulus bank
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Stimulus:
    """One playable deterrent.

    ``base_effectiveness`` is the per-presentation probability that a *naive*
    animal flees; ``habituation`` is the per-repeat multiplicative decay of that
    probability when the same stimulus is reused. Both are priors for the
    simulator in :mod:`mlinzi.sim`; a field deployment refits them online from
    the closed-loop verification signal.
    """

    name: str
    family: str            # "predator_call" | "alarm_call" | "aversive" | "guard_dog"
    base_effectiveness: float = 0.7
    habituation: float = 0.82
    duration_s: float = 3.0
    tier: int = 1
    evidence: str = ""
    welfare_notes: str = ""


DETERRENCE_BANK: Dict[str, List[Stimulus]] = {
    "monkey": [
        Stimulus("leopard_growl", "predator_call", 0.78, 0.80, 4.0, 2,
                 "Leopard is the principal predator of vervet monkeys; predator calls "
                 "elicit reliable escape responses in primatology playback studies."),
        Stimulus("crowned_eagle_cry", "predator_call", 0.72, 0.78, 3.0, 2,
                 "Crowned eagle alarm call moves vervet troops into cover (Seyfarth et al. 1980)."),
        Stimulus("vervet_leopard_alarm", "alarm_call", 0.66, 0.85, 2.0, 1,
                 "Conspecific alarm call; cheap, short, low-disturbance first tier."),
        Stimulus("snake_hiss", "predator_call", 0.55, 0.88, 2.5, 1,
                 "Snake rustle/hiss alarms vervets upward but habituates fastest."),
    ],
    "baboon": [
        Stimulus("lion_roar", "predator_call", 0.74, 0.82, 4.0, 2,
                 "Lion is the main baboon predator; roar playbacks suppress troop movement."),
        Stimulus("leopard_growl", "predator_call", 0.70, 0.80, 4.0, 2, ""),
        Stimulus("baboon_alarm_bark", "alarm_call", 0.60, 0.86, 2.0, 1, ""),
    ],
    "ape": [
        Stimulus("leopard_growl", "predator_call", 0.68, 0.82, 4.0, 2, ""),
        Stimulus("chimpanzee_alarm", "alarm_call", 0.58, 0.86, 2.5, 1, ""),
    ],
    "rodent": [
        Stimulus("hawk_screech", "predator_call", 0.66, 0.76, 2.5, 1,
                 "Raptor screech is a generic aerial-threat cue for granivores."),
        Stimulus("owl_hoot", "predator_call", 0.60, 0.74, 3.0, 1, ""),
        Stimulus("guard_dog_bark", "guard_dog", 0.55, 0.70, 3.0, 2,
                 "Efficacy in stores is driven by startle, not by species recognition."),
    ],
    "bird_flock": [
        Stimulus("hawk_screech", "predator_call", 0.80, 0.75, 2.5, 1,
                 "Raptor models and raptor calls are standard bird-scaring practice."),
        Stimulus("distress_call_conspecific", "alarm_call", 0.75, 0.80, 2.0, 1,
                 "Conspecific distress call is the strongest avian alarm signal."),
        Stimulus("eagle_cry", "predator_call", 0.70, 0.76, 3.0, 1, ""),
    ],
    "wild_pig": [
        Stimulus("guard_dog_bark", "guard_dog", 0.62, 0.72, 3.0, 2,
                 "Barking dogs are the most widely used low-cost boar deterrent."),
        Stimulus("human_shout", "aversive", 0.58, 0.60, 2.0, 1,
                 "Human vocalisation works but habituates very quickly."),
        Stimulus("wolf_howl", "predator_call", 0.55, 0.78, 4.0, 2, ""),
    ],
    "elephant": [
        Stimulus("bee_swarm", "aversive", 0.82, 0.88, 4.0, 1,
                 "African elephants avoid African honeybee swarms; apiary fences are an "
                 "established mitigation (King, Douglas-Hamilton & Vollrath 2007)."),
        Stimulus("lion_roar", "predator_call", 0.70, 0.84, 4.0, 2,
                 "Lion playbacks reduce elephant crop raiding (Vollrath & Douglas-Hamilton 2002)."),
        Stimulus("elephant_alarm_rumble", "alarm_call", 0.62, 0.86, 3.0, 1, ""),
    ],
    "insect_swarm": [
        Stimulus("bat_echolocation_sweep", "aversive", 0.45, 0.70, 2.0, 1,
                 "Acoustic moth/bat cues; field efficacy is unproven - treated as a "
                 "research tier and never auto-enabled."),
    ],
}

#: Fallback ladder when the pest class has no dedicated bank entry.
DEFAULT_LADDER: List[str] = ["guard_dog_bark", "hawk_screech", "human_shout"]

#: Global safety caps - the policy may never exceed these.
SAFETY_LIMITS = {
    "max_plays_per_hour": 12,
    "max_plays_per_night": 60,
    "quiet_hours": (23.0, 6.0),      # local time; configurable per deployment
    "min_confirmation_frames": 2,
    "min_snr_db": 3.0,
}


def ladder_for(pest: str) -> List[Stimulus]:
    """Ordered (tier, then effectiveness) stimulus ladder for a pest class."""
    bank = DETERRENCE_BANK.get(pest)
    if not bank:
        bank = [
            Stimulus(name, "guard_dog", 0.55, 0.72, 3.0, 1, "")
            for name in DEFAULT_LADDER
        ]
    return sorted(bank, key=lambda s: (s.tier, -s.base_effectiveness))


def stimulus_by_name(name: str) -> Stimulus | None:
    for bank in DETERRENCE_BANK.values():
        for s in bank:
            if s.name == name:
                return s
    return None

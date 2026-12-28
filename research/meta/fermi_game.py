# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Agent that hides, broadcasts or strikes by the dark forest theory

"""An agent that decides how to answer a signal from afar, after the dark forest theory."""

from dataclasses import dataclass


@dataclass
class DarkForestAgent:
    """Decide between hiding, broadcasting and striking by two thresholds.

    Parameters
    ----------
    hostility_factor : float
        Estimated probability that others are hostile.
    detection_threshold : float
        Strength of a signal above which the agent takes itself for detected.
    """

    hostility_factor: float = 0.9  # Probability that other civs are hostile
    detection_threshold: float = 0.5

    def decide(self, alien_signal_strength: float) -> str:
        """Choose an answer to a signal.

        Parameters
        ----------
        alien_signal_strength : float
            Strength of the signal, from 0 to 1.

        Returns
        -------
        str
            "HIDE" up to the threshold. Above it "STRIKE" when others are hostile with a probability
            of more than one half, else "BROADCAST".
        """
        # If signal is strong, we are detected.
        if alien_signal_strength > self.detection_threshold:
            # High risk.
            if self.hostility_factor > 0.5:
                return "STRIKE"  # Pre-emptive strike (Game Theory optimal in Dark Forest)
            else:
                return "BROADCAST"  # Hope for peace

        # If signal is weak, we stay hidden to avoid detection
        return "HIDE"

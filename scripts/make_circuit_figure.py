"""Draw how the spiking decision circuit behaves in four situations (writes a PNG)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neurosafe.models import Command
from neurosafe.spiking_brain import COMMANDS, BrainConfig, SpikingDecisionCircuit

IDX = {command: index for index, command in enumerate(COMMANDS)}


def vote(command: Command, strength: float) -> np.ndarray:
    vector = np.full(len(COMMANDS), (1 - strength) / (len(COMMANDS) - 1))
    vector[IDX[command]] = strength
    return vector


SCENES = (
    ("EEG alone, clear (0.8 for LEFT)", [vote(Command.LEFT, 0.8)]),
    ("EEG alone, weak (0.35 for LEFT)", [vote(Command.LEFT, 0.35)]),
    ("EEG + voice, both weak (0.35 each)", [vote(Command.LEFT, 0.35), vote(Command.LEFT, 0.35)]),
    ("EEG says LEFT, voice says RIGHT", [vote(Command.LEFT, 0.7), vote(Command.RIGHT, 0.7)]),
)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="docs/figures/circuit_behaviour.png")
    out = Path(parser.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = BrainConfig()
    colours = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#7f7f7f"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1.4]})
    for column, (title, channels) in enumerate(SCENES):
        block = np.tile(np.array(channels)[None, None], (1, 3, 1, 1))
        result = SpikingDecisionCircuit(config, seed=4).run(block, np.ones(len(channels)), trace=True)
        steps, width = result.raster.shape
        per_pool = width // len(COMMANDS)
        time = np.arange(steps) * config.dt_s
        ax = axes[0, column]
        for neuron in range(width):
            spikes = time[result.raster[:, neuron]]
            ax.vlines(spikes, neuron, neuron + 0.9, color=colours[neuron // per_pool], lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, width)
        ax.set_yticks([(k + 0.5) * per_pool for k in range(len(COMMANDS))])
        ax.set_yticklabels([c.value for c in COMMANDS] if column == 0 else [], fontsize=8)
        rates = axes[1, column]
        for k, command in enumerate(COMMANDS):
            rates.plot(time, result.rate_trace[:, k], color=colours[k], lw=1.2)
        rates.axhline(config.decision_rate_hz, color="k", ls="--", lw=0.8)
        if result.decision[0] >= 0:
            rates.axvline(result.time_s[0], color="k", lw=0.8)
            rates.text(result.time_s[0], rates.get_ylim()[1] * 0.9, " decided", fontsize=8)
        rates.set_xlabel("seconds")
        if column == 0:
            rates.set_ylabel("pool rate (Hz)")
    fig.suptitle("Spiking decision circuit: each dot is a spike of one LIF neuron; "
                 "dashed line = decision threshold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()

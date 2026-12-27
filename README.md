# Rail from population

A deterministic planner for the [railway design challenge](https://github.com/LordSecretive/beat-the-slime-mould). It takes populated cells and population peaks as its only inputs. No maps or city-specific networks are stored.

## Run

Use the packages in the challenge kit with Python 3.12. To design a network for a single stripped input, run `python entry.py city.json network.json`. To evaluate the practice cities, put `entry.py` alongside the kit's unmodified `score.py` and run `python score.py`.

## Design

Start with a tour through all peaks. Add shortcuts that improve many trips for little extra track. Exchange links to shorten the network while limiting the length of bridges and the average detour across both central and outlying peaks. Shape the lines to reach clusters of nearby residents, then add short branches where a change in alignment cannot serve enough people.

The same design rules apply everywhere. The true station locations and the set of peaks served by real trains are unknown at planning time. A dense existing railway, an unusual suburban pattern, or a large body of water can make a population-only estimate misleading. This is a geometric exercise and does not estimate construction feasibility or service frequency.

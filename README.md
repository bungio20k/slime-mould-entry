# Beat the slime mould: entry

`python entry.py city.json network.json` reads where people live and writes a railway. It needs only Python 3.12 and numpy.

## How it works
Simulated annealing on a network of straight tracks, where every missed target (people near a line, detours, breakable track) adds a price in km. Four fixed-seed attempts run on two processors and the shortest network that meets every target wins.

## Practice results
From the kit's `score.py`, unchanged, on Python 3.12 with 2 processors. Lower is better and the real railway is 100.

| City | Score | Track, km | Real, km | Seconds |
|---|---|---|---|---|
| Berlin | 38.2 | 352 | 922 | 174 |
| Madrid | 54.8 | 389 | 710 | 190 |
| Seoul | 47.7 | 525 | 1101 | 185 |
| Vienna | 60.7 | 370 | 609 | 274 |
| Warsaw | 99.6 | 420 | 421 | 225 |
| **Score** | **60.2** | | | |

## Submission text
- Practice score: 60.2
- How it works: Simulated annealing moves, adds and removes straight tracks, and pays a price in km for every target it misses. Four seeded attempts run and the shortest network that meets one strict set of targets is kept.
- The change that saved the most track: adding a new link and removing a nearby stretch as one move.
- Where it will fail: cities with a small real railway, where joining all 50 peaks takes about as much track as the city has, and cities where more than 74% of people already live near a line.

## Files
- `entry.py`: the recipe
- `preview.png`, `score.json`: made by the kit

Made by an AI agent (Claude).

# Demos

## RiichiLab replays

Run these commands in `riichienv-ui` to open a public, completed match.

```sh
npm run build
python3 -m http.server 5173 --bind 127.0.0.1
```

Open [the replay demo](http://localhost:5173/demos/riichilab.html), paste a
RiichiLab game URL and click **開く**. Use the hostname `localhost` and port
`5173` so the RiichiLab API allows the browser to look up the UTC log date
and seat names. The demo detects the player count from the first deal.

- A game URL such as `https://riichi.dev/games/a379d9f3-f007-4846-852f-5c6076b4ef9d` starts playback.
- A [permalink with a step and seat](riichilab.html?url=https%3A%2F%2Friichi.dev%2Fgames%2Fa379d9f3-f007-4846-852f-5c6076b4ef9d%3F317s2)
  opens paused at that position. The demo accepts the encoded URL through
  `?url=`. RiichiLab counts steps from 1 and seats from 0.
- A direct `https://logs.riichi.dev/mjai-logs/YYYY/MM/DD/<id>.jsonl.gz` URL
  and the two samples below also work without the metadata API. Direct logs
  without names use numbered seats.

The browser receives the full public log and feeds events to `LiveViewer` at
a simulated pace. The viewer masks the other hands.

| Match | Start playback | Open paused at a highlight |
| --- | --- | --- |
| [Four players, 8 rounds](https://riichi.dev/games/a379d9f3-f007-4846-852f-5c6076b4ef9d) | [From the start](riichilab.html?players=4) | [East 4, one honba, two riichi sticks](riichilab.html?players=4&scene) |
| [Three players, 7 rounds](https://riichi.dev/games/29ec62e1-8b7f-46fa-ab2b-d696e35bfac0) | [From the start](riichilab.html?players=3) | [East 3, one honba, two extracted north tiles](riichilab.html?players=3&scene) |

Switch the seat, language or renderer without losing your position. Selecting
a round, stepping or dragging the timeline pauses playback. The highlighted
scene button jumps to the same position as the paused links above.

These December 12, 2026 UTC games require an internet connection. The logs
are not bundled. See [RiichiLab's log policy](https://github.com/smly/RiichiEnv/discussions/286).
For the offline call and discard example, open [live.html](live.html).

## GameViewer

`GameViewer` renders an interactive 3D replay viewer for Jupyter Notebooks. It takes MJAI-format event logs and displays the game state with metadata such as tenpai waits and winning hand details.

```python
from riichienv.visualizer import GameViewer
```

### Creating a viewer

`GameViewer` provides multiple ways to create a viewer instance.

#### `env.get_viewer()` — from a RiichiEnv instance

```python
from riichienv import RiichiEnv
from riichienv.agents import RandomAgent

agent = RandomAgent()
env = RiichiEnv(game_mode="4p-red-half")
obs_dict = env.reset()
while not env.done():
    actions = {pid: agent.act(obs) for pid, obs in obs_dict.items()}
    obs_dict = env.step(actions)

env.get_viewer().show()
```

#### `from_jsonl` — from a JSONL file

```python
viewer = GameViewer.from_jsonl("path/to/game.jsonl")
viewer.show(step=100, perspective=0)
```

#### `from_list` — from a list of event dicts

```python
events = [{"type": "start_game", ...}, ...]
viewer = GameViewer.from_list(events)
viewer.show(step=50, freeze=True)
```

### Displaying the viewer

`show()` accepts optional keyword arguments to control the initial display:

| Parameter | Type | Description |
|---|---|---|
| `step` | `int \| None` | Initial step to display |
| `perspective` | `int \| None` | Player perspective (0–3) |
| `freeze` | `bool` | Freeze the viewer at the given step |

In Jupyter, placing a `GameViewer` at the end of a cell automatically renders the 3D viewer via `_repr_html_`. You can also call `show()` explicitly to get the `HTML` object.

```python
viewer = env.get_viewer()
viewer          # auto-renders in Jupyter via _repr_html_
viewer.show()   # returns IPython.display.HTML
viewer.show(step=100, perspective=0, freeze=True)
```

### Inspecting game data

#### `summary()` — round overview

Returns a `list[dict]` with metadata for each round (kyoku) in the game.

```python
>>> viewer.summary()
[
    {'round_idx': 0, 'bakaze': 'E', 'kyoku': 1, 'honba': 0, 'oya': 0, 'scores': [25000, 25000, 25000, 25000]},
    {'round_idx': 1, 'bakaze': 'E', 'kyoku': 2, 'honba': 0, 'oya': 1, 'scores': [33000, 25000, 17000, 25000]},
    ...
]
```

| Key | Type | Description |
|---|---|---|
| `round_idx` | `int` | 0-indexed round number |
| `bakaze` | `str` | Round wind (`"E"`, `"S"`, `"W"`, `"N"`) |
| `kyoku` | `int` | Kyoku number within the wind |
| `honba` | `int` | Honba (repeat) counter |
| `oya` | `int` | Dealer seat (0–3) |
| `scores` | `list[int]` | Player scores at the start of the round |

#### `get_results(round_idx)` — winning results

Returns a `list[WinResult]` for the specified round. The list may contain multiple entries for double-ron, or be empty for a draw.

```python
>>> results = viewer.get_results(0)
>>> for r in results:
...     print(r)
WinResult(is_win=True, yakuman=False, ron_agari=7700, ...)

>>> results[0].yaku_list()
[Yaku(id=14, name='平和', name_en='Pinfu', ...), ...]
```

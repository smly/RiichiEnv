# RiichiEnv UI

A standalone, web-based UI for RiichiEnv featuring 2D/3D replay viewers and a live game viewer.

## Structure

- `src/`: TypeScript source code.
  - `src/index.ts`: Entry point. Exports `Viewer`, `Viewer3D`, `LiveViewer`, `RiichiViewer`.
  - `src/riichi_viewer.ts`: High-level API (`RiichiViewer.mount()`) with event system.
  - `src/base_viewer.ts`: Abstract base class shared by `Viewer` (2D) and `Viewer3D`.
  - `src/viewer.ts`: 2D replay viewer.
  - `src/viewer_3d.ts`: 3D replay viewer.
  - `src/live_viewer.ts`: Live game viewer (incremental event processing).
  - `src/live_controller.ts`: Keyboard/UI controller for live mode.
  - `src/game_state.ts`: Game state management with WASM-accelerated wait calculation.
  - `src/config.ts`: Layout configuration for 3P/4P games.
  - `src/renderers/`: Renderer implementations.
    - `renderer_2d.ts`: 2D renderer.
    - `renderer_3d.ts`: 3D renderer (CSS 3D transforms).
    - `tile_renderer.ts`, `hand_renderer.ts`, `river_renderer.ts`, `center_renderer.ts`, `info_renderer.ts`, `result_renderer.ts`: Sub-renderers.
  - `src/wasm/`: WASM integration layer (`loader.ts`, `bridge.ts`).
  - `src/styles.ts`, `src/styles_3d.ts`: CSS styles for 2D/3D modes.
- `assets/tile-art/tiles.png`, `tiles-unlabeled.png`, `tiles.json`: Tile atlases with/without corner labels and their shared tile positions.
- `scripts/`: Build scripts (`gen_tiles.js`, `gen_sprite.js`, `build-wasm.sh`, `compress.js`).
- `dist/viewer.js`: Bundled IIFE format (registers globals on `window`).
- `dist/viewer.esm.js`: Bundled ESM format with TypeScript declarations in `dist/types/`.
- `dist/viewer.js.gz`: Gzip-compressed version for the Python package.

## Prerequisites

- Node.js (v20+) and `npm`
- Rust toolchain (for WASM builds)
- `wasm-pack` ([https://rustwasm.github.io/wasm-pack/](https://rustwasm.github.io/wasm-pack/))
- `rustup target add wasm32-unknown-unknown`

## Build Instructions

1.  Navigate to this directory:
    ```bash
    cd riichienv-ui
    ```
2.  Install dependencies:
    ```bash
    npm install
    ```
3.  Build the viewer (full build including WASM):
    ```bash
    npm run build
    ```
    This will:
    - Build `riichienv-wasm` via `wasm-pack` (`npm run build:wasm`).
    - Generate `src/tiles.ts` from the committed PNG atlas and tile positions (`npm run build:tiles`).
    - Bundle and minify into `dist/viewer.js` (IIFE) and `dist/viewer.esm.js` (ESM) using `esbuild` with WASM binary inlined.
    - Compress the bundle into `dist/viewer.js.gz`.
    - Copy `dist/viewer.js.gz` to `../src/riichienv/visualizer/assets/viewer.js.gz`.

To skip the WASM rebuild (e.g., when only changing TypeScript code):
```bash
npm run build:no-wasm
```

## Usage

In the 3D replay viewer's settings, **Tile labels** switches corner numbers and
honor abbreviations on or off immediately. Labels are hidden by default. The
selection is kept for that viewer while navigating or loading another replay;
other viewers on the same page keep their own settings. Red-five identification
dots remain visible in both versions.

### RiichiViewer (recommended API)

```typescript
import { RiichiViewer } from 'riichienv-ui';

const viewer = RiichiViewer.mount('container-id', {
    log: events,           // MjaiEvent[]
    renderer: '3d',        // '2d' or '3d' (default: '3d')
    perspective: 0,        // player viewpoint (0-3)
    freeze: false,         // disable controls
    initialPosition: { kyoku: 0 },
});

viewer.on('positionChange', ({ kyokuIndex, step }) => { ... });
viewer.on('kyokuChange', ({ kyokuIndex, round, honba }) => { ... });
viewer.on('viewpointChange', ({ viewpoint }) => { ... });
viewer.destroy();
```

### Direct constructors (via script tag)

When loaded via `<script src="dist/viewer.js">`, the following globals are available:

- `window.RiichiViewer` - High-level API
- `window.RiichiEnvViewer` - 2D viewer (`Viewer`)
- `window.RiichiEnv3DViewer` - 3D viewer (`Viewer3D`)
- `window.RiichiEnvLiveViewer` - Live viewer (`LiveViewer`)

```javascript
// 3D viewer
new RiichiEnv3DViewer('container-id', events);

// 2D viewer
new RiichiEnvViewer('container-id', events);
```

### LiveViewer

Use one `LiveViewer` per board. The host owns the connection, event order, legal
actions and AI. The viewer applies confirmed MJAI events, renders the current
position and reports the selected action index. After building, open the
[short interactive example](demos/live.html) or watch a full RiichiLab match
with [four players](demos/riichilab.html?players=4) or
[three players](demos/riichilab.html?players=3). See the
[demo controls and game sources](demos/README.md#riichilab-replays).

#### Watch a single seat

```ts
import { LiveViewer, type MjaiEvent } from 'riichienv-ui';

const viewer = new LiveViewer('table', {
    playerSeat: 2,        // fixed, zero-based absolute seat
    playerCount: 4,       // use 3 for sanma
    renderer: '3d',       // '2d' by default
    language: 'ja',
    display: { showWaits: false, showTileLabels: true },
});

function reconnect(history: MjaiEvent[]) {
    viewer.reset(history);
}
function receive(events: MjaiEvent[]) {
    viewer.pushEvents(events);
}
```

- Supply plain MJAI objects in order. Start with optional `start_game` (names)
  and a `start_kyoku` including scores, dealer, dora marker and seat-indexed
  `tehais`. Include every draw, using `?` or `back` for unknown tiles. Public
  discards, calls, kans and kita still consume hidden tiles. A `ryukyoku`
  may reveal hands via nonempty entries of `tehais`.
- Use `pushEvent(event)` or `pushEvents(events)` for **new** events. A new
  `start_game` starts a fresh game. For a full prefix (including a cumulative
  observation), call `reset(history)` to replace the previous feed. `reset()`
  clears the board. `getState()` returns a detached snapshot immediately.
  The next animation frame renders the latest state. Pace events in the host
  to show intermediate animations.
- `playerSeat` locks buttons, arrow keys and `setViewpoint`. It masks opponent
  deals, draws and discard waits before storage. **Send only authorized data
  from the server.** Other fields such as result reveals and custom metadata
  can still contain private information. Mount a new viewer for a different
  seat's feed.
- For a rotatable board, omit `playerSeat` and use `perspective` for the initial
  seat. Use `getViewpoint()`, `setViewpoint(seat)` and the `onViewpointChange`
  option to synchronize the host. `keyboard: false` reserves arrow keys for the
  app. The debug sidebar defaults to off for fixed seats and on otherwise.

#### Accept human input

Call `setDecision` after pushing the events for a decision. Without a decision
the board is read-only. The following helper uses the same viewer and lets the
host label each choice, including different ways to call the same discard.

```ts
function promptPlayer(actions: MjaiEvent[], labels: string[], send: (index: number) => void) {
    viewer.overlay.replaceChildren();
    const choose = viewer.setDecision({
        actions,
        onChoose(index) {
            viewer.overlay.replaceChildren();
            send(index);
        },
    });

    actions.forEach((action, index) => {
        if (action.type === 'dahai') return; // handled by the closed hand
        const button = document.createElement('button');
        button.textContent = labels[index];
        button.style.pointerEvents = 'auto';
        button.onclick = () => choose(index);
        viewer.overlay.appendChild(button);
    });
}
```

- Pass legal MJAI actions in server order. For wrappers such as
  `{ kind, mjai }`, use `actions.map(a => a.mjai)`. The original zero-based
  index identifies the choice, including `none`, `reach`, calls and `hora`.
  Supply `tsumogiri` on `dahai` to distinguish a drawn copy from a held copy.
  An omitted flag matches either. The first matching action wins, with an
  explicit match preferred. Red fives retain their MJAI spelling.
- Clicking a legal tile or pressing Enter or Space on it uses the same one-shot
  choice as `choose(index)`. Selection leaves the board unchanged until the
  host pushes confirmed events. Replacing or cancelling the decision
  (`setDecision(null)`), receiving an event, changing viewpoint, resetting or
  destroying invalidates old callbacks. Stale or invalid calls return `false`.
  Remove host controls on cancellation and reissue the decision if needed.
- `viewer.overlay` stays mounted across draws and resets and scales with the
  table. The host owns its contents. Set `display.showResults` to `false` for
  custom result dialogs. Use the exported `TileRenderer.getTileElement(pai)`
  for tile artwork inside your buttons after mounting the viewer.
- For hints, pass `decorateTile(element, { seat, index, pai, drawn, actionIndex })`
  in the constructor. It runs for each closed tile of the bottom hand on
  every render. `index` is display order, and `actionIndex` is undefined
  when the tile cannot be discarded. Call `viewer.update()` when hints change.
- The constructor accepts an element or ID. `availableWidth` and
  `availableHeight` are callbacks returning pixels, defaulting to container
  width and window height. `maxScale` defaults to 1. Use `fit()` when external
  layout constraints change and `destroy()` when unmounting.

## Validation

After building, run `npm test`, `npm run lint`, and `npm run typecheck`.

## Release Procedure

1.  Follow the **Build Instructions** above (`npm run build`).
2.  The build pipeline automatically copies `dist/viewer.js.gz` to the Python package assets directory (`src/riichienv/visualizer/assets/viewer.js.gz`).
3.  Commit the updated assets.

Note: `src/tiles.ts`, `src/wasm/pkg/`, and `dist/` are excluded from the repository. The visualizer package transparently handles the Gzipped asset.

### Display language

The replay viewer supports Japanese (`ja`), English (`en`), Simplified Chinese
(`zh-Hans`), and Traditional Chinese (`zh-Hant`), defaulting to Japanese.
Change **設定 → 表示言語** to switch the
current viewer immediately, or use the embedding API:

```js
const viewer = RiichiViewer.mount('viewer', { log, language: 'en' });
viewer.setLanguage('ja');
console.log(viewer.getLanguage()); // 'ja'
```

Language is stored per viewer instance. Switching preserves the replay position,
viewpoint, and settings form inputs. It does not translate player names, tile
artwork, or raw replay/debug data. Opponent-hand and wait-tile visibility settings
apply immediately. Replays can be loaded from an HTTP(S) URL or a local `.jsonl`
or `.jsonl.gz` file; local files are read in the browser.

To add a language, add a complete message catalog matching `Messages` in
`src/i18n/ja.ts`, supply the yaku ID catalog, and register its BCP 47 locale ID and
native display name in `src/i18n/index.ts`. The settings options and exported
`Locale` type derive from that registry. Translation completeness and placeholder
compatibility are tested.

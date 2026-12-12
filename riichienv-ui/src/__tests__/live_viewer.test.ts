// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../wasm/loader', () => ({ initWasm: async () => {}, isWasmReady: () => false }));
// jsdom has no 3D projection or canvas. Keep both actual hand and board renderers.
vi.mock('../renderers/tile_body_sprite', () => ({ paintTileBodies: vi.fn() }));

import { LiveViewer, type LiveViewerOptions, type MjaiEvent } from '../index';

const mine = ['1m', '2m', '3m', '4m', '5m', '5mr', '6m', '7m', '8m', '9m', 'E', 'S', 'N'];
const deal = {
    type: 'start_kyoku',
    oya: 2,
    dora_marker: '1s',
    scores: [25000, 25000, 25000, 25000],
    tehais: [Array(13).fill('9s'), Array(13).fill('back'), mine, Array(13).fill('?')],
};
const history = [{ type: 'start_game', names: ['A', 'B', 'C', 'D'] }, deal, { type: 'tsumo', actor: 2, pai: '5m' }];
const actions = [
    { type: 'dahai', actor: 2, pai: '5m', tsumogiri: true },
    { type: 'none' },
    { type: 'dahai', actor: 2, pai: '5m', tsumogiri: false },
    { type: 'dahai', actor: 0, pai: '1m' },
];
const viewers: LiveViewer[] = [];
const disconnect = vi.fn();

function mount(options: LiveViewerOptions) {
    const root = document.createElement('div');
    document.body.appendChild(root);
    const viewer = new LiveViewer(root, options);
    viewers.push(viewer);
    return viewer;
}

beforeEach(() => {
    vi.stubGlobal(
        'ResizeObserver',
        class {
            observe() {}
            disconnect = disconnect;
        },
    );
    vi.useFakeTimers();
});
afterEach(() => {
    for (const viewer of viewers.splice(0)) viewer.destroy();
    document.body.replaceChildren();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.clearAllMocks();
});

describe.each(['2d', '3d'] as const)('live %s board', (renderer) => {
    it('uses the small pinzu sprite for rivers, melds and indicators while keeping the hand full size', () => {
        const viewer = mount({ renderer, playerSeat: 2 });
        const hand = ['5pr', '5p', '8p', '9p', ...mine.slice(0, 9)];
        viewer.pushEvents([
            { ...deal, dora_marker: '7p', tehais: [[], [], hand, []] },
            { type: 'dahai', actor: 1, pai: '5p' },
            { type: 'pon', actor: 2, target: 1, pai: '5p', consumed: ['5pr', '5p'] },
            { type: 'dahai', actor: 2, pai: '8p' },
        ]);
        viewer.updateImmediate();
        const pinzu = [...viewer.container.querySelectorAll('.tile-pinzu .tile-sprite')];
        expect(pinzu).toHaveLength(6);
        const small = pinzu.filter((tile) => getComputedStyle(tile).backgroundSize === '1000% 100%');
        expect(small).toHaveLength(5);
        expect(small.filter((tile) => tile.closest('.meld-tiles, .opp-melds-inner'))).toHaveLength(3);
        expect(small.some((tile) => tile.closest('.dora-tiles'))).toBe(true);
        expect(small.some((tile) => tile.closest('.river-container, .river-3d'))).toBe(true);
    });

    it('locks the player seat and masks before storing events, including the debug view', () => {
        const viewer = mount({ renderer, playerSeat: 2, sidebar: true, players: [{ name: 'Host' }] });
        viewer.pushEvents(history);
        viewer.updateImmediate();
        const state = viewer.getState();
        expect(state.playerNames).toEqual(['Host', 'B', 'C', 'D']);
        expect(state.players[2].hand).toEqual([...mine, '5m']);
        expect(state.players[0].hand).toEqual(Array(13).fill('?'));
        expect(deal.tehais[0][0]).toBe('9s');
        state.players[2].hand.pop();
        expect(viewer.getState().players[2].hand).toHaveLength(14);
        viewer.setViewpoint(0);
        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
        viewer.container.querySelector<HTMLElement>('.player-info-box, [data-viewpoint="0"]')!.click();
        expect(viewer.getViewpoint()).toBe(2);
        viewer.pushEvent({ type: 'tsumo', actor: 0, pai: '7p' });
        viewer.updateImmediate();
        expect(viewer.debugPanel.textContent).not.toContain('7p');
        expect(viewer.getState().players[0].lastDrawnTile).toBe('?');
        viewer.pushEvent({ type: 'dahai', actor: 0, pai: '2s', meta: { waits: ['7p'] } });
        expect(viewer.getState().players[0].waits).toBeUndefined();
        expect(viewer.getState().players[0].hand).toHaveLength(13);
        expect(viewer.getState().lastEvent?.meta?.waits).toBeUndefined();
    });

    it('binds only legal own tiles, differentiates drawn copies and refreshes hints', () => {
        const onChoose = vi.fn();
        let hint = 'first';
        const viewer = mount({
            renderer,
            playerSeat: 2,
            decorateTile(element, tile) {
                expect(tile.seat).toBe(2);
                element.dataset.hint = hint;
                if (tile.drawn) element.dataset.drawn = tile.pai;
            },
        });
        viewer.pushEvents(history);
        viewer.setDecision({ actions, onChoose });
        vi.advanceTimersToNextFrame();
        const root = viewer.container;
        expect(root.querySelectorAll('[data-hint=first]')).toHaveLength(14);
        expect(root.querySelectorAll('.riichienv-discard')).toHaveLength(2);
        const drawn = root.querySelector<HTMLElement>('[data-drawn="5m"]')!;
        drawn.click();
        drawn.click();
        expect(onChoose).toHaveBeenCalledExactlyOnceWith(0);
        expect(viewer.getState().eventIndex).toBe(2);
        hint = 'second';
        viewer.setDecision({ actions, onChoose });
        viewer.updateImmediate();
        drawn.click();
        expect(onChoose).toHaveBeenCalledTimes(1);
        const held = root.querySelector<HTMLElement>('.riichienv-discard[data-hint=second]:not([data-drawn])')!;
        held.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
        expect(onChoose).toHaveBeenLastCalledWith(2);
        viewer.setDecision({ actions: [actions[0]], onChoose });
        viewer.updateImmediate();
        expect(root.querySelectorAll('.riichienv-discard')).toHaveLength(1);
    });

    it('keeps host overlays and clears old actions and results on reconnect', () => {
        const viewer = mount({ renderer, playerSeat: 2, display: { showResults: false } });
        const button = document.createElement('button');
        viewer.overlay.appendChild(button);
        viewer.pushEvents(history);
        const onChoose = vi.fn();
        const choose = viewer.setDecision({ actions, onChoose });
        expect(choose(-1)).toBe(false);
        expect(choose(3)).toBe(false);
        expect(choose(1)).toBe(true);
        expect(choose(1)).toBe(false);
        const stale = viewer.setDecision({ actions, onChoose });
        const end = { type: 'end_kyoku' };
        viewer.pushEvents([{ type: 'ryukyoku', deltas: [1000, -1000, 0, 0] }, end]);
        viewer.updateImmediate();
        expect(stale(1)).toBe(false);
        expect(viewer.getState().players[0].score).toBe(26000);
        expect(end).toEqual({ type: 'end_kyoku' });
        expect(viewer.container.querySelector('.re-modal-overlay')).toBeNull();
        const previous = viewer.setDecision({ actions, onChoose });
        viewer.reset(history);
        expect(previous(1)).toBe(false);
        expect(viewer.getState().eventIndex).toBe(2);
        expect(viewer.getState().players[0].score).toBe(25000);
        viewer.reset();
        viewer.updateImmediate();
        expect(viewer.getState().playerNames[0]).toBe('Player0');
        expect(viewer.getState().players[2].hand).toHaveLength(0);
        expect(button.isConnected).toBe(true);
        expect(onChoose).toHaveBeenCalledExactlyOnceWith(1);
    });
});

it('keeps free navigation optional and releases listeners and pending renders on destroy', () => {
    const onViewpointChange = vi.fn();
    const viewer = mount({ perspective: 2, playerCount: 3, onViewpointChange });
    const other = mount({ keyboard: false });
    const key = () => window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
    key();
    expect(onViewpointChange).toHaveBeenCalledWith(0);
    expect(other.getViewpoint()).toBe(0);
    const choose = viewer.setDecision({ actions, onChoose: vi.fn() });
    const render = vi.spyOn(viewer.renderer, 'render');
    viewer.destroy();
    viewer.destroy();
    key();
    vi.advanceTimersToNextFrame();
    expect(render).not.toHaveBeenCalled();
    expect(onViewpointChange).toHaveBeenCalledTimes(1);
    expect(disconnect).toHaveBeenCalledTimes(1);
    expect(choose(1)).toBe(false);
    expect(viewer.container.children).toHaveLength(0);
    expect(other.overlay.isConnected).toBe(true);
    expect(() => mount({ playerCount: 3, playerSeat: 3 })).toThrow(RangeError);
});

it('accepts actions without tsumogiri and invalidates selections on cancel or viewpoint change', () => {
    const viewer = mount({ perspective: 2 });
    viewer.pushEvents(history);
    const onChoose = vi.fn();
    const choices: MjaiEvent[] = [{ type: 'dahai', pai: '5m' }];
    const choose = viewer.setDecision({ actions: choices, onChoose });
    viewer.updateImmediate();
    expect(viewer.container.querySelectorAll('.riichienv-discard')).toHaveLength(2);
    viewer.setDecision(null);
    expect(choose(0)).toBe(false);
    const next = viewer.setDecision({ actions, onChoose });
    viewer.setViewpoint(1);
    viewer.setViewpoint(2);
    expect(next(1)).toBe(false);
});

it('keeps 3D tile labels accessible without native tooltips or board selection', () => {
    const viewer = mount({ renderer: '3d', playerSeat: 2 });
    viewer.pushEvents([...history, { type: 'dahai', actor: 2, pai: '5m', tsumogiri: true }]);
    viewer.updateImmediate();
    const scene = viewer.container.querySelector('.scene-3d')!;
    expect(getComputedStyle(scene).userSelect).toBe('none');
    expect(scene.querySelector('.own-tile-3d')?.getAttribute('aria-label')).toBe('1m');
    expect(scene.querySelector('.dora-marker')?.getAttribute('aria-label')).toBe('1s');
    expect(scene.querySelector('.table-tile')?.getAttribute('aria-label')).toBe('5m');
    expect(scene.querySelector(':is(.own-tile-3d, .dora-marker, .table-tile, .opp-tile)[title]')).toBeNull();
    expect(scene.querySelector<HTMLImageElement>('.avatar-img')?.draggable).toBe(false);
});

it.each([3, 4] as const)('keeps English 2D counters on one line for %i players', (playerCount) => {
    const viewer = mount({ renderer: '2d', playerCount, language: 'en' });
    viewer.pushEvent({ ...deal, honba: 0, kyotaku: 2, tehais: deal.tehais.slice(0, playerCount) });
    viewer.updateImmediate();
    const counters = viewer.container.querySelector<HTMLElement>('.table-counters-2d')!;
    expect(counters.textContent).toBe('0 hon / 2 depo');
    expect(counters.style.whiteSpace).toBe('nowrap');
    expect(counters.getAttribute('aria-label')).toBe('0 honba / 2 riichi sticks');
    expect(counters.nextElementSibling?.querySelectorAll('.tile-sprite')).toHaveLength(5);
});

it('shows extracted north tiles by seat after replacement draws and clears them on the next deal', () => {
    const viewer = mount({ renderer: '2d', playerCount: 3, display: { showOpponentHands: false } });
    const start = { ...deal, oya: 0, scores: [35000, 35000, 35000], tehais: [mine, mine, mine] };
    viewer.pushEvent(start);
    for (const actor of [0, 1, 1]) {
        viewer.pushEvents([
            { type: 'tsumo', actor, pai: 'N' },
            { type: 'kita', actor },
        ]);
    }
    viewer.pushEvent({ type: 'tsumo', actor: 1, pai: '5s' });
    viewer.updateImmediate();
    const badges = () => viewer.container.querySelectorAll('.player-info-box .kita-display-2d');
    expect(badges()).toHaveLength(2);
    expect(badges()[0].getAttribute('aria-label')).toBe('抜きドラ ×1');
    expect(badges()[1].textContent).toBe('×2');
    expect(badges()[1].querySelector('.tile-sprite')).not.toBeNull();
    viewer.setViewpoint(1);
    viewer.updateImmediate();
    expect(viewer.container.querySelector('.active-viewpoint .kita-display-2d')?.textContent).toBe('×2');
    viewer.pushEvent(start);
    viewer.updateImmediate();
    expect(badges()).toHaveLength(0);
});

it('reconstructs a sanma feed with missing opponent hands and a revealed winning draw', () => {
    const viewer = mount({ playerCount: 3, playerSeat: 1 });
    viewer.reset([
        { ...deal, oya: 0, scores: [35000, 35000, 35000], tehais: [null, mine, []] },
        { type: 'tsumo', actor: 0, pai: '?' },
        { type: 'kita', actor: 0 },
        { type: 'tsumo', actor: 0, pai: '?' },
        { type: 'hora', actor: 0, target: 0, pai: '5p', deltas: [2000, -1000, -1000] },
    ]);
    const { players, wallRemaining } = viewer.getState();
    expect(players).toHaveLength(3);
    expect(wallRemaining).toBe(53);
    expect(players[0].hand).toEqual([...Array(13).fill('?'), '5p']);
    expect(players[0].score).toBe(37000);
    expect(players[1].hand).toEqual(mine);
    expect(players[2].hand).toEqual(Array(13).fill('?'));
});

import {
    createGameConfig3P,
    createGameConfig4P,
    createLayout3DConfig3P,
    createLayout3DConfig4P,
    createLayoutConfig3P,
    createLayoutConfig4P,
    type GameConfig,
    type LayoutConfig,
    type LayoutConfig3D,
} from './config';
import { COLORS } from './constants';
import { GameState } from './game_state';
import type { Locale } from './i18n/index';
import { ICON_EYE } from './icons';
import { LiveController } from './live_controller';
import { bindDiscard, type ChooseAction, discardIndex, type LiveDecision, type LiveHandTile } from './live_input';
import { DEFAULT_DISPLAY_OPTIONS, type DisplayOptions } from './renderers/board_presentation';
import { Renderer2D } from './renderers/renderer_2d';
import { Renderer3D } from './renderers/renderer_3d';
import type { IRenderer } from './renderers/renderer_interface';
import type { BoardState, MjaiEvent, PlayerConfig } from './types';
import { initWasm } from './wasm/loader';

export interface LiveViewerOptions {
    /** Initial viewpoint for a rotatable board. */
    perspective?: number;
    /** Fixed seat for a single-player feed. Also masks opponents' deals, draws and waits. */
    playerSeat?: number;
    playerCount?: 3 | 4;
    config?: GameConfig;
    layout?: LayoutConfig;
    layout3d?: LayoutConfig3D;
    renderer?: '2d' | '3d';
    language?: Locale;
    players?: PlayerConfig[];
    display?: Partial<DisplayOptions>;
    sidebar?: boolean;
    keyboard?: boolean;
    availableWidth?: () => number;
    availableHeight?: () => number;
    maxScale?: number;
    onViewpointChange?: (seat: number) => void;
    /** Called again on each render. Use update() to refresh host hints between events. */
    decorateTile?: (element: HTMLElement, tile: LiveHandTile) => void;
}

/** Copy before masking or enriching end-of-round metadata. The host owns the source log. */
function liveEvent(source: MjaiEvent, playerCount: number, seat?: number): MjaiEvent {
    const event = structuredClone(source);
    if (seat === undefined) return event;
    if (event.type === 'start_kyoku') {
        const hands = event.tehais;
        event.tehais = Array.from({ length: playerCount }, (_, i) => {
            const hand = hands?.[i];
            if (i === seat && hand?.length) return hand;
            return Array(hand?.length || 13).fill('?');
        });
    }
    if (event.type === 'tsumo' && event.actor !== seat) event.pai = '?';
    if (event.actor !== seat && event.meta) delete event.meta.waits;
    return event;
}

/** Incremental MJAI board. Only the host advances the game, including after a choice. */
export class LiveViewer {
    gameState: GameState;
    renderer: IRenderer;
    container: HTMLElement;
    controller: LiveController;
    debugPanel: HTMLElement;
    /** Stable, scaled layer for host-owned controls. Enable pointer events on interactive children. */
    readonly overlay: HTMLElement;
    readonly fit: () => void;
    private readonly display: DisplayOptions;
    private readonly playerSeat?: number;
    private readonly disposers: (() => void)[] = [];
    private decision?: { actions: readonly MjaiEvent[]; choose: ChooseAction };
    private disposed = false;
    private _rafId = 0;

    constructor(
        container: string | HTMLElement,
        private readonly options: LiveViewerOptions = {},
    ) {
        const gc = options.config ?? (options.playerCount === 3 ? createGameConfig3P() : createGameConfig4P());
        const sanma = gc.playerCount === 3;
        const lc = options.layout ?? (sanma ? createLayoutConfig3P() : createLayoutConfig4P());
        const l3 = options.layout3d ?? (sanma ? createLayout3DConfig3P() : createLayout3DConfig4P());
        const is3d = options.renderer === '3d';
        this.playerSeat = options.playerSeat;
        const viewpoint = this.playerSeat ?? options.perspective ?? 0;
        if (!Number.isInteger(viewpoint) || viewpoint < 0 || viewpoint >= gc.playerCount) {
            throw new RangeError('Viewpoint must be a seat in this game');
        }
        const sidebar = options.sidebar ?? this.playerSeat === undefined;
        const viewW = is3d ? l3.viewAreaWidth : lc.viewAreaSize;
        const viewH = is3d ? l3.viewAreaHeight : lc.viewAreaSize;
        const baseW = sidebar ? (is3d ? viewW + 60 : lc.contentWidth) : viewW;
        const baseH = sidebar && !is3d ? lc.contentHeight : viewH;
        this.display = { ...DEFAULT_DISPLAY_OPTIONS, ...options.display };
        const el = typeof container === 'string' ? document.getElementById(container.replace(/^#/, '')) : container;
        if (!el) throw new Error(`Container ${container} not found`);
        this.container = el;

        // Scrollable/Centering Container
        const scrollContainer = document.createElement('div');
        Object.assign(scrollContainer.style, {
            flex: '1',
            width: '100%',
            height: '100%',
            overflow: 'hidden',
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'flex-start',
            backgroundColor: '#000',
        });
        this.container.replaceChildren(scrollContainer);

        // Scale Wrapper
        const scaleWrapper = document.createElement('div');
        Object.assign(scaleWrapper.style, {
            position: 'relative',
            overflow: 'hidden',
        });
        scrollContainer.appendChild(scaleWrapper);

        // Content Wrapper
        const contentWrapper = document.createElement('div');
        Object.assign(contentWrapper.style, {
            display: 'flex',
            flexDirection: 'row',
            alignItems: 'flex-start',
            position: 'absolute',
            top: '0',
            left: '0',
            width: `${baseW}px`,
            height: `${baseH}px`,
            flexShrink: '0',
            transformOrigin: 'top left',
        });
        scaleWrapper.appendChild(contentWrapper);

        // View Area
        const viewArea = document.createElement('div');
        if (el.id) viewArea.id = `${el.id}-board`;
        Object.assign(viewArea.style, {
            width: `${viewW}px`,
            height: `${viewH}px`,
            position: 'relative',
            backgroundColor: COLORS.boardBackground,
            boxShadow: '0 0 20px rgba(0,0,0,0.5)',
            flexShrink: '0',
        });
        contentWrapper.appendChild(viewArea);

        this.debugPanel = document.createElement('div');
        this.debugPanel.className = 'debug-panel';
        this.overlay = document.createElement('div');
        Object.assign(this.overlay.style, { position: 'absolute', inset: '0', zIndex: '100', pointerEvents: 'none' });
        viewArea.appendChild(this.overlay);

        this.gameState = new GameState([], gc, options.players);
        this.renderer = is3d ? new Renderer3D(viewArea, l3) : new Renderer2D(viewArea, lc);
        this.renderer.viewpoint = viewpoint;
        if (options.language && this.renderer.i18n) this.renderer.i18n.locale = options.language;
        this.renderer.onHandTile = (element, tile) => {
            const decision = this.decision;
            const actionIndex = decision && discardIndex(decision.actions, tile);
            if (decision && actionIndex !== undefined) bindDiscard(element, tile, decision.choose, actionIndex);
            options.decorateTile?.(element, { ...tile, actionIndex });
        };

        this.controller = new LiveController(this);
        if (sidebar) {
            viewArea.appendChild(this.debugPanel);
            const controls = document.createElement('div');
            Object.assign(controls.style, {
                width: '60px',
                marginTop: '30px',
                display: 'flex',
                justifyContent: 'center',
            });
            const log = document.createElement('button');
            log.type = 'button';
            log.className = 'icon-btn';
            log.title = 'Debug';
            log.innerHTML = `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">${ICON_EYE}</svg>`;
            log.onclick = () => this.controller.toggleLog(log, this.debugPanel);
            controls.appendChild(log);
            contentWrapper.appendChild(controls);
        }
        if (this.playerSeat === undefined) {
            this.renderer.onViewpointChange = (seat) => this.setViewpoint(seat);
            if (options.keyboard !== false) this.disposers.push(this.controller.setupKeyboardControls(window));
        }

        const fitBoard = () => {
            if (this.disposed) return;
            const width = options.availableWidth?.() ?? el.clientWidth;
            const height = options.availableHeight?.() ?? window.innerHeight;
            if (width <= 0 || height <= 0) return;
            const scale = Math.min(width / baseW, height / baseH, options.maxScale ?? 1);
            contentWrapper.style.transform = `scale(${scale})`;
            scaleWrapper.style.width = `${Math.floor(baseW * scale)}px`;
            scaleWrapper.style.height = `${Math.floor(baseH * scale)}px`;
        };
        this.fit = fitBoard;
        const observer = new ResizeObserver(fitBoard);
        observer.observe(el);
        window.addEventListener('resize', this.fit);
        this.disposers.push(
            () => observer.disconnect(),
            () => window.removeEventListener('resize', this.fit),
            () => scrollContainer.remove(),
        );
        fitBoard();
        this.updateImmediate();
        initWasm()
            .then(() => {
                if (this.disposed || !this.gameState.cursor) return;
                this.gameState.recomputeWaits();
                this.update();
            })
            .catch(() => {});
    }

    getViewpoint(): number {
        return this.renderer.viewpoint;
    }

    setViewpoint(seat: number): void {
        if (this.disposed || this.playerSeat !== undefined || seat === this.getViewpoint()) return;
        if (!Number.isInteger(seat) || seat < 0 || seat >= this.gameState.config.playerCount) {
            throw new RangeError('Viewpoint must be a seat in this game');
        }
        this.decision = undefined;
        this.renderer.viewpoint = seat;
        this.update();
        this.options.onViewpointChange?.(seat);
    }

    setLanguage(locale: Locale): void {
        if (this.renderer.i18n) this.renderer.i18n.locale = locale;
        this.update();
    }

    /** Detached snapshot, available synchronously even when rendering is batched. */
    getState(): BoardState {
        return structuredClone(this.gameState.getState());
    }

    /** Replace the entire feed at reconnect, rewind, or the start of a new match. */
    reset(events: readonly MjaiEvent[] = []): void {
        if (this.disposed) return;
        this.decision = undefined;
        this.gameState = new GameState([], this.gameState.config, this.options.players);
        this.pushEvents(events);
        this.update();
    }

    pushEvent(event: MjaiEvent): void {
        this.pushEvents([event]);
    }

    pushEvents(events: readonly MjaiEvent[]): void {
        if (this.disposed || !events.length) return;
        this.decision = undefined;
        for (const source of events) {
            const event = liveEvent(source, this.gameState.config.playerCount, this.playerSeat);
            if (event.type === 'start_game') {
                this.gameState = new GameState([event], this.gameState.config, this.options.players);
            } else {
                this.gameState.appendEvent(event);
            }
        }
        this.update();
    }

    /** Install a one-shot decision. Bind the returned function to host buttons for calls etc. */
    setDecision(decision: LiveDecision | null): ChooseAction {
        this.decision = undefined;
        this.update();
        if (!decision || this.disposed) return () => false;
        const seat = this.getViewpoint();
        const actions = decision.actions.map(({ type, actor, pai, tsumogiri }) => ({ type, actor, pai, tsumogiri }));
        const choose: ChooseAction = (index) => {
            if (this.decision?.choose !== choose || this.getViewpoint() !== seat || !Number.isInteger(index))
                return false;
            const action = actions[index];
            if (!action || (action.actor !== undefined && action.actor !== seat)) return false;
            this.decision = undefined;
            this.update();
            decision.onChoose(index);
            return true;
        };
        this.decision = { actions, choose };
        return choose;
    }

    update(): void {
        if (this.disposed || this._rafId) return;
        this._rafId = requestAnimationFrame(() => {
            this._rafId = 0;
            this.updateImmediate();
        });
    }

    updateImmediate(): void {
        if (this.disposed) return;
        if (this._rafId) cancelAnimationFrame(this._rafId);
        this._rafId = 0;
        this.renderer.render(
            this.gameState.getState(),
            this.debugPanel.parentElement ? this.debugPanel : undefined,
            this.display,
        );
    }

    destroy(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.decision = undefined;
        if (this._rafId) cancelAnimationFrame(this._rafId);
        for (const dispose of this.disposers.splice(0)) dispose();
    }
}

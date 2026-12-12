export type { Locale } from './i18n/index';

import { LiveViewer } from './live_viewer';
import { RiichiViewer } from './riichi_viewer';
import { Viewer } from './viewer';
import { Viewer3D } from './viewer_3d';

export { Viewer, Viewer3D, LiveViewer, RiichiViewer };
export type { GameConfig, LayoutConfig, LayoutConfig3D } from './config';
export type { ChooseAction, HandTile, LiveDecision, LiveHandTile } from './live_input';
export type { LiveViewerOptions } from './live_viewer';
export type { DisplayOptions } from './renderers/board_presentation';
export { TileRenderer } from './renderers/tile_renderer';
export type {
    BoardState,
    KyokuInfo,
    KyokuKeyEvent,
    KyokuPlayerAction,
    KyokuResult,
    KyokuSummary,
    KyokuWinner,
    MjaiEvent,
    PlayerConfig,
    PlayerState,
    ViewerEventMap,
    ViewerOptions,
    ViewerPosition,
} from './types';

if (typeof window !== 'undefined') {
    (window as any).RiichiEnvViewer = Viewer;
    (window as any).RiichiEnv3DViewer = Viewer3D;
    (window as any).RiichiEnvLiveViewer = LiveViewer;
    (window as any).RiichiViewer = RiichiViewer;
}

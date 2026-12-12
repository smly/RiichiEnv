import type { I18n } from '../i18n/index';
import type { HandTile } from '../live_input';
import type { BoardState } from '../types';
import type { DisplayOptions } from './board_presentation';

/**
 * Common interface for all renderer implementations (2D, 3D, etc.).
 *
 * Viewers interact with renderers exclusively through this interface,
 * allowing different rendering backends to be swapped in without
 * changing the viewer or game-state logic.
 */
export interface IRenderer {
    i18n?: I18n;
    /** Index of the player shown at the bottom of the board. */
    viewpoint: number;

    /** Callback fired when the user clicks a player info area to change viewpoint. */
    onViewpointChange: ((pIdx: number) => void) | null;

    /** Callback fired when the user clicks the center info area. */
    onCenterClick: (() => void) | null;

    /** Optional settings entry point for renderers that expose one. */
    onSettingsClick?: (() => void) | null;

    /** Called for each closed tile of the viewpoint player's hand during rendering. */
    onHandTile?: (element: HTMLElement, tile: HandTile) => void;

    /** Render the current board state. */
    render(state: BoardState, debugPanel?: HTMLElement, displayOptions?: Readonly<DisplayOptions>): void;

    /** Optional: resize the rendered board to fit a given width. */
    resize?(width: number): void;
}

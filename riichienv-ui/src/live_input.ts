import { isHiddenTile } from './game_state';
import type { MjaiEvent } from './types';

/** A closed tile of the bottom hand. The index is in display order, before melds. */
export interface HandTile {
    seat: number;
    index: number;
    pai: string;
    drawn: boolean;
}

export interface LiveDecision {
    /** MJAI actions in the host's original order, including calls, wins and pass. */
    actions: readonly MjaiEvent[];
    onChoose: (actionIndex: number) => void;
}

/** Bound to one decision. Returns false for invalid, stale or repeated choices. */
export type ChooseAction = (actionIndex: number) => boolean;

export interface LiveHandTile extends HandTile {
    /** Absent for a non-discardable tile, or when no decision is pending. */
    actionIndex?: number;
}

/** Keep red fives distinct and prefer an explicit hand/draw match over an unspecified one. */
export function discardIndex(actions: readonly MjaiEvent[], tile: HandTile): number | undefined {
    if (isHiddenTile(tile.pai)) return;
    let fallback: number | undefined;
    for (const [index, action] of actions.entries()) {
        if (action.type !== 'dahai' || action.pai !== tile.pai) continue;
        if (action.actor !== undefined && action.actor !== tile.seat) continue;
        if (action.tsumogiri === tile.drawn) return index;
        if (action.tsumogiri === undefined) fallback ??= index;
    }
    return fallback;
}

export function bindDiscard(element: HTMLElement, tile: HandTile, choose: ChooseAction, index: number): void {
    element.classList.add('riichienv-discard');
    element.setAttribute('role', 'button');
    element.setAttribute('aria-label', tile.pai);
    element.tabIndex = 0;
    element.onclick = () => choose(index);
    element.onkeydown = (event) => {
        if (event.key !== 'Enter' && event.key !== ' ') return;
        event.preventDefault();
        if (!event.repeat) choose(index);
    };
}
